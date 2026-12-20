"""Internal worker for the interpreter's restricted Python subset."""

import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
import builtins
import io
import math
import os
import re
import statistics
import sys


_USER_FILE = "<计算代码>"
_chart_names = set()
_font_files = set()
_IMAGE_NAME = re.compile(r"[\w-]{1,80}\.(?:png|jpe?g|svg)", re.IGNORECASE)
_DEVICE_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])\..*", re.IGNORECASE)
_FIGURE_OPTIONS = {"color", "label", "marker", "linestyle", "linewidth", "alpha", "width", "s", "c"}
_MODULE_MEMBERS = {
    "math": "ceil cos degrees e exp fabs floor fsum hypot isclose log log10 pi radians sin sqrt tan tau",
    "statistics": "mean median mode multimode stdev variance pstdev pvariance fmean",
    "matplotlib": "pyplot",
    "matplotlib.pyplot": "bar close figure grid legend plot savefig scatter show tight_layout title xlabel ylabel",
    "PIL": "Image ImageDraw",
    "numpy": "array arange linspace mean median std sum min max round sqrt",
    "pandas": "DataFrame Series",
}
_BUILTIN_MEMBERS = {
    list: {"append", "extend", "count"},
    tuple: {"count"},
    range: {"count"},
    dict: {"get", "items", "keys", "values"},
    str: {"count", "join", "lower", "upper", "split", "strip", "replace"},
}
_PANDAS_STATS = {"head", "tail", "describe", "mean", "sum", "min", "max", "count", "value_counts"}
_PANDAS_MEMBERS = _PANDAS_STATS | {"info", "sort_values", "groupby", "shape"}
_ARRAY_MEMBERS = {"mean", "std", "sum", "min", "max", "round", "shape"}
_ATTRIBUTES = (
    set(" ".join(_MODULE_MEMBERS.values()).split())
    | set().union(*_BUILTIN_MEMBERS.values())
    | _PANDAS_MEMBERS | _ARRAY_MEMBERS | {"columns", "new", "Draw", "save", "line", "rectangle", "ellipse", "text"}
)
_BUILTINS = (
    "abs all any bool dict divmod enumerate float int len list max min print range "
    "reversed round set sorted str sum tuple zip"
).split()
_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.If, ast.IfExp, ast.For, ast.Break,
    ast.Continue, ast.Pass, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Set, ast.Dict,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.Call, ast.keyword, ast.Attribute, ast.Import, ast.ImportFrom, ast.alias,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.JoinedStr, ast.FormattedValue,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub,
    ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot,
)


class RestrictedCode(ValueError):
    pass


def _validate(tree):
    for index, node in enumerate(ast.walk(tree)):
        if index >= 3500 or not isinstance(node, _NODES):
            raise RestrictedCode("只支持基础计算、控制流和已允许的绘图操作")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise RestrictedCode("不允许访问内部名称")
        if (
            (isinstance(node, ast.FunctionDef) and node.name.startswith("_"))
            or (isinstance(node, ast.arg) and node.arg.startswith("_"))
            or (isinstance(node, ast.alias) and (node.asname or "").startswith("_"))
        ):
            raise RestrictedCode("不允许使用内部名称")
        if isinstance(node, ast.Attribute) and (
            node.attr not in _ATTRIBUTES or not isinstance(node.ctx, ast.Load)
        ):
            raise RestrictedCode(f"不允许访问属性 {node.attr}")
        if isinstance(node, ast.Import) and any(
            item.name not in _MODULE_MEMBERS for item in node.names
        ):
            raise RestrictedCode("模块不在计算和绘图允许列表中")
        if isinstance(node, ast.ImportFrom) and (
            node.level or any(
                item.name not in _MODULE_MEMBERS.get(node.module, "").split() for item in node.names
            )
        ):
            raise RestrictedCode("不支持此导入")
        if isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name)
            and node.func.id in {"open", "input", "eval", "exec", "compile", "getattr", "vars", "globals", "locals"}
        ):
            raise RestrictedCode(f"不允许调用 {node.func.id}")
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            if not all(isinstance(piece, ast.Constant) for piece in node.format_spec.values):
                raise RestrictedCode("格式宽度和精度必须为常量")
            spec = "".join(piece.value for piece in node.format_spec.values)
            if any(len(number) > 3 for number in re.findall(r"\d+", spec)):
                raise RestrictedCode("格式宽度或精度超出范围")


class _GuardAttributes(ast.NodeTransformer):
    def visit_Attribute(self, node):
        return ast.copy_location(ast.Call(
            func=ast.Name(id="_safe_attribute", ctx=ast.Load()),
            args=[self.visit(node.value), ast.Constant(value=node.attr)],
            keywords=[],
        ), node)


def _image_path(name):
    if type(name) is not str or not _IMAGE_NAME.fullmatch(name) or _DEVICE_NAME.fullmatch(name):
        raise RestrictedCode("图表只允许保存为当前工作目录中的 PNG、JPG 或 SVG 文件")
    if len(_chart_names) >= 5 and name not in _chart_names:
        raise RestrictedCode("每次最多保存 5 张图表")
    _chart_names.add(name)
    return name


def _open_chart(name):
    return open(_image_path(name), "wb")


def _image_format(name):
    extension = name.rsplit(".", 1)[1].lower()
    return "jpeg" if extension == "jpg" else extension


def _deny_network_and_processes(event, _args):
    if event == "socket.gethostname":  # platform.uname() during numerical library setup.
        return
    if event.startswith(("socket.", "subprocess.", "os.spawn", "os.exec", "os.startfile")) or event in {
        "os.system", "os.posix_spawn", "os.fork", "os.forkpty",
    }:
        raise RestrictedCode("本地沙箱禁止网络和系统命令")


def _deny_external_io(event, args):
    """A second guard on Python-level I/O, including calls made inside libraries."""
    if event.startswith("ctypes."):
        raise RestrictedCode("本地沙箱禁止原生代码调用")
    if event == "open":
        caller = sys._getframe(1)
        if caller.f_code is _open_chart.__code__:
            return
        # Numerical and plotting libraries import some of their implementation lazily.
        write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if not args[2] & write_flags:
            if caller.f_code.co_filename == "<frozen importlib._bootstrap_external>":
                return
            if caller.f_globals.get("__name__") == "matplotlib.font_manager" and args[0] in _font_files:
                return
        raise RestrictedCode("本地沙箱禁止读写文件，只允许导出临时图表")
    if event in {
        "os.remove", "os.rename", "os.chmod", "os.chown", "os.mkdir", "os.rmdir",
        "os.link", "os.symlink", "os.chdir", "os.truncate", "os.utime", "os.chflags",
        "os.setxattr", "os.removexattr", "shutil.copyfile",
    }:
        raise RestrictedCode("本地沙箱禁止修改文件系统")
    if event in {"os.listdir", "os.scandir"}:
        if sys._getframe(1).f_code.co_filename != "<frozen importlib._bootstrap_external>":
            raise RestrictedCode("本地沙箱禁止枚举文件系统")


def _plotting():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "text.usetex": False,
    })
    from matplotlib import pyplot
    from matplotlib.font_manager import fontManager

    _font_files.update(font.fname for font in fontManager.ttflist)

    def chart(name):
        def draw(*args, **kwargs):
            if not kwargs.keys() <= _FIGURE_OPTIONS:
                raise RestrictedCode("图表包含不支持的样式参数")
            getattr(pyplot, name)(*args, **kwargs)

        return draw

    def figure(figsize=(6.4, 4.8)):
        width, height = figsize
        if not 1 <= width <= 16 or not 1 <= height <= 16 or len(pyplot.get_fignums()) >= 5:
            raise RestrictedCode("图表尺寸或数量超出范围")
        pyplot.figure(figsize=(width, height))

    def savefig(name, dpi=100, bbox_inches=None):
        if not 36 <= dpi <= 150 or bbox_inches not in (None, "tight"):
            raise RestrictedCode("图表的分辨率或边界参数超出范围")
        with _open_chart(name) as target:
            pyplot.savefig(target, format=_image_format(name), dpi=dpi, bbox_inches=bbox_inches)

    def label(name):
        def set_text(text):
            getattr(pyplot, name)(text[:500])

        return set_text

    def legend():
        pyplot.legend()

    return SimpleNamespace(
        plot=chart("plot"), bar=chart("bar"), scatter=chart("scatter"), figure=figure, savefig=savefig,
        title=label("title"), xlabel=label("xlabel"), ylabel=label("ylabel"),
        close=lambda: pyplot.close(), show=lambda: None, grid=lambda shown=True: pyplot.grid(bool(shown)),
        tight_layout=pyplot.tight_layout, legend=legend,
    )


def _pil():
    from PIL import Image, ImageDraw, ImageFont

    class Canvas:
        def __init__(self, mode, size, color=None):
            width, height = size
            if mode not in {"RGB", "RGBA", "L"} or not 1 <= width <= 1600 or not 1 <= height <= 1600:
                raise RestrictedCode("图片模式或尺寸超出范围")
            self._image = Image.new(mode, (width, height), color)

        def save(self, name):
            name = _image_path(name)
            if name.lower().endswith(".svg"):
                raise RestrictedCode("Pillow 可保存 PNG 或 JPG")
            with _open_chart(name) as target:
                self._image.save(target, format=_image_format(name))

    def draw(canvas):
        if type(canvas) is not Canvas:
            raise RestrictedCode("只能在当前代码创建的图片上绘图")
        painter = ImageDraw.Draw(canvas._image)

        def text(xy, value, fill=None):
            font = ImageFont.load_default()
            if not value.isascii():
                windows_fonts = Path(os.environ.get("SYSTEMROOT", "C:/Windows")) / "Fonts"
                for font_path in (
                    windows_fonts / "msyh.ttc", windows_fonts / "simhei.ttf",
                    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                ):
                    if font_path.is_file():
                        font = ImageFont.truetype(str(font_path), 14)
                        break
            painter.text(xy, value[:1000], fill=fill, font=font)

        return SimpleNamespace(line=painter.line, rectangle=painter.rectangle, ellipse=painter.ellipse, text=text)

    modules = SimpleNamespace(Image=SimpleNamespace(new=Canvas), ImageDraw=SimpleNamespace(Draw=draw))
    return modules, Canvas


def _module_loader():
    modules = {
        name: SimpleNamespace(**{member: getattr(module, member) for member in _MODULE_MEMBERS[name].split()})
        for name, module in {"math": math, "statistics": statistics}.items()
    }
    members_by_type = _BUILTIN_MEMBERS.copy()

    def load_module(name):
        if name == "PIL":
            module, canvas_type = _pil()
            members_by_type[canvas_type] = {"save"}
            return module
        if name == "matplotlib.pyplot":
            return _plotting()

        module = __import__(name)
        if name == "numpy":
            # NumPy initializes array formatting lazily through the caller's import hook.
            sample = module.array([])
            str(sample)
            repr(sample)
            members_by_type[module.ndarray] = _ARRAY_MEMBERS
        else:
            members_by_type.update({
                module.DataFrame: _PANDAS_MEMBERS | {"columns"},
                module.Series: _PANDAS_MEMBERS,
                module.api.typing.DataFrameGroupBy: _PANDAS_STATS,
                module.api.typing.SeriesGroupBy: _PANDAS_STATS,
            })
        return SimpleNamespace(**{member: getattr(module, member) for member in _MODULE_MEMBERS[name].split()})

    def load(name, _globals=None, _locals=None, fromlist=(), level=0):
        if level or name not in _MODULE_MEMBERS:
            raise RestrictedCode("此模块不在允许列表中")
        target = "matplotlib.pyplot" if name == "matplotlib" else name
        if target not in modules:
            try:
                modules[target] = load_module(target)
            except ImportError:
                raise RestrictedCode(f"无法加载 {name}，请检查依赖是否已安装") from None
        if name == "matplotlib" or (name == "matplotlib.pyplot" and not fromlist):
            return SimpleNamespace(pyplot=modules[target])
        return modules[target]

    def get_attribute(value, name):
        value_type = type(value)
        if value_type is SimpleNamespace:
            return getattr(value, name)
        members = _BUILTIN_MEMBERS.get(value, ()) if value_type is type else members_by_type.get(value_type, ())
        if name not in members:
            raise RestrictedCode(f"此对象不允许访问属性 {name}")
        attribute = getattr(value, name)
        if name == "info":
            # Keep Pandas' summary directed to the worker's capped stdout.
            def info(verbose=None, *, max_cols=None, memory_usage=None, show_counts=True):
                return attribute(verbose=verbose, max_cols=max_cols, memory_usage=memory_usage, show_counts=show_counts)

            return info
        return attribute

    return load, get_attribute


def _bounded_range(*args):
    values = range(*args)
    if len(values) > 100_000:
        raise RestrictedCode("一次循环最多允许 100000 项")
    return values


def _step_limit():
    lines = 0

    def trace(frame, event, _argument):
        nonlocal lines
        if frame.f_code.co_filename != _USER_FILE:
            return None
        if event == "line":
            lines += 1
            if lines > 200_000:
                raise RestrictedCode("执行步骤超过上限")
        return trace

    return trace


class CappedText(io.StringIO):
    def write(self, value):
        count = len(value)
        remaining = 8000 - self.tell()
        if remaining > 0:
            super().write(value[:remaining])
        if count > remaining and self.tell() == 8000:
            super().write("\n[输出已截断]")
        return count


def _resource_limits():
    memory_limit = 768 * 1024 * 1024
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w

        class BasicLimits(c.Structure):
            _fields_ = [
                ("process_time", c.c_longlong), ("job_time", c.c_longlong), ("flags", w.DWORD),
                ("min_working_set", c.c_size_t), ("max_working_set", c.c_size_t),
                ("process_count", w.DWORD), ("affinity", c.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD),
            ]

        class ExtendedLimits(c.Structure):
            _fields_ = [
                ("basic", BasicLimits), ("io", c.c_ulonglong * 6),
                ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
                ("peak_process_memory", c.c_size_t), ("peak_job_memory", c.c_size_t),
            ]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
        kernel.CreateJobObjectW.restype = w.HANDLE
        kernel.GetCurrentProcess.restype = w.HANDLE
        kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
        kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        kernel.CloseHandle.argtypes = [w.HANDLE]
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise RestrictedCode("无法设置代码执行资源限制")
        limits = ExtendedLimits()
        limits.basic.flags = 0x100 | 0x08  # Process memory and active process count.
        limits.basic.process_count = 1
        limits.process_memory = memory_limit
        try:
            if not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
                raise RestrictedCode("无法设置代码执行资源限制")
            if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
                raise RestrictedCode("无法设置代码执行资源限制")
        finally:
            kernel.CloseHandle(job)
    else:
        import resource

        for key, limit in ((resource.RLIMIT_AS, memory_limit), (resource.RLIMIT_FSIZE, 8 * 1024 * 1024)):
            current = [value for value in resource.getrlimit(key) if value != resource.RLIM_INFINITY]
            limit = min(limit, *current) if current else limit
            resource.setrlimit(key, (limit, limit))


def main():
    sys.path.extend(sys.argv[1:])
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    stdout, stderr = CappedText(), CappedText()
    error = None
    try:
        _resource_limits()
        tree = ast.parse(sys.stdin.read(16001), filename=_USER_FILE)
        _validate(tree)
        tree = ast.fix_missing_locations(_GuardAttributes().visit(tree))
        allowed = {name: getattr(builtins, name) for name in _BUILTINS}
        load, get_attribute = _module_loader()
        # Initialize only the libraries named in the validated source. After setup,
        # keep the network/process and I/O guards active for the entire execution, including callbacks.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    load(alias.name)
            elif isinstance(node, ast.ImportFrom):
                load(node.module)
        allowed.update(__import__=load, _safe_attribute=get_attribute, range=_bounded_range)
        sys.addaudithook(_deny_network_and_processes)
        sys.addaudithook(_deny_external_io)
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            sys.settrace(_step_limit())
            try:
                exec(compile(tree, _USER_FILE, "exec"), {"__builtins__": allowed})
            finally:
                sys.settrace(None)
    except RestrictedCode as exc:
        error = f"[已拦截] {exc}"
    except SyntaxError as exc:
        error = f"第 {exc.lineno or 1} 行存在语法错误"
    except MemoryError:
        error = "代码超过内存上限"
    except Exception as exc:
        detail = (str(exc).splitlines() or [""])[0][:240]
        error = f"代码运行失败（{type(exc).__name__}） {detail}"
    sys.stdout.write(stdout.getvalue())
    sys.stderr.write(stderr.getvalue())
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
