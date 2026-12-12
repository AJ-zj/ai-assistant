"""Rebuild the two PDF manuals, Excel ledger and Word policy from source.

Run with the project's Python dependencies. Markdown, CSV and prompts are
editable UTF-8 originals in samples/demo_kb and need no conversion.
"""

import argparse
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pymupdf
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "demo_kb"
REVISION = datetime(2026, 10, 1)

# Each page has a title, four short sections and a field note. Keep it within
# the default 400-character chunk so facts and their page number travel together.
OPERATIONS = [
    ("故障分级与响应时限", [
        ("P0   核心交易中断",
         "连续 5 分钟内，核心交易失败率达到 20% 或以上，或出现重复扣款。",
         "5 分钟内响应，30 分钟内止血。立即开战情室并暂停发布。"),
        ("P1   核心功能受损",
         "连续 5 分钟内，核心交易失败率达到 5% 且低于 20%，无重复扣款。",
         "10 分钟内响应，60 分钟内止血。值班负责人协调应用与数据库团队。"),
        ("P2   局部功能降级",
         "部分租户的报表或检索异常，有替代操作，核心交易不受影响。",
         "30 分钟内响应，4 小时内恢复。向受影响客户说明替代操作。"),
        ("P3   轻微缺陷",
         "文案、样式或导出格式有误，不影响业务与数据准确性。",
         "1 个工作日内响应，在下一次例行发布中修复。"),
    ], "从首次告警或客户报障中较早的时间起算。多个条件同时成立时按最高级别响应。"),
    ("核心 API 网关 SLO", [
        ("可用性目标",
         "核心 API 网关的月度可用性目标为 99.95%。按自然月统计生产流量。",
         "两个独立探测点同时无法完成交易探测时，记录不可用区间。"),
        ("错误预算",
         "按 30 天折算，月度错误预算为 21.6 分钟。",
         "实际预算等于当月总分钟数乘以 0.05%。重叠故障区间只计一次。"),
        ("消耗超过 80%",
         "错误预算消耗超过 80% 时，发布平台自动冻结非紧急发布。",
         "紧急修复须由故障指挥官批准，并附上回滚版本和验证结果。"),
        ("月末对账",
         "值班负责人逐条核对不可用区间、探测日志和事件编号。",
         "次月重新计算预算。未关闭的故障由指挥官确认恢复后再解除冻结。"),
    ], "以 30 天为例，中断 18 分钟已消耗约 83.33% 的预算，必须冻结非紧急发布。"),
    ("战情室与故障复盘", [
        ("召集战情室（War Room）",
         "确认 P0 或 P1 后，值班负责人立即召集战情室，发布会议链接。",
         "通知应用、数据库、运维和客服值班员，登记事件编号及影响范围。"),
        ("指定指挥官",
         "故障指挥官（Incident Commander）负责定级、分工和回滚决策。",
         "指定一人记录时间线，一人统一对外通报。每 15 分钟同步一次进展。"),
        ("确认恢复",
         "先核对交易成功率和支付对账结果。连续 15 分钟稳定后再解除应急。",
         "指挥官宣布恢复时间，客服更新工单并通知受影响客户。"),
        ("复盘与追踪",
         "故障负责人必须在恢复后 48 小时内输出 Five-Whys 报告。",
         "逐层追问原因，附上监控证据，为每项整改指定负责人和验收日期。"),
    ], "交接时由接任指挥官复述当前影响、下一步动作和下次通报时间，记录员确认。"),
    ("应急值班与灰度发布", [
        ("值班热线",
         "应急值班热线分机 4821。报出事件编号、异常起点和受影响服务。",
         "主值班员 3 分钟未接听，转拨分机 4899 联系备班负责人。"),
        ("灰度发布",
         "发布前锁定稳定版本。灰度发布初始流量为 5%，观测 15 分钟。",
         "对照稳定组检查网关 5xx 率、交易成功率与响应时间。"),
        ("单键回滚红线",
         "网关 5xx 率连续 3 分钟达到 1% 或以上，或出现一笔重复扣款，",
         "立即停止放量并单键回滚到稳定版本，无需等完观察期。"),
        ("恢复与放量",
         "回滚后验证交易链路，登记版本号、操作人和恢复时间。",
         "灰度指标通过时，依次放量至 25%、50% 和全量，每档复核并留档。"),
    ], "告警抑制仅合并重复通知。即使处于抑制期，也要立即执行回滚红线。"),
]

PRODUCT = [
    ("SaaS 版本报价", [
        ("标准版",
         "1999 元/月，含 5 个席位和 10GB 存储空间。",
         "适合单个团队维护共享知识库。由团队管理员邀请成员。"),
        ("专业版",
         "6999 元/月，含 25 个席位和 100GB 存储空间。",
         "适合多团队协作，支持分库管理和集中维护客服资料。"),
        ("企业版",
         "按年计费，每年 18 万元起。支持私有化部署、文档级 ACL 与审计。",
         "交付前按合同确认席位、存储配额、数据迁移范围和验收清单。"),
        ("报价核对",
         "席位按启用账号数计算，存储按团队累计原件容量计算。",
         "售前须核对人数、资料量和隔离要求，再给出版本与计费周期。"),
    ], "需要文档级访问控制或在客户内网部署时，即使席位较少也应选择企业版。"),
    ("私有化部署基线", [
        ("硬件下限",
         "单机最低规格为 8C16G，即 8 核 CPU 和 16GB 内存。",
         "至少预留 100GB SSD，分别核算原始文档、索引和备份空间。"),
        ("密钥管理",
         "JWT_SECRET ≥ 32 字符。每个环境独立生成随机密钥，交由专人保管。",
         "禁止沿用示例值，禁止把密钥写入镜像、日志或工单。"),
        ("启动与网络",
         "使用 Docker Compose 一键启动，默认服务端口为 6605。",
         "仅允许受信网络访问，外部接入应通过启用 TLS 的网关。"),
        ("交付验收",
         "核验健康检查、管理员登录和样本文档入库，再检查索引重建。",
         "用两个权限不同的账号验证文档级 ACL，留存审计记录。"),
    ], "最低规格用于小规模试运行。扩大并发或批量导入前，按实际文档量进行压测。"),
    ("月度 SLA 与服务时长抵扣", [
        ("赔付条件",
         "托管服务月度可用性未达 99.95% 时，客户可申请服务时长抵扣。",
         "可用性等于当月可用时长除以当月约定服务时长。达到目标不赔付。"),
        ("分档比例",
         "99.0% ≤ 月度可用性 < 99.95% 时，返还当月服务时长的 10%。",
         "月度可用性 < 99.0% 时，返还当月服务时长的 25%。两档不叠加。"),
        ("抵扣公式",
         "抵扣时长 = 当月约定服务时长 × 对应返还比例。",
         "例如当月约定 720 小时，可用性为 99.3%，则抵扣 72 小时。"),
        ("工单申请",
         "客户须在次月 5 个工作日内提交工单，附租户编号、故障时段与记录。",
         "客服核对服务月报和事件编号，再将核定时长顺延至订阅到期日。"),
    ], "服务时长抵扣不会自动转为现金退款。客户申请退款时，另按退款权限表审批。"),
]


def make_manual(path, pages, accent):
    # Embed the built-in Chinese TrueType face, including Latin glyphs and
    # inequalities. Subsetting avoids a dependency on installed Windows fonts.
    font = pymupdf.Font("china-s")
    ink = (0.09, 0.18, 0.27)
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": path.stem, "author": "Sterlet"})
        for number, (title, sections, note) in enumerate(pages, 1):
            page = pdf.new_page(width=595, height=842)
            page.insert_font(fontname="CJK", fontbuffer=font.buffer)

            def write(x, y, text, size, color=ink, bold=False):
                if x + font.text_length(text, fontsize=size) > 552:
                    raise ValueError(f"文字超出页边距：{text}")
                page.insert_text((x, y), text, fontsize=size, fontname="CJK", color=color, fill=color,
                                 render_mode=2 if bold else 0, border_width=0.018)

            page.draw_rect((44, 39, 48, 54), color=None, fill=accent)
            write(58, 51, path.stem, 11, accent, True)
            write(461, 51, "2026 年 10 月版", 10)
            write(44, 118, title, 27, ink, True)
            for index, (heading, first, second) in enumerate(sections):
                y = 198 + index * 127
                page.draw_line((44, y - 35), (551, y - 35), color=(0.8, 0.85, 0.88))
                write(44, y, f"{index + 1:02}", 14, accent, True)
                write(84, y, heading, 16, accent, True)
                write(84, y + 33, first, 12)
                write(84, y + 57, second, 12)
            page.draw_rect((44, 695, 551, 747), color=None, fill=(0.94, 0.96, 0.97))
            write(57, 725, note, 11)
            write(44, 798, "Sterlet 企业示例", 10, accent)
            write(515, 798, f"{number} / {len(pages)}", 10)
        pdf.subset_fonts()
        pdf.save(path, garbage=4, deflate=True, no_new_id=True)


def save_office(document, path):
    """Normalize ZIP and Office timestamps so regenerated files hash the same."""
    stream = BytesIO()
    document.save(stream)
    with ZipFile(stream) as archive, ZipFile(path, "w") as out:
        for name in archive.namelist():
            data = archive.read(name)
            if name == "docProps/core.xml":
                # openpyxl sets the modification time to now on save.
                data = re.sub(rb'(<dcterms:modified[^>]*>)[^<]+', rb'\g<1>2026-10-01T00:00:00Z', data)
            out.writestr(ZipInfo(name, REVISION.timetuple()[:6]), data, compress_type=ZIP_DEFLATED)


def make_ledger(path):
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.properties.created = REVISION
    workbook.properties.creator = "Sterlet"

    # First-row headings and numeric amounts for direct Pandas ingestion.
    costs = workbook.create_sheet("云资源月度成本")
    costs.append(["2026年月份", "ECS(万元)", "RDS(万元)", "OSS(万元)", "CDN(万元)", "AI推理(万元)"])
    for row in [
        (1, 35, 16, 4.1, 6.3, 8),
        (2, 31, 16, 4.2, 5.4, 7),
        (3, 37, 17, 4.6, 6.8, 9),
        (4, 38, 18, 5, 6.5, 11),
        (5, 41, 18, 5.2, 7.1, 13),
        (6, 48, 20, 5.5, 9.2, 15),
        (7, 43, 19, 5.8, 7.6, 18),
        (8, 45, 20, 6.2, 8.4, 21),
        (9, 51, 22, 6.5, 9.6, 26),
    ]:
        costs.append(row)

    incidents = workbook.create_sheet("故障复盘记录")
    incidents.append(["编号", "等级", "MTTR/分", "模块", "根因", "状态"])
    for number, row in enumerate([
        ("P1", 9, "网关", "超时", "完成"),
        ("P2", 42, "报表", "慢查询", "完成"),
        ("P0", 8, "支付", "误配", "完成"),
        ("P2", 33, "检索", "限流", "完成"),
        ("P1", 36, "订单", "死锁", "完成"),
        ("P3", 72, "导出", "积压", "复测"),
        ("P0", 26, "结算", "过载", "复测"),
        ("P1", 30, "推理", "超时", "整改"),
    ], 1):
        incidents.append([f"INC-2026-{number:02}", *row])

    for sheet in workbook:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_view.showGridLines = False
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 1
        for column in "ABCDEF":
            sheet.column_dimensions[column].width = 21 if column == "A" else 18
        for row in sheet.rows:
            for cell in row:
                heading = cell.row == 1
                cell.font = Font(name="Microsoft YaHei", size=10, bold=heading, color="233B50")
                if heading or cell.row % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="DCEAF0" if heading else "F3F7FA")
                cell.alignment = Alignment(horizontal="center" if heading else "general", vertical="center")
                if not heading and sheet is costs and cell.column > 1:
                    cell.number_format = "0.0"
    save_office(workbook, path)


def make_policy(path):
    policy = Document()
    policy.core_properties.author = "Sterlet"
    policy.core_properties.created = REVISION
    policy.core_properties.title = path.stem
    section = policy.sections[0]
    section.left_margin = section.right_margin = Pt(72)
    for name, size in [("Normal", 12), ("List Bullet", 12), ("Title", 19), ("Heading 1", 15)]:
        style = policy.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("162F43")
        fonts = style.element.rPr.rFonts
        fonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.paragraph_format.line_spacing = 1.15
        style.paragraph_format.space_after = Pt(6)
    for border in policy.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    policy.add_heading(path.stem, 0)
    policy.add_heading("工单首响与升级", 1)
    for item in [
        "VIP 客户工单须在 15 分钟内首响，确认影响范围和下次反馈时间。",
        "核心交易中断时立即升级至运维值班员，在原工单关联事件编号。",
        "严禁在工单系统索取或留存客户明文 API Key。若已泄露，立即脱敏并通知客户撤销旧密钥。",
    ]:
        policy.add_paragraph(item, "List Bullet")

    policy.add_heading("退款申请", 1)
    policy.add_paragraph("首次订阅自支付之日起 7 天内可申请无理由退款，附订单号。故障退款须另附故障编号和受影响时段。两类申请按同一权限表审批。")
    policy.add_heading("退款审批权限表", 1)
    table = policy.add_table(rows=0, cols=2)
    table.autofit = False
    for i, cells in enumerate([
        ("单笔退款金额（元）", "审批人"),
        ("金额 ≤ 2000", "一线客服主管"),
        ("2000 < 金额 ≤ 20000", "客服总监"),
        ("金额 > 20000", "财务与 VP 会签"),
    ]):
        row = table.add_row()
        if not i:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, text in zip(row.cells, cells):
            cell.text = text
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(5)
            paragraph.runs[0].bold = not i
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "DCEAF0" if not i else ("F3F7FA" if i % 2 else "FFFFFF"))
            cell._tc.get_or_add_tcPr().append(shade)
    policy.add_paragraph("不得拆单规避审批。通过后原路退回款项，登记支付流水号后结单。")
    save_office(policy, path)


def generate(output_dir: Path) -> None:
    operations = output_dir / "研发与运维规范"
    product = output_dir / "产品与售后规范"
    operations.mkdir(parents=True, exist_ok=True)
    product.mkdir(parents=True, exist_ok=True)
    make_manual(operations / "服务SLA与故障分级手册.pdf", OPERATIONS, (0.02, 0.39, 0.39))
    make_manual(product / "SaaS版本报价与SLA手册.pdf", PRODUCT, (0.18, 0.28, 0.57))
    make_ledger(operations / "季度运维成本与故障台账.xlsx")
    make_policy(product / "客服工单升级与退款规定.docx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重建示例知识库中的 PDF、Excel 与 Word 原件")
    parser.add_argument("--output-dir", type=Path, default=SAMPLES)
    generate(parser.parse_args().output_dir)
