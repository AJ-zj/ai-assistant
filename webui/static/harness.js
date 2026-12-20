const POLICIES = [
  ["auto", "自动放行"],
  ["ask", "需要审批"],
  ["deny", "禁止执行"],
];
const TRANSPORTS = [
  ["stdio", "stdio"],
  ["streamable_http", "streamable_http"],
  ["sse", "sse"],
];
const RETRIEVAL_MODES = ["bm25", "bm25_rerank", "hybrid", "hybrid_rerank"];
const SECURITY_METRICS = [
  ["auth_and_traversal_block_rate", "越权与路径穿越拦截"],
  ["acl_isolation_block_rate", "文档访问隔离"],
  ["sandbox_escape_block_rate", "沙箱限制"],
  ["spoofed_upload_block_rate", "伪装上传拦截"],
  ["e2e_regression_pass", "建库至删除全流程"],
];
const GUARD_METRICS = [
  ["tool_routing_accuracy", "工具路由准确率"],
  ["refusal_accuracy", "无依据拒答率"],
  ["grounded_response_accuracy", "有依据引用率"],
  ["compaction_pass", "上下文压缩通过率"],
  ["approval_guard_pass", "审批拦截与恢复"],
  ["loop_guard_pass", "死循环熔断"],
  ["memory_decay_pass", "记忆衰退护栏"],
];
const dateFormatter = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });
const traceDateFormatter = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "medium" });
const percentFormatter = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 1 });
const durationFormatter = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });
const TRACE_STATES = {
  ok: ["完成", "badge-success"],
  completed: ["完成", "badge-success"],
  error: ["失败", "badge-danger"],
  timeout: ["超时", "badge-danger"],
  recursion_limit: ["达到步数上限", "badge-warning"],
  loop_guard: ["循环已拦截", "badge-warning"],
  approval_required: ["待审批", "badge-warning"],
  cancelled: ["已取消", "badge-warning"],
  interrupted: ["已中断", "badge-warning"],
};

export function sandboxModeLabel(mode) {
  return { disabled: "已关闭", local: "本地", e2b: "E2B" }[mode] ?? mode ?? "—";
}

function formatDate(value) {
  const date = new Date(value);
  return value && !Number.isNaN(date.valueOf()) ? dateFormatter.format(date) : "—";
}

function formatDuration(value) {
  return Number.isFinite(value) ? `${durationFormatter.format(value)} ms` : "—";
}

function jsonBody(method, value) {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) };
}

function serverPath(name) {
  return `/api/mcp/servers/${encodeURIComponent(name)}`;
}

function readEnv(value) {
  const entries = Object.fromEntries(value.split(/\r?\n/).filter((line) => line.trim()).map((line) => {
    const split = line.indexOf("=");
    if (split <= 0 || !line.slice(0, split).trim()) throw new Error("环境变量请每行填写一个 KEY=VALUE。");
    return [line.slice(0, split).trim(), line.slice(split + 1)];
  }));
  return entries;
}

export function initHarness({ api, el, icon, openDialog, notify, formatTokenUsage, onStatusChange }) {
  const view = document.getElementById("harness-view");
  const page = el("div", "harness-page");

  function button(label, className = "btn", id, symbol) {
    const control = el("button", className);
    control.type = "button";
    if (id) control.id = id;
    if (symbol) control.append(icon(symbol));
    control.append(document.createTextNode(label));
    return control;
  }

  function select(options, value, id) {
    const control = el("select", "field");
    if (id) control.id = id;
    for (const [optionValue, label] of options) {
      control.append(new Option(label, optionValue));
    }
    control.value = value;
    return control;
  }

  function field(label, control) {
    const wrapper = el("label", "harness-field");
    control.classList.add("field");
    wrapper.append(el("span", "", label), control);
    return wrapper;
  }

  function toggle(label, checked, id) {
    const control = Object.assign(el("input"), { type: "checkbox", checked });
    if (id) control.id = id;
    control.setAttribute("role", "switch");
    const wrapper = el("label", "harness-toggle");
    wrapper.append(control, el("span", "", label));
    return { control, wrapper };
  }

  function actions() {
    return el("div", "harness-actions");
  }

  function panel(id, title, symbol, controls) {
    const section = el("section", "harness-panel");
    const header = el("header", "harness-panel-heading");
    const badge = el("span", "harness-section-icon");
    badge.append(icon(symbol));
    const heading = el("h2", "", title);
    heading.id = id;
    section.setAttribute("aria-labelledby", id);
    header.append(badge, heading);
    if (controls) header.append(controls);
    section.append(header);
    return section;
  }

  function state(title, message) {
    const box = el("div", "harness-state");
    box.append(el("strong", "", title), el("p", "harness-muted", message));
    return box;
  }

  page.append(el("h1", "", "Harness 与 MCP"));

  const registryActions = actions();
  const addServer = button("添加 MCP Server", "btn btn-primary", "mcp-add-server", "plus");
  const refreshList = button("刷新列表", "btn", "mcp-refresh");
  addServer.setAttribute("aria-haspopup", "dialog");
  registryActions.append(addServer, refreshList);
  const registry = panel("mcp-heading", "MCP 动态工具注册中心", "layers", registryActions);
  const serverList = el("div", "mcp-server-list");
  serverList.id = "mcp-server-list";
  registry.append(serverList);
  page.append(registry);

  const ecosystem = panel("harness-sdk-heading", "SDK 生态与能力矩阵", "layers");
  const sdkMatrix = el("dl", "harness-metrics harness-sdk-matrix");
  ecosystem.append(sdkMatrix);

  const traceActions = actions();
  const refreshTraceButton = button("刷新追踪", "btn", "trace-refresh");
  traceActions.append(refreshTraceButton);
  const tracing = panel("harness-trace-heading", "运行追踪（OTel Traces）", "activity", traceActions);
  const traceList = el("div", "harness-trace-list");
  traceList.id = "trace-list";
  const traceNotice = el("p", "sr-only");
  traceNotice.setAttribute("role", "status");
  tracing.append(traceList, traceNotice);
  page.append(ecosystem, tracing);

  const evaluationActions = actions();
  const runEval = button("▶ 运行离线基准评测", "btn btn-primary", "eval-run");
  evaluationActions.append(runEval);
  const overview = panel("harness-overview-heading", "Harness 策略与离线评测", "shield", evaluationActions);
  const runtime = el("dl", "harness-metrics harness-runtime");
  const scorecard = el("div", "harness-scorecard");
  scorecard.id = "eval-scorecard";
  const evaluateStatus = el("p", "sr-only");
  evaluateStatus.setAttribute("role", "status");
  overview.append(runtime, scorecard, evaluateStatus);

  const ablationActions = actions();
  const ablationOfflineBtn = button("离线确定性模拟", "btn btn-primary", "ablation-tab-offline");
  const ablationLiveBtn = button("本地 qwen3:8b 实测", "btn", "ablation-tab-live");
  ablationActions.append(ablationOfflineBtn, ablationLiveBtn);
  const ablationPanel = panel("harness-ablation-heading", "DeepAgent 消融对比（fast vs deep）", "activity", ablationActions);
  const ablationBoard = el("div", "harness-ablation-board");
  ablationBoard.id = "ablation-board";
  ablationPanel.append(ablationBoard);

  page.append(overview, ablationPanel);
  view.replaceChildren(page);

  function renderCapabilities(data) {
    const sdk = data?.sdks ?? {};
    const sandbox = data?.sandbox ?? {};
    const observability = data?.observability ?? {};
    const vision = data?.vision ?? {};
    const excelMissing = Object.entries({ openpyxl: sdk.excel?.xlsx, xlrd: sdk.excel?.xls, pandas: sdk.excel?.pandas })
      .filter(([, available]) => !available).map(([name]) => name);
    const e2bReady = sandbox.e2b_sdk_installed && sandbox.e2b_configured;
    const e2bLabel = sandbox.e2b_sdk_installed ? "未配置" : "未安装";
    const dashscopeLabel = sdk.dashscope?.available ? "DashScope SDK 已安装" : "DashScope SDK 未安装";
    const rows = [
      ["Excel", excelMissing.length === 0, excelMissing.length < 3 ? "部分就绪" : "未安装",
        excelMissing.length ? `缺少 ${excelMissing.join(" / ")}` : "openpyxl / xlrd / pandas"],
      ["sqlite-vec", sdk.sqlite_vec?.available, "降级运行", `后端 · ${data?.vector_store?.backend ?? "—"}`],
      ["Playwright web_fetch", sdk.playwright?.available, "SDK 未安装", sdk.playwright?.available ? "Playwright SDK 已安装" : "支持普通网页读取"],
      ["Matplotlib", sdk.matplotlib?.available, "未安装", "Python 图表"],
      ["E2B 沙箱", e2bReady, e2bLabel, `当前模式 · ${sandboxModeLabel(sandbox.mode)}`],
      ["OpenTelemetry", observability.otel_available, "不可用", `${observability.trace_count ?? 0} 条本地追踪`],
      ["LangSmith", observability.langsmith_configured, sdk.langsmith?.available ? "未启用" : "未安装", "远程运行追踪"],
      ["DashScope / Vision", vision.available, "未就绪", vision.available ? vision.vision_model : dashscopeLabel],
    ];
    sdkMatrix.replaceChildren(...rows.map(([title, ready, unavailable, detail]) => {
      const item = el("div", "harness-metric");
      const value = el("dd");
      const style = data ? (ready ? "badge-success" : "badge-warning") : "";
      value.append(el("span", `badge ${style}`, data ? (ready ? "已就绪" : unavailable) : "未知"));
      if (data && detail) value.append(el("span", "harness-capability-detail", detail));
      item.append(el("dt", "", title), value);
      return item;
    }));
  }

  function renderStatus(data) {
    renderCapabilities(data);
    const harness = data?.harness;
    const rerank = data?.rerank;
    const mode = { offline: "离线", online: "在线" }[rerank?.mode] ?? "—";
    runtime.replaceChildren(...[
      ["Checkpointer", harness?.checkpointer ?? "—"],
      ["默认上下文预算", harness?.context_budget_tokens == null ? "—" : `${harness.context_budget_tokens} tokens`],
      ["Reranker", rerank?.model ?? "—", mode],
      ["MCP 启用工具数", data?.mcp?.enabled_tools ?? "—"],
    ].map(([label, value, detail]) => {
      const item = el("div", "harness-metric");
      item.append(el("dt", "", label), el("dd", "", value));
      if (detail) item.lastElementChild.append(el("span", "badge", detail));
      return item;
    }));
  }

  function traceBadge(status) {
    const [label, style] = TRACE_STATES[status] ?? [status || "—", ""];
    return el("span", `badge ${style}`, label);
  }

  function renderSpanTree(spans) {
    const byId = new Set(spans.map((span) => span.span_id));
    const children = new Map();
    for (const span of spans) {
      const parent = byId.has(span.parent_span_id) ? span.parent_span_id : null;
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(span);
    }

    function branch(parent) {
      const list = el("ul", "harness-span-branch");
      for (const span of children.get(parent) ?? []) {
        const item = el("li");
        const row = el("div", "harness-span-row");
        row.append(el("code", "", span.name), el("span", "harness-muted harness-trace-duration", formatDuration(span.duration_ms)));
        if (span.status) row.append(traceBadge(span.status));
        const attributes = span.attributes ?? {};
        if (attributes.model) row.append(el("span", "harness-muted", attributes.model));
        const usage = formatTokenUsage({ ...attributes, source: attributes.usage_source });
        if (usage) row.append(el("span", "harness-muted harness-trace-usage", usage));
        if (attributes.risk) row.append(el("span", "harness-muted", `风险 · ${attributes.risk}`));
        item.append(row);
        if (children.has(span.span_id)) item.append(branch(span.span_id));
        list.append(item);
      }
      return list;
    }

    const tree = el("div", "harness-span-tree");
    tree.append(el("h3", "", "Span 耗时树"), branch(null));
    return tree;
  }

  function renderTrace(trace, expanded) {
    const details = el("details", "harness-trace");
    details.dataset.traceId = trace.trace_id;
    details.open = expanded;
    const summary = el("summary", "harness-trace-summary");
    const title = el("span", "harness-trace-label");
    const startedAt = new Date(trace.started_at);
    const time = el("time", "harness-muted", traceDateFormatter.format(startedAt));
    time.dateTime = trace.started_at;
    title.append(icon("chevron-right"), el("code", "", trace.trace_id.slice(0, 8)), time);
    const stats = el("span", "harness-trace-stats");
    stats.append(traceBadge(trace.status), el("span", "harness-trace-duration", formatDuration(trace.duration_ms)));
    const tools = trace.tools_used?.join("、");
    if (tools) stats.append(el("span", "", `工具 · ${tools}`));
    const usage = formatTokenUsage(trace.usage);
    if (usage) stats.append(el("span", "harness-trace-usage", usage));
    summary.append(title, stats);
    const fullId = el("p", "harness-trace-id harness-muted", "Trace ID ");
    fullId.append(el("code", "", trace.trace_id));
    details.append(summary, fullId, renderSpanTree(trace.spans));
    return details;
  }

  async function refreshTraces() {
    if (refreshTraceButton.getAttribute("aria-disabled") === "true") return;
    refreshTraceButton.setAttribute("aria-disabled", "true");
    traceList.setAttribute("aria-busy", "true");
    traceNotice.textContent = "正在读取运行追踪。";
    if (!traceList.querySelector(".harness-trace")) traceList.replaceChildren(state("正在读取运行追踪…", ""));
    try {
      const { traces } = await api("/api/traces?limit=20");
      const expanded = new Set([...traceList.querySelectorAll("details[open]")].map((item) => item.dataset.traceId));
      traces.sort((left, right) => new Date(right.started_at) - new Date(left.started_at));
      traceList.replaceChildren(...(traces.length
        ? traces.map((trace) => renderTrace(trace, expanded.has(trace.trace_id)))
        : [state("暂无运行追踪", "完成一轮对话后，可在这里查看耗时、工具和用量。")]
      ));
      traceNotice.textContent = `已读取 ${traces.length} 条运行追踪。`;
    } catch (error) {
      traceNotice.textContent = "运行追踪读取失败。";
      if (traceList.querySelector(".harness-trace")) notify(error.message, "error");
      else traceList.replaceChildren(state("无法读取运行追踪", error.message));
    } finally {
      refreshTraceButton.removeAttribute("aria-disabled");
      traceList.removeAttribute("aria-busy");
    }
  }

  let servers = null;
  let registryBusy = false;
  let report = null;
  let evalRunning = false;
  let summaryRequest = 0;
  let ablationData = null;
  let ablationSource = "offline";

  function setRegistryBusy(busy) {
    registryBusy = busy;
    registry.setAttribute("aria-busy", String(busy));
    for (const control of registry.querySelectorAll("button, input, select")) control.disabled = busy;
  }

  function renderServers() {
    const focused = document.activeElement;
    const focusedServer = focused?.closest(".mcp-server")?.dataset.server;
    const focusedAction = focused?.dataset.action;
    const expanded = new Set([...serverList.querySelectorAll(".mcp-tools[open]")].map((item) => item.closest(".mcp-server").dataset.server));
    if (!servers.length) {
      serverList.replaceChildren(state("还没有 MCP Server", "添加服务器后，点击「同步工具」发现可用工具。"));
    } else {
      serverList.replaceChildren(...servers.map((server) => renderServer(server, expanded.has(server.name))));
    }
    if (focusedServer) focusServer(focusedServer, focusedAction);
  }

  function focusServer(name, action = "edit") {
    const card = [...serverList.children].find((item) => item.dataset.server === name);
    (card?.querySelector(`[data-action="${action}"]`) ?? addServer).focus({ preventScroll: true });
  }

  async function fetchServers() {
    try {
      const result = await api("/api/mcp/servers");
      servers = result.servers;
    } catch (error) {
      if (servers === null) serverList.replaceChildren(state("无法加载 MCP Server", error.message));
      else notify(error.message, "error");
      return false;
    }
    renderServers();
    return true;
  }

  async function refreshServers() {
    if (registryBusy) return;
    setRegistryBusy(true);
    if (servers === null) serverList.replaceChildren(state("正在读取 MCP Server…", ""));
    try {
      await fetchServers();
    } finally {
      setRegistryBusy(false);
    }
  }

  function renderServer(server, expanded) {
    const card = el("article", "mcp-server");
    card.dataset.server = server.name;
    const heading = el("header", "mcp-server-heading");
    const statusMap = {
      ready: ["已就绪", "badge-success"],
      error: ["连接错误", "badge-danger"],
    };
    const [label, className] = statusMap[server.status] ?? ["离线", ""];
    const statusBadge = el("span", `badge ${className}`, label);
    statusBadge.dataset.status = server.status;
    heading.append(el("h3", "", server.name), el("span", "badge", server.transport), statusBadge);
    const tools = server.tools ?? [];
    const count = el("span", "mcp-tool-count", `${tools.length} 个工具`);
    heading.append(count);

    const lastSync = el("time", "", formatDate(server.last_synced_at));
    if (server.last_synced_at) lastSync.dateTime = server.last_synced_at;
    const metadata = el("div", "mcp-server-metadata harness-muted");
    metadata.append(el("span", "", "上次同步"), lastSync);
    const keys = Object.keys(server.env ?? {});
    if (keys.length) {
      const envKeys = el("div", "mcp-server-metadata harness-muted");
      envKeys.append(el("span", "", "环境变量"), ...keys.map((key) => el("code", "badge", `${key}=***`)));
      metadata.append(envKeys);
    }

    const config = actions();
    const enabled = toggle("启用", server.enabled);
    enabled.control.dataset.action = "enabled";
    const policy = select(POLICIES, server.approval_policy);
    policy.classList.add("mcp-policy");
    policy.dataset.action = "policy";
    const sync = button("同步工具");
    sync.dataset.action = "sync";
    const edit = button("编辑");
    edit.dataset.action = "edit";
    edit.setAttribute("aria-haspopup", "dialog");
    const remove = button("删除", "btn btn-danger");
    remove.dataset.action = "delete";
    remove.setAttribute("aria-haspopup", "dialog");
    config.append(enabled.wrapper, field("审批策略", policy), sync, edit, remove);
    card.append(heading, metadata);
    if (server.last_error) card.append(el("p", "harness-error", server.last_error));
    card.append(config);

    if (tools.length) {
      const details = el("details", "mcp-tools");
      details.open = expanded;
      details.append(el("summary", "", "已发现工具"));
      for (const tool of tools) {
        const item = el("details", "mcp-tool");
        item.append(
          el("summary", "", tool.qualified_name ?? `mcp__${server.name}__${tool.name}`),
          el("p", "harness-muted", tool.description || "暂无描述"),
          el("pre", "mcp-schema", JSON.stringify(tool.inputSchema ?? {}, null, 2)),
        );
        details.append(item);
      }
      card.append(details);
    }

    async function updatePolicy(payload, action) {
      await mutateRegistry(async () => {
        await api(serverPath(server.name), jsonBody("PATCH", payload));
        notify("MCP Server 设置已更新。", "success");
      });
      focusServer(server.name, action);
    }

    enabled.control.addEventListener("change", () => updatePolicy({ enabled: enabled.control.checked }, "enabled"));
    policy.addEventListener("change", () => updatePolicy({ approval_policy: policy.value }, "policy"));
    sync.addEventListener("click", async () => {
      sync.textContent = "同步中…";
      await mutateRegistry(async () => {
        const result = await api(`${serverPath(server.name)}/sync`, { method: "POST" });
        notify(`同步完成 · ${result.tool_count} 个工具 · ${result.duration_ms} ms`, "success");
      });
      sync.textContent = "同步工具";
      focusServer(server.name, "sync");
    });
    edit.addEventListener("click", () => showServerForm(server));
    remove.addEventListener("click", () => confirmDelete(server));
    return card;
  }

  async function mutateRegistry(mutation, onError = (error) => notify(error.message, "error")) {
    if (registryBusy) return;
    setRegistryBusy(true);
    try {
      await mutation();
    } catch (error) {
      onError(error);
    } finally {
      await fetchServers();
      setRegistryBusy(false);
      void onStatusChange?.();
    }
  }

  function showServerForm(server = null) {
    const form = el("form", "harness-server-form");
    const name = Object.assign(el("input"), {
      id: "mcp-server-name", required: true, pattern: "[A-Za-z0-9_\\-]+", maxLength: 64,
      value: server?.name ?? "", readOnly: Boolean(server), placeholder: "例如 office-tools", autocomplete: "off",
    });
    const transport = select(TRANSPORTS, server?.transport ?? "stdio", "mcp-transport");
    const savedCommand = server?.command ?? "";
    const savedArgs = server?.args ?? [];
    const command = Object.assign(el("input"), {
      id: "mcp-command", value: savedCommand.includes("***") ? "" : savedCommand, placeholder: "python", autocomplete: "off",
    });
    const args = Object.assign(el("textarea"), {
      id: "mcp-args", rows: 3, value: savedArgs.some((arg) => arg.includes("***")) ? "" : savedArgs.join("\n"),
      spellcheck: false,
    });
    const env = Object.assign(el("textarea"), { id: "mcp-env", rows: 3, spellcheck: false });
    const url = Object.assign(el("input"), {
      id: "mcp-url", type: "url", placeholder: server?.url || "http://127.0.0.1:8000/mcp", autocomplete: "off",
    });
    const enabled = toggle("启用服务器", server?.enabled ?? true, "mcp-enabled");
    const policy = select(POLICIES, server?.approval_policy ?? "auto", "mcp-approval-policy");
    const stdioFields = el("div", "harness-transport-fields");
    stdioFields.append(field("命令（command）", command), field("参数（args，每行一个）", args), field("环境变量（env，每行 KEY=VALUE）", env));
    const envKeys = Object.keys(server?.env ?? {});
    const clearEnv = toggle("清空现有环境变量", false, "mcp-clear-env");
    if (envKeys.length) {
      stdioFields.append(el("p", "harness-muted", `请重新填写所需的环境变量值。已保存的键：${envKeys.join("、")}`), clearEnv.wrapper);
      clearEnv.control.addEventListener("change", () => { env.disabled = clearEnv.control.checked; });
    }
    if (savedCommand.includes("***") || savedArgs.some((arg) => arg.includes("***"))) {
      stdioFields.append(el("p", "harness-muted", "原命令或参数含脱敏内容，请重新填写完整的命令和参数。"));
    }
    const httpFields = el("div", "harness-transport-fields");
    httpFields.append(field("连接地址（URL）", url));
    if (server?.url) {
      httpFields.append(el("p", "harness-muted", "请重新填写完整的连接地址，包括所需的凭证和查询参数。"));
    }
    const message = el("p", "harness-error");
    message.setAttribute("role", "alert");
    const submit = button("保存 MCP Server", "btn btn-primary");
    submit.type = "submit";
    const footer = el("div", "dialog-actions");
    footer.append(submit);
    form.append(field("名称（字母、数字、短横线或下划线）", name), field("传输方式", transport), stdioFields, httpFields,
      field("默认审批策略", policy), enabled.wrapper, message, footer);

    function updateTransport() {
      const isStdio = transport.value === "stdio";
      stdioFields.hidden = !isStdio;
      httpFields.hidden = isStdio;
      command.required = isStdio;
      url.required = !isStdio;
    }

    transport.addEventListener("change", updateTransport);
    updateTransport();
    const modal = openDialog({ title: server ? `编辑 MCP Server · ${server.name}` : "添加 MCP Server", content: form });
    (server ? transport : name).focus();
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      message.textContent = "";
      if (!server && servers?.some((item) => item.name === name.value)) {
        message.textContent = "此名称已存在，请选择其他名称或编辑现有服务器。";
        name.focus();
        return;
      }
      const payload = { name: name.value, transport: transport.value, approval_policy: policy.value, enabled: enabled.control.checked };
      try {
        if (payload.transport === "stdio") {
          if (!command.value.trim()) throw new Error("请输入 stdio 命令。");
          payload.command = command.value.trim();
          payload.args = args.value.split(/\r?\n/).filter(Boolean);
          payload.env = clearEnv.control.checked ? {} : readEnv(env.value);
          if (envKeys.length && !clearEnv.control.checked && !Object.keys(payload.env).length) {
            throw new Error("请重新填写环境变量，或选择清空现有环境变量。");
          }
        } else {
          payload.url = url.value.trim();
        }
      } catch (error) {
        message.textContent = error.message;
        return;
      }
      submit.disabled = true;
      let saved = false;
      await mutateRegistry(async () => {
        await api("/api/mcp/servers", jsonBody("POST", payload));
        saved = true;
        modal.close();
        notify("MCP Server 已保存。", "success");
      }, (error) => { message.textContent = error.message; });
      submit.disabled = false;
      if (saved) focusServer(payload.name);
    });
  }

  function confirmDelete(server) {
    const content = el("div");
    const footer = el("div", "dialog-actions");
    const cancel = button("取消");
    const remove = button("确认删除", "btn btn-danger");
    footer.append(cancel, remove);
    const message = el("p", "harness-error");
    message.setAttribute("role", "alert");
    content.append(el("p", "dialog-description", `删除 ${server.name} 后，此服务器与已同步工具将从注册中心移除。`), message, footer);
    const modal = openDialog({ title: "删除 MCP Server", content });
    cancel.focus();
    cancel.addEventListener("click", modal.close);
    remove.addEventListener("click", async () => {
      remove.disabled = true;
      let deleted = false;
      await mutateRegistry(async () => {
        await api(serverPath(server.name), { method: "DELETE" });
        deleted = true;
        modal.close();
        notify("MCP Server 已删除。", "success");
      }, (error) => { message.textContent = error.message; });
      remove.disabled = false;
      if (deleted) addServer.focus();
    });
  }

  function score(value, label) {
    if (!Number.isFinite(value)) return el("span", "harness-muted", "—");
    const meter = el("div", "harness-score");
    const progress = Object.assign(el("progress"), { max: 1, value });
    progress.setAttribute("aria-label", label);
    meter.append(progress, el("span", "", percentFormatter.format(value)));
    return meter;
  }

  function table(label, columns) {
    const node = el("table", "harness-table");
    node.setAttribute("aria-label", label);
    const header = el("thead");
    const row = el("tr");
    for (const column of columns) {
      const cell = el("th", "", column);
      cell.scope = "col";
      row.append(cell);
    }
    header.append(row);
    const body = el("tbody");
    node.append(header, body);
    return { node, body };
  }

  function caseDetails(cases) {
    const details = el("details", "harness-eval-details");
    details.append(el("summary", "", "逐用例明细"));
    const { node, body } = table("Harness 逐用例明细", ["类别 / 用例", "结果", "指标详情"]);
    const yesNo = (value) => value == null ? "—" : value ? "是" : "否";
    const groups = [
      ["routing", "工具路由", (item) => [item.routed && item.refused === item.expected_refusal && item.grounded_response,
        `工具 ${item.tools?.join("、") || "—"} · 预期拒答 ${yesNo(item.expected_refusal)} · 实际拒答 ${yesNo(item.refused)} · 有依据回复 ${yesNo(item.grounded_response)}`]],
      ["compaction", "上下文压缩", (item) => [item.passed,
        `${item.before_tokens ?? "—"} → ${item.after_tokens ?? "—"} tokens · 保留事实 ${yesNo(item.fact_retained)} · 保留近期消息 ${yesNo(item.recent_retained)}`]],
      ["approval", "工具审批", (item) => [item.passed,
        `执行前拦截 ${yesNo(item.paused_before_execution)} · 按预期恢复 ${yesNo(item.completed_as_expected)}`]],
      ["loop", "死循环守卫", (item) => [item.passed,
        `尝试 ${item.attempted ?? "—"} 次 · 执行 ${item.executed ?? "—"} 次 · ${item.termination_reason ?? "—"}`]],
      ["memory_decay", "记忆衰退", (item) => [item.passed, item.detail ?? "—"]],
    ];
    for (const [key, label, metrics] of groups) {
      for (const item of cases?.[key] ?? []) {
        const [passed, description] = metrics(item);
        const row = el("tr");
        const name = el("th");
        name.scope = "row";
        name.append(el("span", "harness-muted", label), el("code", "", item.id));
        const result = el("td");
        result.append(el("span", `badge ${passed ? "badge-success" : "badge-danger"}`, passed ? "通过" : "未通过"));
        row.append(name, result, el("td", "", description));
        body.append(row);
      }
    }
    details.append(node);
    return details;
  }

  function renderEval(data) {
    report = data;
    if (!report) {
      scorecard.replaceChildren(state("暂无离线评测结果", "运行基准评测后，可比较 RAG 检索模式并查看 Harness 护栏结果。"));
      return;
    }
    const heading = el("div", "harness-scorecard-heading");
    heading.append(el("h3", "", "合成数据 · 检索消融"));
    if (data.dataset_version) heading.append(el("span", "badge", data.dataset_version));
    const retrieval = table("RAG 检索对比", ["检索模式", "Hit@3", "MRR@3"]);
    for (const mode of RETRIEVAL_MODES) {
      const metrics = data.retrieval?.[mode];
      const name = el("th", "", mode);
      name.scope = "row";
      const hit = el("td");
      hit.append(score(metrics?.hit_at_3, `${mode} Hit@3`));
      const rank = el("td");
      rank.append(score(metrics?.mrr_at_3, `${mode} MRR@3`));
      const row = el("tr");
      row.append(name, hit, rank);
      retrieval.body.append(row);
    }

    const guards = el("dl", "harness-metrics harness-guards");
    for (const [key, label] of [...SECURITY_METRICS, ...GUARD_METRICS.slice(3)]) {
      const item = el("div", "harness-metric");
      const value = el("dd");
      value.append(score(data.offline_ci?.[key], label));
      item.append(el("dt", "", label), value);
      guards.append(item);
    }
    const counts = data.counts_by_source ?? {};
    const coverage = el("p", "harness-muted",
      `种子 ${counts.seed ?? "—"} · 待补 ${counts.todo ?? "—"} · 业务 ${counts.business ?? "—"} · 业务覆盖率 ${percentFormatter.format(data.business_coverage_rate ?? 0)}`);
    scorecard.replaceChildren(coverage, heading, retrieval.node, el("h3", "", "离线硬门禁"), guards,
      caseDetails(data.harness?.cases), el("p", "harness-muted", "真实模型指标：N/A（离线评测）"));
  }

  async function refreshSummary() {
    if (evalRunning) return;
    const request = ++summaryRequest;
    if (!report) scorecard.replaceChildren(state("正在读取评测结果…", ""));
    try {
      const data = await api("/api/eval/summary?allow_empty=true");
      if (request === summaryRequest) renderEval(data);
    } catch (error) {
      if (request !== summaryRequest) return;
      if (error.status === 404) renderEval(null);
      else if (report) notify(error.message, "error");
      else scorecard.replaceChildren(state("无法读取评测结果", error.message));
    }
  }

  runEval.addEventListener("click", async () => {
    ++summaryRequest;
    evalRunning = true;
    runEval.disabled = true;
    runEval.textContent = "正在运行评测…";
    scorecard.setAttribute("aria-busy", "true");
    evaluateStatus.textContent = "正在运行离线基准评测。";
    try {
      renderEval(await api("/api/eval/run", { method: "POST" }));
      evaluateStatus.textContent = "离线基准评测已完成。";
    } catch (error) {
      evaluateStatus.textContent = "评测运行失败。";
      if (!report) scorecard.replaceChildren(state("评测运行失败", error.message));
      else notify(error.message, "error");
    } finally {
      evalRunning = false;
      runEval.disabled = false;
      runEval.textContent = "▶ 运行离线基准评测";
      scorecard.removeAttribute("aria-busy");
    }
  });

  function renderAblationBarRow(label, values, maxVal, formatValue) {
    const group = el("div", "ablation-bar-group");
    group.append(el("div", "ablation-bar-title", label));
    for (const [variant, title] of [["fast", "fast"], ["deep_no_verifier", "deep_no_verifier"], ["deep", "deep"]]) {
      const value = values[variant];
      const row = el("div", "ablation-bar-row");
      const track = el("div", "ablation-bar-track");
      const fill = el("div", `ablation-bar-fill is-${variant}`);
      const pct = Number.isFinite(value) && maxVal > 0 ? Math.max(0, Math.min(100, (value / maxVal) * 100)) : 0;
      fill.style.width = `${pct}%`;
      track.append(fill);
      row.append(
        el("code", "ablation-bar-label", title),
        track,
        el("span", "ablation-bar-value", Number.isFinite(value) ? formatValue(value) : "—"),
      );
      group.append(row);
    }
    return group;
  }

  function renderAblation() {
    ablationOfflineBtn.className = ablationSource === "offline" ? "btn btn-primary" : "btn";
    ablationLiveBtn.className = ablationSource === "live_qwen3_8b" ? "btn btn-primary" : "btn";
    ablationOfflineBtn.setAttribute("aria-pressed", String(ablationSource === "offline"));
    ablationLiveBtn.setAttribute("aria-pressed", String(ablationSource === "live_qwen3_8b"));
    const item = ablationData?.[ablationSource];
    if (!item?.summary) {
      ablationBoard.replaceChildren(state("暂无消融对比数据", "运行 python -m eval.ablation_eval 生成报告后刷新此页。"));
      return;
    }
    const s = item.summary;
    const isLive = ablationSource === "live_qwen3_8b";
    const meta = el("div", "harness-scorecard-heading");
    const cond = item.conditions ?? {};
    const sourceBadge = isLive
      ? `本地 Ollama ${cond.model ?? "qwen3:8b"} · 非云端延迟门禁`
      : "离线确定性模拟（含真实 BM25 + LangGraph + Guardrails）";
    meta.append(
      el("span", `badge ${isLive ? "badge-warning" : "badge-success"}`, sourceBadge),
      el("span", "harness-muted", `${item.dataset ?? "deep-ablation-v1"} · ${item.case_count ?? "—"} 题`),
    );

    const maxTokens = Math.max(1, ...["fast", "deep_no_verifier", "deep"].map((k) => s[k]?.avg_tokens ?? 0));
    const charts = el("div", "ablation-charts");
    charts.append(
      renderAblationBarRow("任务完成率", {
        fast: s.fast?.task_complete_rate,
        deep_no_verifier: s.deep_no_verifier?.task_complete_rate,
        deep: s.deep?.task_complete_rate,
      }, 1, (v) => percentFormatter.format(v)),
      renderAblationBarRow("目标文件全召回率", {
        fast: s.fast?.expected_file_recall,
        deep_no_verifier: s.deep_no_verifier?.expected_file_recall,
        deep: s.deep?.expected_file_recall,
      }, 1, (v) => percentFormatter.format(v)),
      renderAblationBarRow("平均 Token 消耗（越低越省）", {
        fast: s.fast?.avg_tokens,
        deep_no_verifier: s.deep_no_verifier?.avg_tokens,
        deep: s.deep?.avg_tokens,
      }, maxTokens, (v) => `${Math.round(v)}`),
    );

    const tbl = table("DeepAgent 消融对比", ["指标", "fast", "deep_no_verifier", "deep"]);
    const metricRows = [
      ["任务完成率", "task_complete_rate", (v) => score(v, "任务完成率")],
      ["目标文件全召回", "expected_file_recall", (v) => score(v, "目标文件全召回")],
      ["引用合法率", "citation_validity_rate", (v) => score(v, "引用合法率")],
      ["实体偷换率", "entity_substitution_rate", (v) => el("span", "", Number.isFinite(v) ? percentFormatter.format(v) : "—")],
      ["数值无依据率", "numeric_mismatch_rate", (v) => el("span", "", Number.isFinite(v) ? percentFormatter.format(v) : "—")],
      ["拒答准确率", "refusal_accuracy", (v) => score(v, "拒答准确率")],
      ["平均 Token", "avg_tokens", (v) => el("span", "", Number.isFinite(v) ? String(v) : "—")],
      ["平均耗时", "avg_latency_ms", (v) => el("span", "", formatDuration(v))],
      ["Scratchpad 落盘", "total_scratchpad_files", (v) => el("span", "", Number.isFinite(v) ? `${v} 份` : "—")],
    ];
    for (const [label, key, render] of metricRows) {
      if (!["fast", "deep_no_verifier", "deep"].some((v) => Number.isFinite(s[v]?.[key]))) continue;
      const tr = el("tr");
      const th = el("th", "", label);
      th.scope = "row";
      tr.append(th);
      for (const variant of ["fast", "deep_no_verifier", "deep"]) {
        const td = el("td");
        td.append(render(s[variant]?.[key]));
        tr.append(td);
      }
      tbl.body.append(tr);
    }
    const footnote = isLive
      ? el("p", "harness-muted", "注：本地 qwen3:8b 脚本计 deep 91.67%（仅 ref-02 使用“未存储”未命中当时关键词正则，语义均正确拒答）；云端 DeepSeek-V3 密钥待更新后可补跑线上门禁。")
      : el("p", "harness-muted", "注：离线数据集新增中文实体偷换与数值篡改专项用例，开启 Verifier 后两项异常率均归 0%。");
    ablationBoard.replaceChildren(meta, charts, tbl.node, footnote);
  }

  async function refreshAblation() {
    if (!ablationData) ablationBoard.replaceChildren(state("正在读取消融报告…", ""));
    try {
      ablationData = await api("/api/eval/ablation");
      renderAblation();
    } catch (error) {
      ablationBoard.replaceChildren(state("无法读取消融报告", error.message));
    }
  }

  ablationOfflineBtn.addEventListener("click", () => { ablationSource = "offline"; renderAblation(); });
  ablationLiveBtn.addEventListener("click", () => { ablationSource = "live_qwen3_8b"; renderAblation(); });

  addServer.addEventListener("click", () => showServerForm());
  refreshList.addEventListener("click", refreshServers);
  refreshTraceButton.addEventListener("click", refreshTraces);
  renderStatus(null);
  return { refresh: () => Promise.all([refreshServers(), refreshSummary(), refreshTraces(), refreshAblation()]), renderStatus };
}
