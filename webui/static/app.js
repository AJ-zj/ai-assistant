import { initChat } from "./chat.js";
import { initKnowledge } from "./knowledge.js";
import { initHarness, sandboxModeLabel } from "./harness.js";
import { initMemory } from "./memory.js";
import { initRecorder } from "./recorder.js";
import { accountFetch, initAccount } from "./auth.js";

const byId = (id) => document.getElementById(id);
const svgNamespace = "http://www.w3.org/2000/svg";

function el(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = String(text);
  return node;
}

function icon(name) {
  const svg = document.createElementNS(svgNamespace, "svg");
  const use = document.createElementNS(svgNamespace, "use");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

async function api(path, options) {
  const response = await accountFetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const details = data?.detail ?? data?.msg ?? data?.message;
    const validation = data?.errors?.map((item) => item.msg).filter(Boolean).join("，");
    const error = new Error(validation || (typeof details === "string" && details) || `请求失败（HTTP ${response.status}）`);
    error.status = response.status;
    error.detail = details;
    throw error;
  }
  return data;
}

function notify(message, type = "info") {
  const toast = el("div", `toast toast-${type}`);
  toast.append(icon(type === "error" ? "warning" : type === "success" ? "check" : "activity"), el("span", "", message));
  const region = byId("toast-region");
  if (region.children.length >= 3) region.firstElementChild.remove();
  region.append(toast);
  setTimeout(() => toast.remove(), 4200);
}

async function copyText(value, success = "已复制到剪贴板", feedback = notify) {
  try {
    await navigator.clipboard.writeText(value);
    feedback(success, "success");
  } catch {
    feedback("复制失败，请手动选中文字", "error");
  }
}

let dialogCounter = 0;

function openDialog({ title, content, className = "", closeLabel = "关闭" }) {
  const dialog = el("dialog", `app-dialog ${className}`);
  const heading = el("h2", "", title);
  heading.id = `dialog-title-${++dialogCounter}`;
  dialog.setAttribute("aria-labelledby", heading.id);
  const close = () => dialog.close();
  const closeButton = el("button", "icon-button");
  closeButton.type = "button";
  closeButton.setAttribute("aria-label", closeLabel);
  closeButton.title = closeLabel;
  closeButton.append(icon("close"));
  closeButton.addEventListener("click", close);
  const head = el("div", "dialog-head");
  head.append(heading, closeButton);
  const body = el("div", "dialog-body");
  body.append(content);
  dialog.append(head, body);
  dialog.addEventListener("close", () => dialog.remove(), { once: true });
  document.body.append(dialog);
  dialog.showModal();
  return { dialog, close };
}

const themeToggle = byId("theme-toggle");

function setTheme(dark) {
  const label = dark ? "切换亮色主题" : "切换深色主题";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  themeToggle.setAttribute("aria-pressed", String(dark));
  themeToggle.setAttribute("aria-label", label);
  themeToggle.title = label;
  themeToggle.replaceChildren(icon(dark ? "sun" : "moon"));
}

try {
  setTheme(localStorage.getItem("sterlet-theme") === "dark");
} catch {
  setTheme(false);
}
themeToggle.addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  setTheme(dark);
  try {
    localStorage.setItem("sterlet-theme", dark ? "dark" : "light");
  } catch {
    // Theme switching still works when browser storage is unavailable.
  }
});

const workspace = byId("workspace");
const sidebar = byId("sidebar");
const main = byId("main-workspace");
const sidebarToggle = byId("sidebar-toggle");
const sidebarBackdrop = byId("sidebar-backdrop");
const drawerClose = byId("drawer-close");
const mobile = matchMedia("(max-width: 768px)");
let desktopCollapsed = false;
let drawerOpen = false;

function renderSidebar() {
  const activeDrawer = mobile.matches && drawerOpen;
  const expanded = mobile.matches ? activeDrawer : !desktopCollapsed;
  workspace.classList.toggle("sidebar-collapsed", desktopCollapsed);
  workspace.classList.toggle("drawer-open", activeDrawer);
  sidebar.inert = !expanded;
  main.inert = activeDrawer;
  sidebarBackdrop.hidden = !activeDrawer;
  sidebarToggle.setAttribute("aria-expanded", String(expanded));
  const label = expanded ? "收起侧边栏" : "打开侧边栏";
  sidebarToggle.setAttribute("aria-label", label);
  sidebarToggle.title = label;
  if (activeDrawer) {
    sidebar.setAttribute("role", "dialog");
    sidebar.setAttribute("aria-modal", "true");
  } else {
    sidebar.removeAttribute("role");
    sidebar.removeAttribute("aria-modal");
  }
}

function closeDrawer(restoreFocus = true) {
  if (!drawerOpen) return;
  drawerOpen = false;
  renderSidebar();
  if (restoreFocus && mobile.matches) sidebarToggle.focus();
}

sidebarToggle.addEventListener("click", () => {
  if (mobile.matches) {
    drawerOpen = true;
    renderSidebar();
    drawerClose.focus();
  } else {
    desktopCollapsed = !desktopCollapsed;
    renderSidebar();
  }
});
drawerClose.addEventListener("click", () => closeDrawer());
sidebarBackdrop.addEventListener("click", () => closeDrawer());
sidebar.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && drawerOpen) closeDrawer();
});
mobile.addEventListener("change", () => {
  drawerOpen = false;
  renderSidebar();
});
renderSidebar();

const views = {
  chat: "智能对话",
  knowledge: "知识库中心",
  harness: "Harness 与 MCP",
  memory: "记忆中心",
  recorder: "录音室",
};
let activeView = "chat";

function showView(view) {
  const showingChat = view === "chat";
  const changed = activeView !== view;
  activeView = view;
  workspace.dataset.view = view;
  for (const name of Object.keys(views)) {
    const current = name === view;
    byId(`${name}-view`).hidden = !current;
    const button = byId(`nav-${name}`);
    if (current) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  byId("chat-controls").hidden = !showingChat;
  byId("chat-breadcrumb").hidden = !showingChat;
  byId("view-label").textContent = views[view];
  closeDrawer();
  if (changed && view === "knowledge") void knowledge.activate();
  if (changed && view === "harness") {
    void harness.refresh();
    void refreshStatus();
  }
  if (changed && view === "memory") void memory.activate();
  if (changed && view === "recorder") void recorder.activate();
}

function formatTokenUsage(usage) {
  if (usage?.source === "provider" && Number.isFinite(usage.input_tokens) && Number.isFinite(usage.output_tokens)) {
    return `↑${usage.input_tokens} ↓${usage.output_tokens} tokens`;
  }
  if (Number.isFinite(usage?.total_tokens)) {
    return `${usage.source === "provider" ? "" : "估算 "}${usage.total_tokens} tokens`;
  }
  return "";
}

const shared = { api, el, icon, openDialog, notify, formatTokenUsage, copyText };
const chat = initChat({
  ...shared,
  accountFetch,
  onSessionOpen: () => showView("chat"),
  previewCitation: (cite) => knowledge.previewCitation(cite),
  onDataChanged: () => void refreshStatus(),
});
const knowledge = initKnowledge({
  ...shared,
  onChanged: () => {
    void refreshStatus(true);
    void refreshScope();
  },
});
const harness = initHarness({ ...shared, onStatusChange: () => refreshStatus(true) });
const memory = initMemory({ ...shared, onChanged: () => refreshStatus(true) });
const recorder = initRecorder();
for (const name of Object.keys(views)) {
  byId(`nav-${name}`).addEventListener("click", () => showView(name));
}
byId("welcome-knowledge").addEventListener("click", () => showView("knowledge"));

let scopeRequest = 0;
async function refreshScope() {
  const request = ++scopeRequest;
  try {
    const data = await api("/knowledgebase/list_kbs");
    if (request === scopeRequest) chat.setKnowledgeBases(data.knowledgebases ?? []);
  } catch {
    if (request === scopeRequest) notify("暂时无法读取知识库列表。", "error");
  }
}

const modelBadge = byId("system-model");
const keyBadge = byId("system-key");
const kbSummary = byId("system-kb");
const harnessSummary = byId("system-harness");
let statusData;
let statusRequest;
let queuedStatusRequest;

function rerankMode(rerank) {
  return { online: "在线", offline: "离线" }[rerank?.mode] ?? "—";
}

function renderStatus(data) {
  const model = data.model || "模型未配置";
  modelBadge.textContent = model.split("/").at(-1) || model;
  modelBadge.title = model;
  keyBadge.textContent = data.api_key_configured ? "已就绪" : "未配置演示模式";
  keyBadge.className = `badge ${data.api_key_configured ? "badge-success" : "badge-warning"}`;
  const kb = data.knowledge_base ?? {};
  kbSummary.textContent = `${kb.kb_count ?? 0} 库 · ${kb.chunk_count ?? 0} 切片`;
  const checkpointer = data.harness?.checkpointer === "AsyncSqliteSaver" ? "SQLite 检查点" : (data.harness?.checkpointer ?? "—");
  harnessSummary.textContent = `精排 ${rerankMode(data.rerank)} · MCP ${data.mcp?.enabled_tools ?? 0} · ${checkpointer}`;
  harness.renderStatus(data);
}

function refreshStatus(force = false) {
  if (statusRequest) {
    if (!force) return statusRequest;
    queuedStatusRequest ??= statusRequest.then(() => {
      queuedStatusRequest = undefined;
      return refreshStatus(true);
    });
    return queuedStatusRequest;
  }
  statusRequest = api("/api/status")
    .then((data) => {
      statusData = data;
      renderStatus(data);
      return data;
    })
    .catch(() => {
      modelBadge.textContent = "状态暂不可用";
      modelBadge.removeAttribute("title");
      keyBadge.textContent = "获取失败";
      keyBadge.className = "badge badge-warning";
      kbSummary.textContent = "无法读取知识库概览";
      harnessSummary.textContent = "无法读取 Harness 概览";
      return null;
    })
    .finally(() => { statusRequest = undefined; });
  return statusRequest;
}

function providers(title, channels, config) {
  const section = el("section");
  const list = el("div", "provider-list");
  for (const [index, [key, label, fallback]] of channels.entries()) {
    const configured = Boolean(config?.[key]?.configured);
    const state = configured ? (fallback ? "免 Key 兜底" : "已配置") : "未配置 · 自动跳过";
    const badge = el("span", `badge ${configured ? "badge-success" : "badge-warning"}`, state);
    const row = el("div", "provider-row");
    row.append(el("span", "", `${index + 1}. ${label}`), badge);
    list.append(row);
  }
  section.append(el("h3", "", title), list);
  return section;
}

function renderSystemDetails(content, data) {
  const kb = data.knowledge_base ?? {};
  const summary = el("div", "system-summary");
  summary.append(
    el("span", "badge", data.model || "模型未配置"),
    el("span", `badge ${data.api_key_configured ? "badge-success" : "badge-warning"}`, data.api_key_configured ? "API Key 已就绪" : "API Key 未配置 · 演示模式"),
    el("span", "badge", `${kb.kb_count ?? 0} 库 · ${kb.doc_count ?? 0} 文档 · ${kb.chunk_count ?? 0} 切片`),
  );
  const tools = el("section");
  const toolList = el("div", "tool-list");
  for (const tool of data.tools ?? []) {
    const details = el("details", "system-tool");
    details.append(
      el("summary", "", tool.name),
      el("p", "", tool.description),
      el("pre", "", JSON.stringify(tool.input_schema, null, 2)),
    );
    toolList.append(details);
  }
  tools.append(el("h3", "", `内置工具 · ${toolList.childElementCount}`), toolList);
  const harnessOverview = el("section");
  const harnessList = el("dl", "system-harness-list");
  const mcp = data.mcp ?? {};
  const harnessStatus = data.harness ?? {};
  const vector = data.vector_store ?? {};
  const sandbox = data.sandbox ?? {};
  const observability = data.observability ?? {};
  const vision = data.vision ?? {};
  for (const [label, value] of [
    ["Rerank 精排", `${data.rerank?.model ?? "—"} · ${rerankMode(data.rerank)}`],
    ["MCP", mcp.enabled ? `${mcp.enabled_servers ?? 0}/${mcp.configured_servers ?? 0} 个服务启用 · ${mcp.enabled_tools ?? 0} 个工具` : "已关闭"],
    ["Checkpointer", harnessStatus.checkpointer ?? "—"],
    ["默认上下文预算", harnessStatus.context_budget_tokens == null ? "—" : `${harnessStatus.context_budget_tokens} tokens`],
    ["向量引擎", [vector.backend, vector.version].filter(Boolean).join(" · ") || "—"],
    ["沙箱模式", sandboxModeLabel(sandbox.mode)],
    ["OpenTelemetry", observability.otel_available ? `可用 · ${observability.trace_count ?? 0} 条本地追踪` : "不可用"],
    ["LangSmith", observability.langsmith_configured ? "已启用" : "未启用"],
    ["DashScope / Vision", vision.available ? `可用 · ${vision.vision_model ?? "—"}` : "未就绪"],
  ]) {
    const row = el("div", "provider-row");
    row.append(el("dt", "", label), el("dd", "", value));
    harnessList.append(row);
  }
  harnessOverview.append(el("h3", "", "Harness 概览"), harnessList);
  content.replaceChildren(summary);
  if (data.tool_calling_warning) content.append(el("p", "dialog-description", data.tool_calling_warning));
  if (!data.api_key_configured) {
    content.append(el("p", "dialog-description", "演示模式可管理知识库并进行本地检索。配置 SILICONFLOW_API_KEY 后即可使用模型对话。"));
  }
  content.append(
    harnessOverview,
    providers("联网搜索通道", [["bocha", "博查"], ["serpapi", "SerpAPI"], ["bing", "Bing", true]], data.search),
    el("p", "dialog-description", "联网搜索按列出的顺序尝试通道。"),
    tools,
  );
}

byId("system-panel").addEventListener("click", async () => {
  const content = el("div", "system-detail");
  if (statusData) renderSystemDetails(content, statusData);
  else content.append(el("p", "dialog-description", "正在获取系统状态…"));
  const { dialog } = openDialog({ title: "系统与工具能力", content, className: "system-dialog" });
  const data = await refreshStatus();
  if (!dialog.open) return;
  if (data) renderSystemDetails(content, data);
  else content.prepend(el("p", "dialog-description", statusData ? "实时状态获取失败，正在显示上次结果。" : "系统状态暂不可用。"));
});

const startAccount = initAccount(shared);
async function enterWorkspace() {
  try {
    await startAccount();
    workspace.hidden = false;
    void chat.loadSessions();
    void chat.loadExamples();
    void refreshScope();
    void refreshStatus();
    const refreshWhenVisible = () => {
      if (!document.hidden) void refreshStatus();
    };
    setInterval(refreshWhenVisible, 20000);
    document.addEventListener("visibilitychange", refreshWhenVisible);
  } catch {
    const content = el("div", "account-stack");
    content.append(el("p", "", "无法读取工作区状态，请检查服务连接。"));
    const retry = el("button", "btn btn-primary", "重新连接");
    content.append(retry);
    const {dialog} = openDialog({title: "工作区未连接", content});
    dialog.addEventListener("close", () => void enterWorkspace(), {once: true});
    retry.addEventListener("click", () => dialog.close());
  }
}
void enterWorkspace();
