import { currentUserId } from "./auth.js";

const FILE_TYPES = ".pdf,.txt,.md,.csv,.docx,.xlsx,.xls";
const MAX_FILE_SIZE = 50 * 1024 ** 2;
const MAX_FILES = 20;
const PAGE_SIZE = 10;
const CHUNK_PRESETS = [
  { label: "标准中文", size: 400, overlap: 60 },
  { label: "论文 / 英文长文档", size: 800, overlap: 120 },
  { label: "精细条款", size: 250, overlap: 40 },
  { label: "自动结构切分", size: 0, overlap: 0 },
];
const scoreMetrics = [
  ["score", "综合得分"],
  ["vector_score", "向量得分"],
  ["bm25_score", "BM25 得分"],
  ["rerank_score", "精排得分"],
];

const dateFormatter = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "—" : dateFormatter.format(date);
}

function formatSize(bytes) {
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes ?? 0} B`;
}

function jsonBody(value, method = "POST") {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(value),
  };
}

function knowledgePath(name) {
  return `/knowledgebase/${encodeURIComponent(name)}`;
}

export function readAcl(raw) {
  // Malformed historical permissions must never appear public.
  try {
    const ids = JSON.parse(raw);
    if (!Array.isArray(ids) || !ids.every(id => typeof id === "string" && id.trim())) return null;
    return [...new Set(ids)];
  } catch {
    return null;
  }
}

export function parseAclInput(value) {
  const users = [...new Set(value.split(/[,，\r\n]/).map(id => id.trim()).filter(Boolean))];
  let error = "";
  if (value.trim() && !users.length) error = "请输入有效的 user_id，或清空输入框。";
  if (users.length > 1000 || users.some(id => id.length > 128)) {
    error = "最多指定 1000 位成员，每个 user_id 不超过 128 个字符。";
  }
  return { users, error };
}

function setFormDisabled(form, disabled) {
  for (const control of form.elements) control.disabled = disabled;
}

export function pageLabel({ page, sheet }) {
  if (sheet) return page == null ? `工作表 ${sheet}` : `工作表 ${page} · ${sheet}`;
  return page == null ? "" : `第 ${page} 页`;
}

export function initKnowledge({ api, el, icon, openDialog, notify, onChanged }) {
  const view = document.querySelector("#knowledge-view");
  const collection = el("div", "kb-page");
  const workspace = el("div", "kb-page");
  workspace.hidden = true;
  view.replaceChildren(collection, workspace);

  let books = [];
  let selected = null;
  let booksRequest = 0;

  function button(text, iconName, classes = "btn") {
    const control = el("button", classes);
    control.type = "button";
    if (iconName) control.append(icon(iconName));
    if (text) control.append(document.createTextNode(text));
    return control;
  }

  function field(label, control) {
    const wrapper = el("label", "kb-field");
    control.classList.add("field");
    wrapper.append(el("span", "", label), control);
    return wrapper;
  }

  function input(type, attributes) {
    return Object.assign(el("input"), { type, ...attributes });
  }

  function status(text = "", type = "") {
    const message = el("p", `kb-status ${type}`, text);
    message.setAttribute("role", type === "kb-error" ? "alert" : "status");
    return message;
  }

  function emptyState(symbol, heading, hint, action) {
    const box = el("div", "kb-empty");
    const badge = el("div", "kb-tile-icon");
    badge.append(icon(symbol));
    box.append(badge, el("strong", "", heading), el("p", "kb-muted", hint));
    if (action) box.append(action);
    return box;
  }

  function panel(title, description) {
    const section = el("section", "kb-panel");
    const heading = el("div", "kb-panel-heading");
    heading.append(el("h2", "", title), el("p", "kb-muted", description));
    section.append(heading);
    return section;
  }

  const header = el("header", "kb-page-heading");
  const introductory = el("div");
  introductory.append(
    el("h1", "", "知识库中心"),
    el("p", "kb-muted", "管理私有文档，检查切片内容，并验证检索结果。"),
  );
  const create = button("新建知识库", "plus", "btn btn-primary");
  create.id = "kb-create";
  create.addEventListener("click", createBook);
  header.append(introductory, create);

  const list = el("div", "kb-list");
  list.append(status("正在加载知识库…"));
  collection.append(header, list);

  function showCollection(restoreFocus = false) {
    const previous = selected?.name;
    selected = null;
    workspace.hidden = true;
    workspace.replaceChildren();
    collection.hidden = false;
    view.scrollTop = 0;
    if (restoreFocus) {
      const card = [...list.querySelectorAll(".kb-book")].find((item) => item.dataset.name === previous);
      (card ?? create).focus();
    }
  }

  function renderBooks() {
    if (!books.length) {
      const start = button("创建第一个知识库", "plus", "btn");
      start.addEventListener("click", createBook);
      list.replaceChildren(emptyState("books", "还没有知识库", "新建知识库后，即可上传文档并开始检索。", start));
      return;
    }

    const sorted = [...books].sort((a, b) => (b.updated_at ?? "").localeCompare(a.updated_at ?? ""));
    list.replaceChildren(...sorted.map((book) => {
      const card = button("", null, "kb-book");
      card.dataset.name = book.kb_name;
      const cardTop = el("span", "kb-card-top");
      const badge = el("span", "kb-tile-icon");
      badge.append(icon("book"));
      cardTop.append(badge, icon("arrow-right"));
      const metrics = el("span", "kb-card-meta");
      const updated = el("time", "", formatDate(book.updated_at));
      if (book.updated_at) updated.dateTime = book.updated_at;
      metrics.append(
        el("span", "", `${book.doc_count ?? 0} 个文档 · ${book.chunk_count ?? 0} 个切片`),
        updated,
      );
      card.append(cardTop, el("strong", "", book.kb_name), el("span", "kb-card-description", book.kb_info || "暂无简介"), metrics);
      card.addEventListener("click", () => openBook(book));
      return card;
    }));
  }

  async function refreshBooks() {
    const request = ++booksRequest;
    try {
      const result = await api("/knowledgebase/list_kbs");
      if (request !== booksRequest) return;
      books = result.knowledgebases;
      renderBooks();
      if (selected) {
        const updated = books.find((book) => book.kb_name === selected.name);
        if (updated) updateBookHeader(selected, updated);
        else showCollection();
      }
    } catch (error) {
      if (request !== booksRequest) return;
      if (books.length) {
        notify(error.message, "error");
        return;
      }
      const retry = button("重试");
      retry.addEventListener("click", refreshBooks);
      list.replaceChildren(emptyState("books", "无法加载知识库", error.message, retry));
    }
  }

  function createBook() {
    const form = el("form", "kb-dialog-form");
    const name = input("text", { required: true, maxLength: 50, placeholder: "例如：员工手册" });
    const info = Object.assign(el("textarea"), { maxLength: 200, rows: 3, placeholder: "记录知识库中保存的内容" });
    const message = status("", "kb-error");
    const submit = button("创建知识库", "plus", "btn btn-primary");
    submit.type = "submit";
    const actions = el("div", "kb-dialog-actions");
    actions.append(submit);
    form.append(field("知识库名称", name), field("简介（选填）", info), message, actions);
    const modal = openDialog({ title: "新建知识库", content: form });
    name.focus();
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const value = name.value.trim();
      if (!value) {
        message.textContent = "请输入知识库名称。";
        name.focus();
        return;
      }
      submit.disabled = true;
      message.textContent = "";
      try {
        await api("/knowledgebase/create_kb", jsonBody({ kb_name: value, kb_info: info.value.trim() }));
        modal.close();
        notify("知识库已创建");
        await refreshBooks();
        const book = books.find((entry) => entry.kb_name === value);
        if (book && !view.hidden && !selected) openBook(book);
        onChanged();
      } catch (error) {
        if (modal.dialog.open) message.textContent = error.message;
        else notify(error.message, "error");
      } finally {
        submit.disabled = false;
      }
    });
  }

  function updateBookHeader(context, book) {
    context.description.textContent = book.kb_info;
    context.description.hidden = !book.kb_info;
    context.metadata.textContent = `${book.doc_count ?? 0} 个文档 · ${book.chunk_count ?? 0} 个切片 · 更新于 ${formatDate(book.updated_at)}`;
  }

  function openBook(book) {
    collection.hidden = true;
    workspace.hidden = false;
    view.scrollTop = 0;

    const back = button("全部知识库", "arrow-left", "btn kb-back");
    back.addEventListener("click", () => showCollection(true));
    const heading = el("header", "kb-detail-heading");
    const title = el("h1", "", book.kb_name);
    title.tabIndex = -1;
    const description = el("p", "kb-muted");
    const metadata = el("p", "kb-muted kb-meta");
    const documentPanel = panel("文档", "查看入库记录，也可以逐段核对文档切片。");
    const documents = el("div");
    documentPanel.append(documents);
    const context = { name: book.kb_name, description, metadata, documents, documentRequest: 0 };
    selected = context;
    updateBookHeader(context, book);
    const toolbar = el("div", "kb-toolbar");
    const result = status();
    result.id = "kb-rebuild-result";
    toolbar.append(back, bookActions(context, result));
    heading.append(toolbar, title, description, metadata, result);
    workspace.replaceChildren(heading, uploadPanel(context), syncPanel(context), documentPanel, retrievalPanel(context));
    title.focus({ preventScroll: true });
    void loadDocuments(context);
  }

  function actionDialog({ title, trigger, submit, content, focus, run }) {
    const form = el("form", "kb-dialog-form");
    const message = status("", "kb-error");
    const actions = el("div", "kb-dialog-actions");
    const cancel = button("取消");
    submit.type = "submit";
    actions.append(cancel, submit);
    form.append(...content, message, actions);
    const modal = openDialog({ title, content: form });
    cancel.addEventListener("click", modal.close);
    (focus ?? cancel).focus();
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (submit.disabled) return;
      trigger.disabled = true;
      setFormDisabled(form, true);
      const label = [...submit.childNodes];
      submit.textContent = "正在处理…";
      message.textContent = "";
      try {
        await run();
        modal.close();
      } catch (error) {
        if (modal.dialog.open) message.textContent = error.message;
        else notify(error.message, "error");
      } finally {
        trigger.disabled = false;
        setFormDisabled(form, false);
        submit.replaceChildren(...label);
        if (modal.dialog.open) (focus ?? cancel).focus();
        else if (!view.hidden && document.activeElement === document.body) {
          const target = trigger.isConnected ? trigger : workspace.querySelector(".kb-back") ?? create;
          target.focus({ preventScroll: true });
        }
      }
    });
  }

  function bookActions(context, result) {
    const actions = el("div", "kb-book-actions");
    const rebuild = button("重建索引", "layers");
    rebuild.id = "kb-rebuild";
    rebuild.addEventListener("click", () => actionDialog({
      title: "重建索引",
      trigger: rebuild,
      submit: button("确认重建", null, "btn btn-primary"),
      content: [el("p", "", `将从「${context.name}」已保存的原件重新切片并重建向量索引，保留各文档的访问权限与切片参数。缺少原件的文档将清空旧切片。`)],
      async run() {
        result.textContent = "";
        const { document_count, missing } = await api(`${knowledgePath(context.name)}/rebuild`, { method: "POST" });
        result.textContent = `重建完成，共 ${document_count} 个文档`;
        if (missing.length) {
          result.append(el("span", "kb-error", `。缺失 ${missing.length} 份原件，请重新上传「${missing.join("」「")}」。`));
        }
        if (selected !== context || view.hidden) notify(result.textContent);
        await updateLibrary(context);
      },
    }));
    const remove = button("删除知识库", "trash", "btn kb-remove");
    remove.id = "kb-delete";
    remove.addEventListener("click", () => actionDialog({
      title: "删除知识库",
      trigger: remove,
      submit: button("确认删除", null, "btn btn-danger"),
      content: [
        el("p", "", `确定删除知识库「${context.name}」吗？`),
        el("p", "kb-error", "此操作将永久删除该库下所有文档、原件与索引，无法撤销。"),
      ],
      async run() {
        const query = new URLSearchParams({ kb_name: context.name });
        await api(`/knowledgebase/delete_kb?${query}`, { method: "DELETE" });
        notify(`知识库「${context.name}」已删除`, "success");
        if (selected === context) showCollection();
        books = books.filter(book => book.kb_name !== context.name);
        renderBooks();
        onChanged();
        await refreshBooks();
      },
    }));
    actions.append(rebuild, remove);
    return actions;
  }

  async function loadDocuments(context) {
    const request = ++context.documentRequest;
    context.documents.replaceChildren(status("正在加载文档…"));
    try {
      const { documents } = await api(`${knowledgePath(context.name)}/docs`);
      if (request !== context.documentRequest) return;
      context.documents.replaceChildren(documentTable(context, documents));
    } catch (error) {
      if (request !== context.documentRequest) return;
      const retry = button("重试");
      retry.addEventListener("click", () => loadDocuments(context));
      context.documents.replaceChildren(status(error.message, "kb-error"), retry);
    }
  }

  function documentTable(context, documents) {
    if (!documents.length) {
      return emptyState("file", "暂无文档", "上传文件后，这里会显示大小、切片数和处理参数。");
    }

    const table = el("table", "kb-table");
    table.setAttribute("role", "table");
    table.setAttribute("aria-label", "知识库文档");
    const headings = ["文件名", "大小", "切片数", "切片 / 重叠", "上传时间", "访问权限", "操作"];
    const head = table.createTHead().insertRow();
    head.parentElement.setAttribute("role", "rowgroup");
    head.setAttribute("role", "row");
    for (const title of headings) {
      const heading = el("th", "", title);
      heading.scope = "col";
      heading.setAttribute("role", "columnheader");
      head.append(heading);
    }
    const body = table.createTBody();
    body.setAttribute("role", "rowgroup");
    for (const document of documents) {
      const row = body.insertRow();
      row.setAttribute("role", "row");
      const users = readAcl(document.allowed_users_json);
      const badge = el("span", "badge kb-acl-badge");
      badge.textContent = !users ? "权限异常" : users.length ? `指定 ${users.length} 位成员` : "全部成员";
      if (!users) badge.classList.add("badge-danger");
      else if (users.length) badge.classList.add("badge-warning");
      for (const [index, value] of [
        document.filename,
        formatSize(document.file_size),
        String(document.chunk_count ?? 0),
        document.chunk_size ? `${document.chunk_size} / ${document.overlap}` : "自动结构（token）",
        formatDate(document.created_at),
        badge,
      ].entries()) {
        const cell = row.insertCell();
        cell.setAttribute("role", "cell");
        cell.dataset.label = headings[index];
        if (index === 0) {
          const filename = el("span", "kb-document-name");
          filename.append(icon("file"), el("span", "", value));
          cell.append(filename);
        } else {
          cell.append(value);
        }
      }
      const actions = row.insertCell();
      actions.setAttribute("role", "cell");
      actions.className = "kb-row-actions";
      actions.dataset.label = headings.at(-1);
      const preview = button("查看切片", null, "btn kb-small");
      preview.addEventListener("click", () => previewChunks(context.name, document.filename, document.chunk_count));
      const access = button("权限", null, "btn kb-small");
      access.addEventListener("click", () => editAcl(context, document.filename, users, access));
      const remove = button("删除", null, "btn kb-small kb-remove");
      remove.addEventListener("click", () => deleteDocument(context, document.filename, remove));
      actions.append(preview, access, remove);
    }
    return table;
  }

  async function updateLibrary(context) {
    await Promise.all([refreshBooks(), selected?.name === context.name && loadDocuments(selected)]);
    onChanged();
  }

  function editAcl(context, filename, users, trigger) {
    const me = currentUserId();
    const ids = Object.assign(el("textarea"), {
      id: "kb-allowed-users", rows: 4, spellcheck: false, value: users?.join("\n") ?? "",
    });
    const warning = status("列表中没有你自己。保存后，本账号将无法列出、预览和检索此文档。", "kb-error");
    warning.id = "kb-acl-warning";
    const include = button("包含我自己", "plus", "btn kb-small");
    const self = el("div", "kb-acl-self");
    self.append(el("span", "kb-muted", `我的 user_id 为 ${me}`), include);

    function checkAccess() {
      const { users } = parseAclInput(ids.value);
      warning.hidden = !users.length || users.includes(me);
      if (warning.hidden) ids.removeAttribute("aria-describedby");
      else ids.setAttribute("aria-describedby", warning.id);
    }
    include.addEventListener("click", () => {
      const { users } = parseAclInput(ids.value);
      if (!users.includes(me)) users.push(me);
      ids.value = users.join("\n");
      checkAccess();
      ids.focus();
    });
    ids.addEventListener("input", checkAccess);
    checkAccess();

    const hint = "留空保存后全部成员可读。填写 user_id 后仅指定成员可读，多个 ID 用逗号或换行分隔。权限仅在本工作空间内生效，不会跨账号共享知识库。";
    const content = [el("p", "", filename), el("p", "dialog-description", hint)];
    if (!users) content.push(status("原权限数据异常，请重新指定成员。直接留空保存会向全部成员开放。", "kb-error"));
    content.push(field("允许读取的 user_id", ids), self, warning);
    actionDialog({
      title: "文档访问权限", trigger, focus: ids, content,
      submit: button("保存权限", null, "btn btn-primary"),
      async run() {
        const { users, error } = parseAclInput(ids.value);
        if (error) throw new Error(error);
        const path = `${knowledgePath(context.name)}/docs/${encodeURIComponent(filename)}/acl`;
        await api(path, jsonBody({ allowed_users: users }, "PATCH"));
        notify("文档访问权限已更新", "success");
        await updateLibrary(context);
      },
    });
  }

  function chunkSettings() {
    const size = input("number", { name: "chunk_size", value: CHUNK_PRESETS[0].size, min: 0, max: 1500, required: true });
    const overlap = input("number", { name: "overlap", value: CHUNK_PRESETS[0].overlap, min: 0, max: 400, required: true });
    const fields = [field("切片长度", size), field("重叠长度", overlap)];
    function valid() {
      if (size.valueAsNumber === 0) return true;
      if (overlap.valueAsNumber < size.valueAsNumber) return true;
      overlap.setCustomValidity("重叠长度必须小于切片长度。");
      overlap.reportValidity();
      overlap.setCustomValidity("");
      return false;
    }
    return { size, overlap, fields, valid };
  }

  function chunkPresets(size, overlap) {
    const presets = el("fieldset", "kb-presets");
    presets.append(el("legend", "sr-only", "切片预设"));
    function highlight() {
      CHUNK_PRESETS.forEach((option, index) => {
        const matches = size.valueAsNumber === option.size && overlap.valueAsNumber === option.overlap;
        presets.elements[index].setAttribute("aria-pressed", String(matches));
      });
    }
    for (const option of CHUNK_PRESETS) {
      const suffix = option === CHUNK_PRESETS[0] ? "，默认" : "";
      const amount = option.size ? `${option.size} / ${option.overlap}` : "500–700 tokens";
      const preset = button(`${option.label}（${amount}${suffix}）`, null, "btn kb-small");
      preset.addEventListener("click", () => {
        size.value = option.size;
        overlap.value = option.overlap;
        highlight();
      });
      presets.append(preset);
    }
    size.addEventListener("input", highlight);
    overlap.addEventListener("input", highlight);
    highlight();
    return presets;
  }

  function syncPanel(context) {
    const section = el("details", "kb-panel kb-sync-panel");
    const summary = el("summary", "", "目录增量同步");
    const hint = el("p", "kb-status", "使用服务器白名单内的目录。将扫描子目录，更新内容有变化的同名文件，跳过未变化的文件。");
    const form = el("form", "kb-upload-settings");
    form.id = "kb-sync";
    const root = input("text", { name: "root", required: true, maxLength: 1000, placeholder: "服务器上的目录路径" });
    const { size, overlap, fields, valid } = chunkSettings();
    const submit = button("开始同步");
    submit.type = "submit";
    form.append(field("目录路径", root), ...fields, submit);
    const receipts = el("div", "kb-receipts");
    receipts.setAttribute("aria-live", "polite");
    form.append(receipts);
    section.append(summary, hint, form);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (submit.disabled) return;
      if (!root.value.trim()) {
        receipts.replaceChildren(status("请输入目录路径。", "kb-error"));
        root.focus();
        return;
      }
      if (!valid()) return;
      setFormDisabled(form, true);
      receipts.replaceChildren(status("正在扫描并同步文件…"));
      try {
        const result = await api("/api/connectors/sync_dir", jsonBody({
          kb_name: context.name, root: root.value.trim(), chunk_size: size.valueAsNumber, overlap: overlap.valueAsNumber,
        }));
        const { scanned, added, updated, skipped, failed } = result;
        const counts = `扫描 ${scanned} · 新增 ${added} · 更新 ${updated} · 跳过 ${skipped} · 失败 ${failed.length}`;
        receipts.replaceChildren(el("p", "kb-receipt", counts));
        for (const { name, error } of failed) receipts.append(el("p", "kb-receipt kb-error", `${name} · ${error}`));
        if (added || updated) await updateLibrary(context);
      } catch (error) {
        const message = error.status === 403 && error.message.includes("CONNECTOR_SYNC_ROOTS")
          ? "尚未配置同步白名单。请在服务器 .env 中设置 CONNECTOR_SYNC_ROOTS，多个目录用逗号分隔，重启服务后重试。"
          : error.message;
        receipts.replaceChildren(status(message, "kb-error"));
      } finally {
        setFormDisabled(form, false);
      }
    });
    return section;
  }

  function uploadPanel(context) {
    const section = panel("上传文档", "支持 PDF、TXT、Markdown、CSV、DOCX、XLSX 和 XLS，每次最多 20 个文件，每个最大 50 MiB。");
    const form = el("form", "kb-upload");
    form.id = "kb-upload";
    const selector = input("file", { accept: FILE_TYPES, multiple: true, hidden: true });
    const picker = button("选择文件或拖到这里", "upload", "kb-drop");
    picker.addEventListener("click", () => selector.click());
    const pending = el("ul", "kb-file-list");
    pending.setAttribute("aria-label", "待上传文件");
    const receipts = el("div", "kb-receipts");
    receipts.setAttribute("aria-live", "polite");
    const settings = el("div", "kb-upload-settings");
    const { size, overlap, fields, valid } = chunkSettings();
    const presets = chunkPresets(size, overlap);
    const submit = button("上传并建立索引", "upload", "btn btn-primary");
    submit.type = "submit";
    submit.disabled = true;
    settings.append(...fields, submit);
    form.append(selector, picker, pending, presets, settings, receipts);
    section.append(form);

    const files = new Map();
    let uploading = false;

    function receipt(name, error = "") {
      const row = el("p", `kb-receipt ${error ? "kb-error" : ""}`);
      row.append(el("strong", "", name), el("span", "", error ? `失败 · ${error}` : "上传成功"));
      receipts.append(row);
    }

    function renderPending() {
      pending.replaceChildren(...[...files.values()].map((file) => {
        const row = el("li", "kb-file");
        const remove = button("移除", null, "btn kb-small");
        remove.disabled = uploading;
        remove.setAttribute("aria-label", `移除 ${file.name}`);
        remove.addEventListener("click", () => {
          files.delete(file.name);
          renderPending();
          const next = pending.querySelector("button") ?? picker;
          next.focus();
        });
        row.append(icon("file"), el("span", "kb-file-name", file.name), el("span", "kb-muted", formatSize(file.size)), remove);
        return row;
      }));
      submit.disabled = uploading || files.size === 0;
    }

    function addFiles(selection) {
      if (uploading) return;
      receipts.replaceChildren();
      for (const file of selection) {
        if (!FILE_TYPES.split(",").some((extension) => file.name.toLowerCase().endsWith(extension))) {
          receipt(file.name, "不支持的文件类型");
        } else if (file.size > MAX_FILE_SIZE) receipt(file.name, "文件超过 50 MiB");
        else if (files.size >= MAX_FILES && !files.has(file.name)) receipt(file.name, "一次最多上传 20 个文件");
        else if (/[<>:"/\\|?*\x00-\x1F]/.test(file.name) ||
          /^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])\./i.test(file.name)) receipt(file.name, "文件名包含非法字符");
        else files.set(file.name, file);
      }
      renderPending();
    }

    selector.addEventListener("change", () => {
      addFiles(selector.files);
      selector.value = "";
    });
    picker.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (!uploading) picker.classList.add("is-dragover");
    });
    picker.addEventListener("dragleave", () => picker.classList.remove("is-dragover"));
    picker.addEventListener("drop", (event) => {
      event.preventDefault();
      picker.classList.remove("is-dragover");
      if (event.dataTransfer) addFiles(event.dataTransfer.files);
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (uploading || !files.size || !valid()) return;
      const data = new FormData();
      data.set("kb_name", context.name);
      data.set("chunk_size", size.value);
      data.set("overlap", overlap.value);
      for (const file of files.values()) data.append("files", file);
      uploading = true;
      presets.disabled = true;
      picker.disabled = true;
      size.disabled = true;
      overlap.disabled = true;
      submit.textContent = "正在上传并建立索引…";
      receipts.replaceChildren(status("正在处理文件…"));
      renderPending();
      try {
        const result = await api("/knowledgebase/upload_docs", { method: "POST", body: data });
        receipts.replaceChildren();
        for (const filename of result.success_files) {
          files.delete(filename);
          receipt(filename);
        }
        for (const failure of result.failed_files) receipt(failure.name, failure.error);
        if (result.success) await updateLibrary(context);
      } catch (error) {
        receipts.replaceChildren();
        for (const file of files.values()) receipt(file.name, error.message);
      } finally {
        uploading = false;
        presets.disabled = false;
        picker.disabled = false;
        size.disabled = false;
        overlap.disabled = false;
        submit.replaceChildren(icon("upload"), document.createTextNode("上传并建立索引"));
        renderPending();
        if (selected === context && !view.hidden && document.activeElement === document.body) {
          (files.size ? submit : picker).focus({ preventScroll: true });
        }
      }
    });
    return section;
  }

  function deleteDocument(context, filename, trigger) {
    actionDialog({
      title: "删除文档", trigger,
      submit: button("删除文档", null, "btn btn-danger"),
      content: [el("p", "", `确定删除「${filename}」及其所有切片吗？`)],
      async run() {
        const result = await api("/knowledgebase/delete_docs", jsonBody({
          kb_name: context.name,
          file_names: [filename],
        }));
        if (!result.success.includes(filename)) throw new Error(result.failed_files[filename] ?? "删除失败");
        notify("文档已删除");
        await updateLibrary(context);
      },
    });
  }

  function previewChunks(name, filename, chunkCount, citation = null) {
    const content = el("div", "kb-preview");
    const chunks = el("div", "kb-result-list");
    const pager = el("div", "kb-pager");
    const previous = button("上一页", "chevron-left");
    const next = button("下一页", "chevron-right");
    const page = status();
    pager.append(previous, page, next);
    const notice = status();
    content.append(el("p", "kb-muted", filename), notice, chunks, pager);
    const modal = openDialog({ title: "查看切片", content, className: "kb-chunk-dialog" });
    const path = `${knowledgePath(name)}/docs`;
    const target = Number.isSafeInteger(citation?.chunk_index) && citation.chunk_index >= 0 ? citation.chunk_index : null;
    let current = Math.floor((target ?? 0) / PAGE_SIZE);
    let pageCount = 1;
    let loading = false;

    async function loadPage(index) {
      if (loading) return;
      loading = true;
      previous.disabled = true;
      next.disabled = true;
      chunks.replaceChildren(status("正在读取切片…"));
      try {
        if (chunkCount == null) {
          const { documents } = await api(path);
          if (!modal.dialog.open) return;
          const source = documents.find(item => item.filename === filename);
          if (!source) {
            current = 0;
            pageCount = 1;
            chunks.replaceChildren(status("文件已移除或无权读取，请以原回答的摘要为准。"));
            return;
          }
          chunkCount = source.chunk_count;
        }
        pageCount = Math.max(1, Math.ceil(chunkCount / PAGE_SIZE));
        current = Math.max(0, Math.min(index, pageCount - 1));
        page.textContent = `${current + 1} / ${pageCount}`;
        const offset = current * PAGE_SIZE;
        const result = await api(
          `${path}/${encodeURIComponent(filename)}/chunks?limit=${PAGE_SIZE}&offset=${offset}`,
        );
        if (!modal.dialog.open) return;
        if (!result.chunks.length) {
          chunks.replaceChildren(status("此页暂无切片。"));
          return;
        }
        chunks.replaceChildren(...result.chunks.map((item, position) => {
          const card = el("article", "kb-result");
          const title = el("div", "kb-result-heading");
          const matched = target != null && item.chunk_index === target && pageLabel(item) === pageLabel(citation)
            && item.page_contents.startsWith(citation.snippet ?? "");
          if (matched) card.classList.add("kb-cited-chunk");
          title.append(
            el("h3", "", `切片 ${(item.chunk_index ?? offset + position) + 1}${matched ? " · 引用原文" : ""}`),
            el("span", "kb-muted", [item.section, pageLabel(item)].filter(Boolean).join(" · ")),
          );
          card.append(title, el("p", "kb-content", item.page_contents));
          return card;
        }));
        const cited = chunks.querySelector(".kb-cited-chunk");
        if (cited) cited.scrollIntoView({ block: "start" });
        else if (target != null && index === Math.floor(target / PAGE_SIZE)) {
          notice.textContent = "文档可能已更新，未匹配到原引用。下方显示当前切片。";
        }
      } catch (error) {
        const retry = button("重试");
        retry.addEventListener("click", () => loadPage(index));
        chunks.replaceChildren(status(error.message, "kb-error"), retry);
      } finally {
        loading = false;
        previous.disabled = current <= 0;
        next.disabled = current + 1 >= pageCount;
      }
    }

    previous.addEventListener("click", () => loadPage(current - 1));
    next.addEventListener("click", () => loadPage(current + 1));
    void loadPage(current);
  }

  function retrievalPanel(context) {
    const section = panel("召回调试实验室", "输入测试问题，比较不同检索模式的命中片段。");
    const form = el("form", "kb-retrieval");
    form.id = "kb-retrieval";
    const query = input("text", { required: true, maxLength: 500, placeholder: "例如：年假申请需要提前多久？" });
    const mode = el("select");
    for (const [value, label] of [["hybrid", "Hybrid · 混合"], ["vector", "Vector · 向量"], ["bm25", "BM25 · 词法"]]) {
      mode.add(new Option(label, value));
    }
    const count = input("number", { value: 4, min: 1, max: 100, step: 1, required: true });
    const rerank = input("checkbox", { id: "kb-rerank", defaultChecked: true });
    const rerankField = el("label", "kb-rerank");
    rerankField.append(rerank, document.createTextNode("开启 Rerank 精排"));
    const submit = button("运行检索", "search", "btn btn-primary");
    submit.type = "submit";
    form.append(field("测试问题", query), field("检索模式", mode), field("Top K", count), rerankField, submit);
    const results = el("div", "kb-result-list");
    results.setAttribute("aria-live", "polite");
    section.append(form, results);

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const question = query.value.trim();
      if (!question) {
        results.replaceChildren(status("请输入测试问题。", "kb-error"));
        query.focus();
        return;
      }
      const searchMode = mode.value;
      const rerankEnabled = rerank.checked;
      submit.disabled = true;
      results.replaceChildren(status("正在检索…"));
      try {
        const { results: hits } = await api("/knowledgebase/search_kb", jsonBody({
          kb_name: context.name,
          query: question,
          mode: searchMode,
          top_k: Number(count.value),
          rerank: rerankEnabled,
        }));
        results.replaceChildren(...renderHits(hits, searchMode, rerankEnabled));
      } catch (error) {
        results.replaceChildren(status(error.message, "kb-error"));
      } finally {
        submit.disabled = false;
      }
    });
    return section;
  }

  function renderHits(hits, mode, rerankEnabled) {
    if (!hits.length) return [status("未找到匹配片段。可以尝试调整问题或检索模式。")];
    function readScore(hit, key) {
      const score = hit[key];
      return (key !== "rerank_score" || rerankEnabled) && Number.isFinite(score) ? score : null;
    }
    const peak = scoreMetrics.map(([key]) => Math.max(0, ...hits.map((hit) => readScore(hit, key) ?? 0)));
    const fallback = mode !== "bm25" && hits.every((hit) => hit.vector_score == null);
    const summary = status(`找到 ${hits.length} 条片段。进度条按本次结果中的各项最高正分缩放。${fallback ? "本次未返回向量得分，结果来自 BM25。" : ""}`);
    return [summary, ...hits.map((hit, index) => {
      const card = el("article", "kb-result");
      const heading = el("div", "kb-result-heading");
      heading.append(
        el("h3", "", `${index + 1}. ${hit.sources}`),
        el("span", "kb-muted", [hit.kb_name, hit.section, pageLabel(hit)].filter(Boolean).join(" · ")),
      );
      const scores = el("div", "kb-scores");
      scoreMetrics.forEach(([key, label], metricIndex) => {
        const score = readScore(hit, key);
        const display = score?.toFixed(4) ?? "—";
        const row = el("div", "kb-score");
        row.dataset.score = key;
        const meter = el("progress");
        meter.max = peak[metricIndex] || 1;
        meter.value = Math.max(0, score ?? 0);
        meter.setAttribute("aria-label", `${label} ${score === null ? "无分数" : display}`);
        row.append(el("span", "", label), el("strong", "", display), meter);
        scores.append(row);
      });
      card.append(heading, el("p", "kb-content", hit.page_contents), scores);
      return card;
    })];
  }

  return {
    activate: refreshBooks,
    previewCitation: cite => previewChunks(cite.kb_name, cite.source, null, cite),
  };
}
