const FILE_TYPES = ".pdf,.txt,.md,.csv,.docx,.xlsx,.xls";
const MAX_FILE_SIZE = 50 * 1024 ** 2;
const MAX_FILES = 20;
const PAGE_SIZE = 10;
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

function jsonBody(value) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(value),
  };
}

function knowledgePath(name) {
  return `/knowledgebase/${encodeURIComponent(name)}`;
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
        if (book && !view.hidden) openBook(book);
        onChanged();
      } catch (error) {
        message.textContent = error.message;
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
    heading.append(title, description, metadata);

    const documentPanel = panel("文档", "查看入库记录，也可以逐段核对文档切片。");
    const documents = el("div");
    documentPanel.append(documents);
    const context = { name: book.kb_name, description, metadata, documents, documentRequest: 0 };
    selected = context;
    updateBookHeader(context, book);
    workspace.replaceChildren(back, heading, uploadPanel(context), documentPanel, retrievalPanel(context));
    title.focus({ preventScroll: true });
    void loadDocuments(context);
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
    const headings = ["文件名", "大小", "切片数", "切片 / 重叠", "上传时间", "操作"];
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
      for (const [index, value] of [
        document.filename,
        formatSize(document.file_size),
        String(document.chunk_count ?? 0),
        `${document.chunk_size} / ${document.overlap}`,
        formatDate(document.created_at),
      ].entries()) {
        const cell = row.insertCell();
        cell.setAttribute("role", "cell");
        cell.dataset.label = headings[index];
        if (index === 0) {
          const filename = el("span", "kb-document-name");
          filename.append(icon("file"), el("span", "", value));
          cell.append(filename);
        } else {
          cell.textContent = value;
        }
      }
      const actions = row.insertCell();
      actions.setAttribute("role", "cell");
      actions.className = "kb-row-actions";
      actions.dataset.label = headings[5];
      const preview = button("查看切片", null, "btn kb-small");
      preview.addEventListener("click", () => previewChunks(context.name, document.filename, document.chunk_count));
      const remove = button("删除", null, "btn kb-small kb-remove");
      remove.addEventListener("click", () => deleteDocument(context, document.filename));
      actions.append(preview, remove);
    }
    return table;
  }

  async function updateLibrary(context) {
    await Promise.all([refreshBooks(), loadDocuments(context)]);
    onChanged();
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
    const message = status("", "kb-error");
    const settings = el("div", "kb-upload-settings");
    const size = input("number", { value: 400, min: 64, max: 1500, step: 1, required: true });
    const overlap = input("number", { value: 60, min: 0, max: 400, step: 1, required: true });
    const submit = button("上传并建立索引", "upload", "btn btn-primary");
    submit.type = "submit";
    submit.disabled = true;
    settings.append(field("切片长度", size), field("重叠长度", overlap), submit);
    form.append(selector, picker, pending, settings, message, receipts);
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
      if (uploading || !files.size) return;
      message.textContent = "";
      if (Number(overlap.value) >= Number(size.value)) {
        message.textContent = "重叠长度必须小于切片长度。";
        overlap.focus();
        return;
      }
      const data = new FormData();
      data.set("kb_name", context.name);
      data.set("chunk_size", size.value);
      data.set("overlap", overlap.value);
      for (const file of files.values()) data.append("files", file);
      uploading = true;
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

  function deleteDocument(context, filename) {
    const form = el("form", "kb-dialog-form");
    const message = status("", "kb-error");
    const actions = el("div", "kb-dialog-actions");
    const cancel = button("取消");
    const submit = button("删除文档", "trash", "btn btn-danger");
    submit.type = "submit";
    actions.append(cancel, submit);
    form.append(el("p", "", `确定删除「${filename}」及其所有切片吗？`), message, actions);
    const modal = openDialog({ title: "删除文档", content: form });
    cancel.addEventListener("click", modal.close);
    cancel.focus();
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      submit.disabled = true;
      message.textContent = "";
      try {
        const result = await api("/knowledgebase/delete_docs", jsonBody({
          kb_name: context.name,
          file_names: [filename],
        }));
        if (!result.success.includes(filename)) throw new Error(result.failed_files[filename] ?? "删除失败");
        modal.close();
        notify("文档已删除");
        await updateLibrary(context);
        if (selected === context && !view.hidden && document.activeElement === document.body) {
          workspace.querySelector(".kb-back").focus();
        }
      } catch (error) {
        message.textContent = error.message;
      } finally {
        submit.disabled = false;
      }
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
    const target = Number.isSafeInteger(citation?.chunk_index) ? citation.chunk_index : null;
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
            chunks.replaceChildren(status("文件已移除或无权读取，请以原回答的摘要为准。"));
            return;
          }
          chunkCount = source.chunk_count;
        }
        pageCount = Math.max(1, Math.ceil(chunkCount / PAGE_SIZE));
        current = Math.min(index, pageCount - 1);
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
            el("span", "kb-muted", pageLabel(item)),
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
        previous.disabled = current === 0;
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
    const count = input("number", { value: 3, min: 1, max: 100, step: 1, required: true });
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
        el("span", "kb-muted", [hit.kb_name, pageLabel(hit)].filter(Boolean).join(" · ")),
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
