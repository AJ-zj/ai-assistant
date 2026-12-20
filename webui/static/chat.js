import {renderMarkdown, safeLink} from './markdown.js';
import {markdownFilename, sessionMarkdown} from './chat-export.js';
import {memoryCategoryLabel, retentionLabel} from './memory.js';
import {pageLabel} from './knowledge.js';

const ALL_SCOPE = ['all'];
const GENERAL_SCOPE = '__none__';
const ATTACHMENT_PATTERN = /\.(pdf|txt|md|csv|docx|xlsx|xls|png|jpe?g|webp)$/iu;
const IMAGE_EXTENSIONS = {'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp'};
const MAX_FILE_BYTES = 50 * 1024 * 1024;
const MAX_FILES = 20;
const TOOL_ICONS = {
  knowledge_search: 'books', web_search: 'globe', web_fetch: 'globe', code_interpreter: 'code',
  get_time: 'clock',
};

function sizeLabel(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function rasterizeChart(svgBlob) {
  const url = URL.createObjectURL(svgBlob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const canvas = document.createElement('canvas');
    const scale = Math.min(1, 4096 / Math.max(1, image.naturalWidth, image.naturalHeight));
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve, reject) =>
      canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('图表转换失败')), 'image/png'));
  } finally {
    URL.revokeObjectURL(url);
  }
}

function scopeLabel(scope = ALL_SCOPE) {
  if (!scope.length || scope.includes('all')) return '全部知识库';
  if (scope.includes(GENERAL_SCOPE)) return '仅通用对话与工具';
  return scope.join('、');
}

function dateLabel(date) {
  if (!date) return '';
  const parsed = new Date(date);
  if (Number.isNaN(parsed.getTime())) return '';
  return new Intl.DateTimeFormat('zh-CN', {month: 'short', day: 'numeric'}).format(parsed);
}

export async function readEvents(response, onEvent) {
  if (!response.body) throw new Error('无法读取回答数据');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  function dispatch(frame) {
    const data = frame.split(/\r?\n/u).filter(line => line.startsWith('data:'))
      .map(line => line.slice(5).replace(/^ /u, '')).join('\n');
    if (data) onEvent(JSON.parse(data));
  }

  try {
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      let boundary = buffer.match(/\r?\n\r?\n/u);
      while (boundary) {
        dispatch(buffer.slice(0, boundary.index));
        buffer = buffer.slice(boundary.index + boundary[0].length);
        boundary = buffer.match(/\r?\n\r?\n/u);
      }
      if (done) break;
    }
    if (buffer.trim()) dispatch(buffer);
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function initChat({api, accountFetch, el, icon, openDialog, notify, copyText, formatTokenUsage, onSessionOpen, onDataChanged, previewCitation}) {
  const byId = id => document.getElementById(id);
  const history = byId('session-list');
  const filter = byId('session-filter');
  const titleButton = byId('chat-title');
  const titleText = byId('chat-title-text');
  const exportButton = byId('chat-export');
  const scopeSelect = byId('kb-scope');
  const approvalMode = byId('approval-mode');
  const agentModeSelect = byId('agent-mode');
  const settingsButton = byId('model-settings');
  const feed = byId('chat-feed');
  const welcome = byId('chat-welcome');
  const messages = byId('chat-messages');
  const composer = byId('composer');
  const input = byId('composer-input');
  const fileInput = byId('composer-files');
  const attachments = byId('composer-attachments');
  const submit = byId('composer-submit');
  const announcer = byId('chat-status');
  const model = {
    temperature: 0.5, max_tokens: 1024, history_len: -1, sys_prompt: '',
    context_budget_tokens: 12000, enable_mcp: true, enable_memory: true,
  };

  let sessions = [];
  let selected = null;
  let scope = ALL_SCOPE;
  let knowledgeBases = [];
  let scopeLoaded = false;
  let examples = [];
  let files = [];
  let clipboardSequence = 0;
  let activeTurn = null;
  let exporting = false;
  // Keep raw Markdown for the displayed messages, including unsaved turns.
  const messageData = new WeakMap();
  let loadingSession = false;
  let sessionRequest = 0;
  let historyRequest = 0;
  const chartUrls = new Map();
  new MutationObserver(() => {
    for (const [card, url] of chartUrls) {
      if (!card.isConnected) {
        URL.revokeObjectURL(url);
        chartUrls.delete(card);
      }
    }
  }).observe(messages, {childList: true, subtree: true});

  function action(label, iconName, handler, className = 'icon-button') {
    const button = el('button', className);
    button.type = 'button';
    button.title = label;
    button.setAttribute('aria-label', label);
    button.append(icon(iconName));
    button.addEventListener('click', handler);
    return button;
  }

  function controlButton(label, className, type = 'button') {
    const button = el('button', className, label);
    button.type = type;
    return button;
  }

  function formRow(label, field, description) {
    const row = el('label', 'chat-field');
    row.append(el('span', 'chat-field-label', label), field);
    if (description) row.append(el('small', 'chat-field-hint', description));
    return row;
  }

  function setStatus(text) {
    if (announcer) announcer.textContent = text;
  }

  function shouldFollow() {
    return feed.scrollHeight - feed.scrollTop - feed.clientHeight < 110;
  }

  function scrollToLatest() {
    feed.scrollTop = feed.scrollHeight;
  }

  function showExamples(items) {
    const content = el('div', 'demo-questions');
    const {close} = openDialog({title: '示例提问', content});
    for (const item of items) {
      const pick = controlButton('', 'prompt-card');
      pick.append(el('strong', '', item.title), el('span', '', item.prompt));
      pick.addEventListener('click', () => {
        close();
        fillPrompt(item.prompt);
      });
      content.append(pick);
    }
  }

  function renderWelcome() {
    const available = knowledgeBases.filter(kb => kb.doc_count && (scope.includes('all') || scope.includes(kb.kb_name)));
    const summary = available.slice(0, 2).map(kb => `${kb.kb_name}（${kb.doc_count} 个文档）`).join('、');
    byId('welcome-scope').textContent = summary
      ? `可检索 ${summary}${available.length > 2 ? `等 ${available.length} 个知识库` : ''}`
      : scope.includes(GENERAL_SCOPE) ? '本次对话不检索私有知识库。' : '连接私有知识与实时工具，从一个问题开始。';
    byId('welcome-count').textContent = knowledgeBases.length
      ? `${knowledgeBases.length} 个知识库 · ${knowledgeBases.reduce((sum, kb) => sum + kb.doc_count, 0)} 个文档`
      : '上传文档，调试召回效果';

    const group = byId('demo-prompts');
    const names = new Set(available.map(kb => kb.kb_name));
    const demoNames = [...new Set(examples.flatMap(item => item.kb_scope))].filter(name => name !== 'all');
    const items = examples.filter(item => (item.kb_scope.includes('all') ? demoNames : item.kb_scope)
      .every(name => names.has(name)));
    group.hidden = !items.length;
    group.replaceChildren();
    if (!items.length) return;
    group.append(el('span', '', '示例提问'));
    // Show one question per scope before filling the remaining slots.
    const first = items.filter((item, i) => items.findIndex(other => other.kb_scope[0] === item.kb_scope[0]) === i);
    for (const item of [...new Set([...first, ...items])].slice(0, 3)) {
      const chip = controlButton(item.title, 'demo-chip');
      chip.dataset.prompt = chip.title = item.prompt;
      group.append(chip);
    }
    if (items.length > 3) {
      const more = controlButton(`全部 ${items.length} 题`, 'demo-more');
      more.addEventListener('click', () => showExamples(items));
      group.append(more);
    }
  }

  function renderScope() {
    const choices = [new Option('全部知识库', 'all')];
    for (const kb of knowledgeBases) {
      if (kb.kb_name !== 'all') choices.push(new Option(kb.kb_name, kb.kb_name));
    }
    choices.push(new Option('仅通用对话与工具', GENERAL_SCOPE));
    if (scopeLoaded) {
      // A deleted scope must not silently broaden retrieval to all remaining KBs.
      const available = new Set(choices.map(option => option.value));
      scope = scope.filter(name => available.has(name));
      if (!scope.length) scope = [GENERAL_SCOPE];
    }
    const listed = scope.length === 1 && choices.some(option => option.value === scope[0]);
    if (!listed) {
      choices.push(new Option(scopeLabel(scope), ':saved'));
    }
    scopeSelect.replaceChildren(...choices);
    scopeSelect.value = listed ? scope[0] : ':saved';
    scopeSelect.title = scopeLabel(scope);
    renderWelcome();
  }

  function renderHeader() {
    titleText.textContent = selected?.title || '新对话';
    titleButton.title = selected?.title || '设置对话标题';
    renderScope();
  }

  function renderSessions() {
    const query = filter.value.trim().toLocaleLowerCase();
    const matching = sessions.filter(session => [session.title, scopeLabel(session.kb_scope)].some(
      text => text?.toLocaleLowerCase().includes(query),
    ));
    const rows = matching.map(session => {
      const isSelected = selected?.session_id === session.session_id;
      const row = el('div', `session-row${isSelected ? ' is-selected' : ''}`);
      const pick = controlButton('', 'session-pick');
      const scopeName = scopeLabel(session.kb_scope);
      const name = el('span', 'session-name', session.title);
      name.title = session.title;
      const meta = el('span', 'session-meta');
      const tag = el('span', 'session-scope', scopeName);
      tag.title = scopeName;
      meta.append(tag, el('span', 'session-date', dateLabel(session.updated_at)));
      pick.append(name, meta);
      if (isSelected) pick.setAttribute('aria-current', 'true');
      pick.addEventListener('click', () => openSession(session.session_id));
      const controls = el('div', 'session-actions');
      controls.append(
        action('重命名对话', 'edit', () => renameSession(session), 'icon-button session-action'),
        action('删除对话', 'trash', () => confirmDelete(session), 'icon-button session-action'),
      );
      row.append(pick, controls);
      return row;
    });
    if (!rows.length) rows.push(el('p', 'session-empty', query ? '没有匹配的对话' : '还没有历史对话'));
    history.replaceChildren(...rows);
  }

  async function loadSessions() {
    const request = ++historyRequest;
    const loaded = new Map();
    try {
      const limit = 200;
      let offset = 0;
      while (true) {
        const result = await api(`/chat/sessions?limit=${limit}&offset=${offset}`);
        if (request !== historyRequest) return;
        for (const item of result.sessions) loaded.set(item.session_id, item);
        if (result.sessions.length < limit) break;
        offset += limit;
      }
      sessions = [...loaded.values()];
      renderSessions();
    } catch (error) {
      if (request === historyRequest) notify(`读取会话失败：${error.message}`, 'error');
    }
  }

  function updateSessionList(session) {
    historyRequest += 1;
    sessions = [session, ...sessions.filter(item => item.session_id !== session.session_id)];
    renderSessions();
  }

  function clearComposer() {
    input.value = '';
    files = [];
    drawComposer(true);
  }

  function showFeed(hasMessages) {
    welcome.hidden = hasMessages;
    messages.hidden = !hasMessages;
    updateExportButton();
  }

  function updateExportButton() {
    exportButton.disabled = exporting || loadingSession || Boolean(activeTurn?.controller) || !messages.childElementCount;
  }

  async function exportSession() {
    if (exportButton.disabled) return;
    exporting = true;
    updateExportButton();
    const navigation = sessionRequest;
    const lastMessage = messages.lastElementChild;
    const id = selected?.session_id;
    try {
      const saved = id ? await api(`/chat/sessions/${encodeURIComponent(id)}`).catch(() => null) : null;
      if (navigation !== sessionRequest || lastMessage !== messages.lastElementChild || activeTurn?.controller) return;
      const persisted = saved?.messages?.filter(message => message.role === 'user' || message.role === 'assistant');
      const complete = persisted?.length >= messages.childElementCount;
      const items = complete ? persisted : Array.from(messages.children, node => messageData.get(node));
      const title = saved?.title || selected?.title || '新对话';
      const blob = new Blob([sessionMarkdown(title, items)], {type: 'text/markdown;charset=utf-8'});
      const link = el('a');
      link.download = markdownFilename(title);
      link.href = URL.createObjectURL(blob);
      try {
        link.click();
      } finally {
        URL.revokeObjectURL(link.href);
      }
      if (id && !complete) notify('已按当前页面显示的内容导出');
    } catch (error) {
      notify(`导出失败：${error.message}`, 'error');
    } finally {
      exporting = false;
      updateExportButton();
    }
  }

  function resetAbandonedStream() {
    if (!activeTurn) return;
    const turn = activeTurn;
    activeTurn = null;
    turn.controller?.abort();
    drawComposer();
  }

  function approvalEvent(detail, id) {
    const event = detail?.approval_required ?? detail;
    if (!event?.interrupt_id || !event.tool) return null;
    return {...event, session_id: event.session_id || id};
  }

  function isApprovalConflict(error) {
    return error.status === 409 && Boolean(error.detail?.approval_required || error.detail?.interrupt_id);
  }

  function createTurn(reply, kbScope) {
    return {reply, kbScope, controller: null, pending: null, started: performance.now()};
  }

  function renderSession(result, preserveDraft, fallbackApproval) {
    resetAbandonedStream();
    selected = result;
    scope = result.kb_scope?.length ? result.kb_scope : ALL_SCOPE;
    if (!preserveDraft) clearComposer();
    messages.replaceChildren();
    for (const message of result.messages) {
      if (message.role === 'user') messages.append(userMessage(message.content, message.attachments || []));
      if (message.role === 'assistant') messages.append(assistantMessage(message).node);
    }
    setStatus('');
    const pending = 'approval_required' in result ? approvalEvent(result, result.session_id) : fallbackApproval;
    if (pending) {
      const previous = result.pending_turn || {};
      if (previous.query) messages.append(userMessage(previous.query, []));
      const reply = assistantMessage(previous);
      const turn = createTurn(reply, scope);
      turn.pending = pending;
      activeTurn = turn;
      messages.append(reply.node);
      showTurnApproval(turn);
    }
    showFeed(Boolean(messages.childElementCount));
    renderHeader();
    renderSessions();
    scrollToLatest();
  }

  async function openSession(id, {force = false, preserveDraft = false, fallbackApproval = null} = {}) {
    onSessionOpen();
    const isCurrent = id === selected?.session_id;
    if (!force && isCurrent && activeTurn?.controller) return false;
    preserveDraft ||= isCurrent;
    const request = ++sessionRequest;
    loadingSession = true;
    drawComposer();
    try {
      const result = await api(`/chat/sessions/${encodeURIComponent(id)}?include_pending=true`);
      if (request !== sessionRequest) return false;
      renderSession(result, preserveDraft, fallbackApproval);
      return true;
    } catch (error) {
      if (request !== sessionRequest) return false;
      const pending = error.status === 409 && (approvalEvent(error.detail, id) || fallbackApproval);
      if (pending) {
        const summary = sessions.find(session => session.session_id === id) || {session_id: id};
        renderSession({...summary, messages: []}, preserveDraft, pending);
        return true;
      }
      const message = isApprovalConflict(error)
        ? '会话正在等待工具审批，请重新打开会话查看'
        : `无法打开对话：${error.message}`;
      notify(message, 'error');
      return false;
    } finally {
      if (request === sessionRequest) {
        loadingSession = false;
        drawComposer();
      }
    }
  }

  function newChat() {
    sessionRequest += 1;
    loadingSession = false;
    resetAbandonedStream();
    selected = null;
    scope = ALL_SCOPE;
    clearComposer();
    messages.replaceChildren();
    showFeed(false);
    setStatus('');
    renderHeader();
    renderSessions();
    onSessionOpen();
    if (!matchMedia('(max-width: 768px)').matches) input.focus();
  }

  function renameSession(session) {
    if (session === null && activeTurn) return;
    const form = el('form', 'dialog-form');
    const field = el('input', 'field');
    field.required = true;
    field.maxLength = 120;
    field.value = session?.title || '';
    field.placeholder = '输入对话标题';
    field.setAttribute('autofocus', '');
    const errorText = el('p', 'chat-form-error');
    errorText.setAttribute('role', 'alert');
    const save = controlButton('保存', 'btn btn-primary', 'submit');
    const footer = el('div', 'dialog-actions');
    const cancel = controlButton('取消', 'btn');
    footer.append(cancel, save);
    form.append(formRow('对话标题', field), errorText, footer);
    const {close} = openDialog({title: '重命名对话', content: form});
    cancel.addEventListener('click', close);
    form.addEventListener('submit', async event => {
      event.preventDefault();
      if (!field.value.trim()) {
        errorText.textContent = '请输入对话标题';
        return;
      }
      save.disabled = true;
      const navigation = sessionRequest;
      const path = session ? `/chat/sessions/${encodeURIComponent(session.session_id)}` : '/chat/sessions';
      const payload = {title: field.value.trim()};
      if (!session) payload.kb_scope = scope;
      try {
        const updated = await api(path, {
          method: session ? 'PATCH' : 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload),
        });
        if (navigation === sessionRequest && (!session || selected?.session_id === session.session_id)) {
          selected = updated;
          renderHeader();
        }
        updateSessionList(updated);
        close();
        notify('对话标题已保存', 'success');
      } catch (error) {
        errorText.textContent = error.message;
      } finally {
        save.disabled = false;
      }
    });
  }

  function confirmDelete(session) {
    const content = el('div', 'dialog-form');
    content.append(el('p', '', `确定删除「${session.title}」？对话记录将永久删除。`));
    const errorText = el('p', 'chat-form-error');
    errorText.setAttribute('role', 'alert');
    const footer = el('div', 'dialog-actions');
    const cancel = controlButton('取消', 'btn');
    const remove = controlButton('删除对话', 'btn btn-danger');
    footer.append(cancel, remove);
    content.append(errorText, footer);
    const {close} = openDialog({title: '删除对话', content});
    cancel.addEventListener('click', close);
    remove.addEventListener('click', async () => {
      remove.disabled = true;
      try {
        await api(`/chat/sessions/${encodeURIComponent(session.session_id)}`, {method: 'DELETE'});
        historyRequest += 1;
        sessions = sessions.filter(item => item.session_id !== session.session_id);
        close();
        if (selected?.session_id === session.session_id) newChat();
        else renderSessions();
        notify('对话已删除', 'success');
      } catch (error) {
        errorText.textContent = error.message;
      } finally {
        remove.disabled = false;
      }
    });
  }

  function showSettings() {
    const form = el('form', 'dialog-form');
    const grid = el('div', 'model-fields');
    const parameters = [
      ['temperature', '随机性', 0, 2, 'any', '值越高，回答越多样'],
      ['max_tokens', '输出上限', 1, 4096, 1, '最多生成的 token 数'],
      ['history_len', '历史轮数', -1, 1000, 1, '−1 表示全部，0 表示关闭'],
      ['context_budget_tokens', '上下文预算', 1000, 128000, 1, '超出预算时自动压缩历史'],
    ];
    const fields = new Map();
    for (const [key, label, min, max, step, description] of parameters) {
      const field = el('input', 'field');
      Object.assign(field, {type: 'number', name: key, min, max, step, value: model[key], required: true});
      grid.append(formRow(label, field, description));
      fields.set(key, field);
    }
    const enableMcp = el('input');
    Object.assign(enableMcp, {type: 'checkbox', name: 'enable_mcp', checked: model.enable_mcp});
    const mcpField = el('label', 'model-checkbox');
    mcpField.append(enableMcp, el('span', '', '启用 MCP 外部工具'));
    const enableMemory = el('input');
    Object.assign(enableMemory, {type: 'checkbox', name: 'enable_memory', checked: model.enable_memory});
    const memoryField = el('label', 'model-checkbox');
    memoryField.append(enableMemory, el('span', '', '启用长期记忆'));
    const prompt = el('textarea', 'field');
    Object.assign(prompt, {rows: 4, maxLength: 4000, value: model.sys_prompt, placeholder: '例如：先给结论，再列出证据。'});
    const footer = el('div', 'dialog-actions');
    const cancel = controlButton('取消', 'btn');
    footer.append(cancel, controlButton('应用参数', 'btn btn-primary', 'submit'));
    form.append(grid, mcpField, memoryField, formRow('提示词偏好', prompt), footer);
    const {close} = openDialog({title: '模型参数', content: form});
    cancel.addEventListener('click', close);
    form.addEventListener('submit', event => {
      event.preventDefault();
      for (const [key, field] of fields) model[key] = field.valueAsNumber;
      model.enable_mcp = enableMcp.checked;
      model.enable_memory = enableMemory.checked;
      model.sys_prompt = prompt.value.trim();
      close();
      notify('模型参数已更新', 'success');
    });
  }

  function attachmentChip(file, index) {
    const chip = el('span', 'attachment-chip');
    const name = el('span', 'attachment-name', typeof file === 'string' ? file : file.name);
    name.title = name.textContent;
    chip.append(icon('file'), name);
    if (Number.isFinite(file.size)) chip.append(el('span', 'attachment-size', sizeLabel(file.size)));
    if (index !== undefined) {
      chip.append(action(`移除 ${file.name}`, 'close', () => {
        files.splice(index, 1);
        drawComposer(true);
        const next = attachments.querySelectorAll('.attachment-remove')[Math.min(index, files.length - 1)];
        (next || fileInput).focus();
      }, 'attachment-remove'));
    }
    return chip;
  }

  function userMessage(text, sentFiles) {
    const node = el('article', 'user-message');
    messageData.set(node, {role: 'user', content: text});
    node.setAttribute('aria-label', '你的消息');
    if (sentFiles.length) {
      const row = el('div', 'message-attachments');
      row.append(...sentFiles.map(file => attachmentChip(file)));
      node.append(row);
    }
    node.append(el('p', 'user-bubble', text));
    return node;
  }

  function durationLabel(duration) {
    if (!Number.isFinite(duration)) return '';
    return duration < 1000 ? `${duration} ms` : `${(duration / 1000).toFixed(1)} s`;
  }

  function approvalCard(event, onDecision) {
    const card = el('section', 'approval-card');
    card.setAttribute('aria-label', '等待人工审批');
    card.tabIndex = -1;
    const heading = el('h3', 'approval-heading');
    heading.append(icon('shield'), el('span', '', '等待人工审批'));
    const risk = ['high', 'medium', 'low'].includes(event.risk) ? event.risk : 'unknown';
    const riskNames = {high: '高风险', medium: '中风险', low: '低风险', unknown: '风险未知'};
    const tool = el('div', 'approval-tool');
    tool.append(el('code', '', event.tool), el('span', `approval-risk risk-${risk}`, riskNames[risk]));
    const args = JSON.stringify(event.args ?? {}, null, 2);
    const parameters = el('div', 'approval-parameters');
    parameters.append(el('strong', '', '调用参数'), el('pre', '', args));
    const editor = el('details', 'approval-editor');
    const argsInput = el('textarea', 'field');
    Object.assign(argsInput, {rows: 5, value: args, spellcheck: false});
    const error = el('p', 'chat-form-error');
    error.setAttribute('role', 'alert');
    editor.append(el('summary', '', '修改参数'), formRow('JSON 参数', argsInput));
    const reason = el('input', 'field');
    Object.assign(reason, {type: 'text', maxLength: 4000, placeholder: '可选'});
    const decisions = el('div', 'approval-decisions');
    const actions = [
      ['approve', '批准执行', 'check', 'btn-primary'],
      ['edit', '修改后执行', 'edit', ''],
      ['reject', '拒绝', 'close', 'btn-danger'],
    ];
    const buttons = actions.map(([decision, label, symbol, className]) => {
      const button = controlButton(label, `btn ${className}`.trim());
      button.prepend(icon(symbol));
      button.addEventListener('click', () => choose(decision));
      return button;
    });
    decisions.append(...buttons);
    card.append(heading, tool);
    if (event.reason) card.append(el('p', 'approval-reason', event.reason));
    card.append(parameters, editor, formRow('拒绝原因', reason), error, decisions);

    async function choose(decision) {
      error.textContent = '';
      let editedArgs = null;
      if (decision === 'edit') {
        if (!editor.open) {
          editor.open = true;
          argsInput.focus();
          return;
        }
        try {
          editedArgs = JSON.parse(argsInput.value);
          if (!editedArgs || typeof editedArgs !== 'object' || Array.isArray(editedArgs)) throw new Error();
        } catch {
          argsInput.setAttribute('aria-invalid', 'true');
          argsInput.focus();
          error.textContent = '请输入有效的 JSON 对象，例如 {"key": "value"}。';
          return;
        }
      }
      const controls = [...buttons, argsInput, reason];
      for (const control of controls) control.disabled = true;
      card.setAttribute('aria-busy', 'true');
      try {
        await onDecision({
          session_id: event.session_id, interrupt_id: event.interrupt_id, decision,
          edited_args: editedArgs, reason: decision === 'reject' ? reason.value.trim() : '',
          stream_protocol: 'v2',
        });
      } catch (failure) {
        error.textContent = failure.message;
      } finally {
        for (const control of controls) control.disabled = false;
        card.removeAttribute('aria-busy');
      }
    }

    argsInput.addEventListener('input', () => {
      if (!argsInput.hasAttribute('aria-invalid')) return;
      argsInput.removeAttribute('aria-invalid');
      error.textContent = '';
    });
    return card;
  }

  function assistantMessage(initial = {}) {
    let text = initial.content || '';
    let frame = null;
    let telemetry = {};
    let duration = '';
    let finishedTools = [];
    const sourceCards = new Map();
    const toolRows = new Map();
    const usedTools = new Set();
    const node = el('article', 'assistant-message');
    const references = [];
    messageData.set(node, {
      role: 'assistant', citations: references,
      get content() { return text; },
      get tools_used() { return finishedTools.length ? finishedTools : usedTools; },
      get telemetry() { return telemetry; },
    });
    node.setAttribute('aria-label', 'Sterlet AI 回答');
    const avatar = el('div', 'assistant-avatar');
    avatar.append(icon('logo'));
    const content = el('div', 'assistant-content');
    const heading = el('header', 'assistant-heading');
    heading.append(el('strong', '', 'Sterlet AI'));
    const status = el('span', 'assistant-status');
    status.hidden = true;
    const pulse = el('span', 'assistant-pulse');
    const statusText = el('span');
    status.append(pulse, statusText);
    heading.append(status);

    const compaction = el('p', 'context-compacted');
    compaction.hidden = true;
    const approval = el('div', 'assistant-approval');
    approval.hidden = true;

    const memories = el('details', 'agent-trace recalled-memories');
    memories.hidden = true;
    const memorySummary = el('summary', 'trace-summary');
    const memoryCount = el('span');
    memorySummary.append(memoryCount, icon('chevron-down'));
    const memoryList = el('ul', 'recalled-memory-list');
    memories.append(memorySummary, memoryList);

    const deepPanel = el('details', 'agent-trace deep-research-panel');
    deepPanel.hidden = true;
    const deepSummary = el('summary', 'trace-summary');
    const deepTitle = el('span', '', 'DeepAgent 研究过程');
    const deepBadge = el('span', 'trace-count');
    deepSummary.append(icon('layers'), deepTitle, deepBadge, icon('chevron-down'));
    const deepBody = el('div', 'deep-research-body');
    const deepPlanBox = el('div', 'deep-plan-box');
    deepPlanBox.hidden = true;
    const deepFilesBox = el('div', 'deep-files-box');
    deepFilesBox.hidden = true;
    const deepVerifyBox = el('div', 'deep-verify-box');
    deepVerifyBox.hidden = true;
    deepBody.append(deepPlanBox, deepFilesBox, deepVerifyBox);
    deepPanel.append(deepSummary, deepBody);

    const trace = el('details', 'agent-trace');
    trace.hidden = true;
    const traceSummary = el('summary', 'trace-summary');
    const traceCount = el('span', 'trace-count');
    traceSummary.append(icon('activity'), el('span', '', 'Agent 推理与工具轨迹'), traceCount, icon('chevron-down'));
    const traceList = el('ol', 'trace-list');
    trace.append(traceSummary, traceList);

    const body = el('div', 'markdown-body');
    const media = el('div', 'assistant-media');
    media.hidden = true;
    const sources = el('section', 'citation-section');
    sources.hidden = true;
    const citations = el('div', 'citation-grid');
    const sourcesTitle = el('h3', 'citation-heading');
    sourcesTitle.append(icon('link'), el('span', '', '参考来源'));
    sources.append(sourcesTitle, citations);
    const footer = el('footer', 'assistant-footer');
    footer.hidden = true;
    content.append(heading, compaction, memories, deepPanel, trace, approval, body, media, sources, footer);
    node.append(avatar, content);

    function renderText() {
      frame = null;
      const follow = shouldFollow();
      body.replaceChildren(renderMarkdown(text, {
        onCopy: copyText,
        onCitation(index) {
          const card = sourceCards.get(index);
          if (!card) {
            notify('这条引用暂无可用来源');
            return;
          }
          for (const source of sourceCards.values()) source.classList.toggle('citation-highlight', source === card);
          card.focus({preventScroll: true});
          card.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'nearest'});
        },
      }));
      if (follow) scrollToLatest();
    }

    function updateStatus(value, pending = true) {
      status.hidden = !value;
      statusText.textContent = value;
      pulse.hidden = !pending;
      if (value) setStatus(value);
    }

    function showCompaction({before_tokens: before, after_tokens: after, dropped_messages: dropped}) {
      if (!Number.isFinite(before) || !Number.isFinite(after)) return;
      const merged = Number.isFinite(dropped) ? `（合并 ${dropped} 条历史）` : '';
      compaction.replaceChildren(icon('activity'), el('span', '', `上下文已自动压缩：${before} → ${after} tokens${merged}`));
      compaction.hidden = false;
    }

    function showApproval(card) {
      approval.replaceChildren(...(card ? [card] : []));
      approval.hidden = !card;
      if (card) updateStatus('等待工具审批', false);
    }

    function showMemories(items) {
      memories.hidden = !items.length;
      memoryCount.textContent = `🧠 已唤醒长期记忆 ${items.length} 条`;
      memoryList.replaceChildren(...items.map(item => {
        const row = el('li', 'recalled-memory-item');
        const metadata = el('div', 'recalled-memory-metadata');
        metadata.append(
          el('span', 'badge memory-category', memoryCategoryLabel(item.category)),
          el('span', '', `留存 ${retentionLabel(item.retention)}`),
        );
        row.append(metadata, el('p', '', item.content));
        return row;
      }));
    }

    function toolStart(step, reveal = true) {
      if (toolRows.has(step.call_id)) return;
      usedTools.add(step.tool);
      const row = el('li', 'trace-step');
      const marker = el('span', 'trace-marker');
      marker.append(icon(TOOL_ICONS[step.tool] || 'activity'));
      const stepBody = el('div', 'trace-step-body');
      const header = el('div', 'trace-step-header');
      const timing = el('span', 'trace-timing');
      const state = el('span', 'trace-state is-running', '运行中');
      header.append(el('strong', '', step.tool), timing, state);
      const output = el('details', 'trace-output');
      output.append(el('summary', '', '查看参数和输出'));
      output.append(el('h4', '', '输入参数'), el('pre', '', JSON.stringify(step.input ?? {}, null, 2)));
      const preview = el('pre', '', '等待工具返回…');
      output.append(el('h4', '', '输出预览'), preview);
      stepBody.append(header, output);
      row.append(marker, stepBody);
      toolRows.set(step.call_id, {timing, state, preview});
      traceList.append(row);
      if (reveal && trace.hidden) trace.open = true;
      trace.hidden = false;
      traceCount.textContent = `${toolRows.size} 步`;
      if (reveal) updateStatus(`正在调用 ${step.tool}…`);
    }

    function toolEnd(step) {
      const row = toolRows.get(step.call_id);
      if (!row) return;
      const failed = step.status !== 'ok';
      row.timing.textContent = durationLabel(step.duration_ms);
      row.state.textContent = failed ? '失败' : '成功';
      row.state.className = `trace-state ${failed ? 'is-failed' : 'is-ok'}`;
      row.preview.textContent = step.preview || '工具未返回预览';
    }

    function addCitations(items) {
      for (const cite of items) {
        const index = Number(cite.index);
        if (!Number.isSafeInteger(index) || index < 1 || sourceCards.has(index)) continue;
        const card = el('article', 'citation-card');
        card.tabIndex = -1;
        const top = el('div', 'citation-card-top');
        top.append(el('span', 'citation-index', `[${index}]`));
        const url = !cite.kb_name ? safeLink(cite.source) : null;
        top.append(el('span', 'citation-origin', cite.kb_name || url?.hostname || '联网搜索'));
        const relevance = cite.relevance_score ?? cite.score;
        if (Number.isFinite(relevance)) top.append(el('span', 'citation-score', `相关度 ${relevance.toFixed(2)}`));
        const title = el(url ? 'a' : 'p', 'citation-name', cite.source || '来源');
        if (url) {
          title.href = url.href;
          title.target = '_blank';
          title.rel = 'noopener noreferrer';
        }
        card.append(top, title);
        const location = pageLabel(cite);
        if (location) card.append(el('p', 'citation-page', location));
        if (cite.kb_name && cite.source) {
          const locate = controlButton(Number.isSafeInteger(cite.chunk_index)
            ? `定位切片 ${cite.chunk_index + 1}` : '查看文件切片', 'citation-locate');
          locate.setAttribute('aria-haspopup', 'dialog');
          locate.append(icon('arrow-right'));
          locate.addEventListener('click', () => previewCitation(cite));
          card.append(locate);
        }
        if (cite.snippet) {
          const details = el('details', 'citation-detail');
          details.append(el('summary', '', '展开摘要'), el('p', '', cite.snippet));
          card.append(details);
        }
        sourceCards.set(index, card);
        references.push(cite);
        citations.append(card);
      }
      sources.hidden = sourceCards.size === 0;
    }

    function addMedia(items) {
      for (const item of items) {
        const url = safeLink(item.url);
        if (item.type !== 'image' || !url || url.origin !== location.origin ||
            !/^\/media\/[\w.-]+\.(?:png|jpe?g|svg)$/iu.test(url.pathname) || url.search || url.hash) continue;
        const title = item.caption || '生成的图表';
        const card = el('figure', 'media-card');
        const preview = controlButton('', 'media-preview');
        const image = el('img');
        image.alt = title;
        image.loading = 'lazy';
        preview.disabled = true;
        preview.setAttribute('aria-label', `放大查看 ${title}`);
        preview.append(image);
        preview.addEventListener('click', () => {
          const enlarged = el('img', 'media-enlarged');
          enlarged.src = image.src;
          enlarged.alt = title;
          openDialog({title, content: enlarged, className: 'preview-dialog'});
        });
        const caption = el('figcaption', 'media-caption');
        const download = el('a', 'icon-button');
        download.download = url.pathname.split('/').at(-1);
        download.title = '下载图表';
        download.setAttribute('aria-label', `下载 ${title}`);
        download.append(icon('download'));
        caption.append(el('span', '', title), download);
        card.append(preview, caption);
        media.append(card);
        void (async () => {
          try {
            const response = await accountFetch(url.pathname);
            if (!response.ok) throw new Error();
            let blob = await response.blob();
            if (!['image/png', 'image/jpeg', 'image/svg+xml'].includes(blob.type)) throw new Error();
            if (blob.type === 'image/svg+xml') {
              // A blob: URL can be opened outside the protected media route.
              // Keep SVG scripts inactive even when the downloaded image is opened.
              blob = await rasterizeChart(blob);
              download.download = download.download.replace(/\.svg$/iu, '.png');
            }
            if (!card.isConnected) return;
            const objectUrl = URL.createObjectURL(blob);
            chartUrls.set(card, objectUrl);
            image.src = download.href = objectUrl;
            preview.disabled = false;
          } catch {
            card.replaceChildren(el('figcaption', 'media-caption', '无法读取图表，请检查访问权限。'));
          }
        })();
      }
      media.hidden = !media.childElementCount;
    }

    function renderFooter() {
      const items = [];
      if (duration) items.push(el('span', 'reply-duration', duration));
      const counts = [
        [telemetry.llm_calls, 'LLM', '轮'],
        [telemetry.tool_calls, '工具', '次'],
        [telemetry.approvals_requested > 0 ? telemetry.approvals_requested : null, '审批', '次'],
        [telemetry.plan_tasks > 0 ? telemetry.plan_tasks : null, '子任务', '个'],
        [telemetry.scratchpad_files > 0 ? telemetry.scratchpad_files : null, '草稿', '份'],
      ];
      if (telemetry.mode === 'deep') {
        items.push(el('span', 'reply-telemetry', '深度研究'));
      }
      for (const [count, label, unit] of counts) {
        if (Number.isFinite(count)) items.push(el('span', 'reply-telemetry', `${label} ${count} ${unit}`));
      }
      if (telemetry.verification) {
        const label = telemetry.verification.passed
          ? '核验通过'
          : (telemetry.verification.action === 'sanitized' ? '引用已净化' : '核验复查');
        items.push(el('span', 'reply-telemetry', label));
      }
      const usage = formatTokenUsage(telemetry.usage);
      if (usage) items.push(el('span', 'reply-telemetry reply-usage', usage));
      const saved = telemetry.memory_saved;
      if (Array.isArray(saved) && saved.length) {
        items.push(el('span', 'reply-telemetry reply-memory-saved', `记住/巩固 ${saved.length} 条`));
      }
      for (const tool of finishedTools) {
        const badge = el('span', 'reply-tool');
        badge.append(icon(TOOL_ICONS[tool] || 'activity'), el('span', '', tool));
        items.push(badge);
      }
      if (text) items.push(action('复制全文', 'copy', () => copyText(text), 'icon-button reply-copy'));
      const traceId = telemetry.trace_id;
      if (traceId) {
        const copyTrace = controlButton(`Trace ${traceId.slice(0, 8)}`, 'reply-trace');
        copyTrace.title = `复制 Trace ID：${traceId}`;
        copyTrace.setAttribute('aria-label', copyTrace.title);
        copyTrace.addEventListener('click', () => copyText(traceId, '已复制 Trace ID，可在 Harness 与 MCP 页面对照耗时树'));
        items.push(copyTrace);
      }
      footer.replaceChildren(...items);
      footer.hidden = !items.length;
    }

    const ISSUE_LABELS = {
      invalid_citation_mark: '非法引用标号',
      ungrounded_kb_claim: '未检索妄断',
      entity_substitution: '实体偷换',
      numeric_mismatch: '数值无依据',
    };

    function formatBytes(value) {
      if (!Number.isFinite(value)) return '';
      if (value < 1024) return `${value} B`;
      return `${(value / 1024).toFixed(1)} KB`;
    }

    async function openScratchpadFile(file) {
      const sessionId = selected?.session_id;
      if (!sessionId || !file?.name) {
        notify('当前会话尚未保存，暂时无法预览草稿。', 'error');
        return;
      }
      const loading = el('p', 'scratchpad-loading', `正在读取 ${file.name}…`);
      const dialogBody = el('div', 'scratchpad-dialog-body');
      dialogBody.append(loading);
      openDialog({title: `草稿预览 · ${file.name}`, content: dialogBody, className: 'preview-dialog'});
      try {
        const res = await accountFetch(`/chat/sessions/${encodeURIComponent(sessionId)}/scratchpad/${encodeURIComponent(file.name)}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `读取失败（${res.status}）`);
        const meta = el('p', 'scratchpad-meta', `${data.name} · ${formatBytes(data.bytes)}${data.truncated ? ' · 已截断' : ''}`);
        const pre = el('pre', 'scratchpad-preview', data.content || '（空文件）');
        dialogBody.replaceChildren(meta, pre);
      } catch (error) {
        dialogBody.replaceChildren(el('p', 'chat-form-error', error.message || '无法读取草稿文件'));
      }
    }

    function renderDeepPanel() {
      const plan = telemetry.research_plan;
      const files = Array.isArray(telemetry.scratchpad_list) ? telemetry.scratchpad_list : [];
      const verification = telemetry.verification;
      const hasPlan = Boolean(plan && ((Array.isArray(plan.tasks) && plan.tasks.length) || plan.summary));
      const hasFiles = files.length > 0;
      const hasVerify = Boolean(verification);
      if (!hasPlan && !hasFiles && !hasVerify) {
        deepPanel.hidden = true;
        return;
      }
      deepPanel.hidden = false;
      const taskCount = Array.isArray(plan?.tasks) ? plan.tasks.length : 0;
      const badgeParts = [];
      if (taskCount) badgeParts.push(`${taskCount} 子任务`);
      if (hasFiles) badgeParts.push(`${files.length} 草稿`);
      if (hasVerify) badgeParts.push(verification.passed ? '已通过' : '已复查');
      deepBadge.textContent = badgeParts.join(' · ');

      if (hasPlan) {
        deepPlanBox.hidden = false;
        const heading = el('div', 'deep-section-title', plan.summary || '研究任务拆解');
        const nodes = [heading];
        if (taskCount) {
          const grid = el('div', 'deep-task-grid');
          for (const task of plan.tasks) {
            const card = el('div', 'deep-task-card');
            const top = el('div', 'deep-task-top');
            top.append(el('code', 'deep-task-id', task.task_id || 't'), el('strong', '', task.title || '子任务'));
            const toolLabel = task.tool_hint || 'auto';
            top.append(el('span', 'deep-task-tool', task.kb_name ? `${toolLabel} · ${task.kb_name}` : toolLabel));
            card.append(top, el('p', 'deep-task-query', task.query || ''));
            grid.append(card);
          }
          nodes.push(grid);
        }
        deepPlanBox.replaceChildren(...nodes);
      } else {
        deepPlanBox.hidden = true;
      }

      if (hasFiles) {
        deepFilesBox.hidden = false;
        const row = el('div', 'deep-file-list');
        for (const file of files) {
          const btn = controlButton('', 'deep-file-chip');
          btn.setAttribute('aria-haspopup', 'dialog');
          const label = file.title ? `${file.name}（${file.title}）` : file.name;
          btn.append(icon('file'), el('span', 'deep-file-name', label));
          if (Number.isFinite(file.bytes)) btn.append(el('span', 'deep-file-size', formatBytes(file.bytes)));
          btn.addEventListener('click', () => { void openScratchpadFile(file); });
          row.append(btn);
        }
        deepFilesBox.replaceChildren(el('div', 'deep-section-title', '会话草稿工作区（点击只读预览）'), row);
      } else {
        deepFilesBox.hidden = true;
      }

      if (hasVerify) {
        deepVerifyBox.hidden = false;
        const attempt = Number.isFinite(verification.attempt) ? verification.attempt : 0;
        let label = '核验通过';
        let tone = 'is-ok';
        if (verification.action === 'retry') {
          label = `正在纠偏重试（第 ${attempt} 次）`;
          tone = 'is-warn';
        } else if (verification.action === 'sanitized') {
          label = '引用标号已净化';
          tone = 'is-warn';
        } else if (!verification.passed) {
          label = attempt > 0 ? `纠偏 ${attempt} 次后仍有待核对项` : '核验未通过';
          tone = 'is-fail';
        } else if (attempt > 0) {
          label = `重试纠偏 ${attempt} 次后通过`;
        }
        const statusRow = el('div', 'deep-verify-row');
        statusRow.append(el('span', `deep-verify-badge ${tone}`, label));
        const issues = Array.isArray(verification.issues) ? verification.issues : [];
        if (issues.length) {
          statusRow.append(el('span', 'deep-verify-issues', `问题：${issues.map(code => ISSUE_LABELS[code] || code).join('、')}`));
        }
        deepVerifyBox.replaceChildren(el('div', 'deep-section-title', 'Verifier 独立核验'), statusRow);
      } else {
        deepVerifyBox.hidden = true;
      }
    }

    function setTelemetry(value) {
      if (Array.isArray(value?.memories_recalled) && value.memories_recalled !== telemetry.memories_recalled) {
        showMemories(value.memories_recalled);
      }
      if (value) telemetry = {...telemetry, ...value};
      if (compaction.hidden && telemetry.context_compacted) {
        showCompaction(telemetry.context_compaction || telemetry);
      }
      renderDeepPanel();
      renderFooter();
    }

    function finish(latency, tools, message, metrics) {
      if (frame !== null) {
        cancelAnimationFrame(frame);
        renderText();
      } else if (text && !body.childElementCount) {
        renderText();
      }
      updateStatus(message || '', false);
      trace.open = false;
      for (const row of toolRows.values()) {
        if (row.state.classList.contains('is-running')) {
          row.state.className = 'trace-state is-failed';
          row.state.textContent = '已中断';
          row.preview.textContent = '工具执行已中断';
        }
      }
      duration = durationLabel(latency);
      finishedTools = tools || usedTools;
      setTelemetry(metrics);
    }

    for (const step of initial.steps || []) {
      toolStart(step, false);
      toolEnd(step);
    }
    addCitations(initial.citations || []);
    addMedia(initial.media || []);
    if (initial.role === 'assistant') finish(initial.latency_ms, undefined, undefined, initial.telemetry);
    else if (initial.telemetry) setTelemetry(initial.telemetry);

    return {
      node, updateStatus, toolStart, toolEnd, addCitations, addMedia, finish, showApproval, showCompaction, setTelemetry,
      append(delta) {
        text += delta;
        if (frame === null) frame = requestAnimationFrame(renderText);
      },
      reset() {
        text = '';
        if (frame !== null) cancelAnimationFrame(frame);
        renderText();
      },
    };
  }

  function drawComposer(refreshFiles = false) {
    updateExportButton();
    if (refreshFiles === true) attachments.replaceChildren(...files.map(attachmentChip));
    attachments.hidden = !files.length;
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
    const isRunning = Boolean(activeTurn?.controller);
    const isWaiting = Boolean(activeTurn?.pending);
    submit.disabled = loadingSession || (!isRunning && (isWaiting || (!input.value.trim() && !files.length)));
    submit.classList.toggle('is-running', isRunning);
    submit.title = isRunning ? '停止生成' : isWaiting ? '请先处理待审批工具' : '发送消息';
    submit.setAttribute('aria-label', submit.title);
    if (submit.dataset.mode !== String(isRunning)) {
      submit.dataset.mode = String(isRunning);
      submit.replaceChildren(icon(isRunning ? 'stop' : 'arrow-up'));
    }
  }

  function collectFiles(incoming) {
    const rejected = [];
    for (const file of incoming) {
      if (!ATTACHMENT_PATTERN.test(file.name) || file.size > MAX_FILE_BYTES || files.length >= MAX_FILES) {
        rejected.push(file.name);
      } else if (!files.some(item => item.name === file.name && item.size === file.size && item.lastModified === file.lastModified)) {
        files.push(file);
      }
    }
    if (rejected.length) notify(`无法添加 ${rejected.join('、')}。请选择支持的格式，每次最多 20 个附件，每个最大 50 MiB。`, 'error');
    drawComposer(true);
  }

  function pasteAttachments(event) {
    const data = event.clipboardData;
    if (!data) return;
    const incoming = data.files.length ? [...data.files] : Array.from(data.items, item => item.getAsFile()).filter(Boolean);
    if (!incoming.length) return;
    event.preventDefault();
    const names = new Set([...files, ...incoming].map(file => file.name.toLowerCase()));
    collectFiles(incoming.map(file => {
      const extension = IMAGE_EXTENSIONS[file.type];
      if (!extension || !/^(?:image|blob|unnamed|pasted[- ]?image)?(?:\.\w+)?$/iu.test(file.name.trim())) return file;
      let name;
      do {
        name = `clipboard-${++clipboardSequence}.${extension}`;
      } while (names.has(name));
      return new File([file], name, {type: file.type, lastModified: file.lastModified});
    }));
  }

  async function streamTurn(turn, path, options) {
    const {reply} = turn;
    const restoreApprovalFocus = Boolean(turn.pending && reply.node.contains(document.activeElement));
    const controller = new AbortController();
    turn.controller = controller;
    let terminal = false;
    drawComposer();
    try {
      const response = await accountFetch(path, {...options, signal: controller.signal});
      if (activeTurn !== turn) return;
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        const reason = data.errors?.[0]?.msg || data.detail || data.msg;
        const error = new Error(typeof reason === 'string' ? reason : `请求失败（${response.status}）`);
        error.detail = data.detail;
        error.status = response.status;
        throw error;
      }
      if (turn.pending) {
        turn.pending = null;
        reply.showApproval(null);
      }
      await readEvents(response, event => {
        if (activeTurn !== turn) return;
        const follow = shouldFollow();
        switch (event.type) {
          case 'session':
            selected = {session_id: event.session_id, title: event.title, kb_scope: turn.kbScope, updated_at: new Date().toISOString()};
            renderHeader();
            updateSessionList(selected);
            break;
          case 'status': reply.updateStatus(event.message); break;
          case 'tool_start': reply.toolStart(event); break;
          case 'tool_end': reply.toolEnd(event); break;
          case 'citations': reply.addCitations(event.items); break;
          case 'media': reply.addMedia(event.items); break;
          case 'token': reply.append(event.delta ?? event.answer ?? ''); break;
          case 'token_reset': reply.reset(); reply.updateStatus('正在准备工具调用'); break;
          case 'context_compacted': reply.showCompaction(event); break;
          case 'memories_recalled': reply.setTelemetry({memories_recalled: event.items}); break;
          case 'memory_saved': reply.setTelemetry({memory_saved: event.items}); break;
          case 'research_plan':
            reply.setTelemetry({
              mode: 'deep',
              plan_tasks: Array.isArray(event.tasks) ? event.tasks.length : 0,
              research_plan: {needs_research: event.needs_research, summary: event.summary, tasks: event.tasks || []},
            });
            if (event.needs_research && event.summary) reply.updateStatus(event.summary);
            break;
          case 'scratchpad_updated':
            reply.setTelemetry({
              scratchpad_files: Array.isArray(event.files) ? event.files.length : 0,
              scratchpad_list: Array.isArray(event.files) ? event.files : [],
            });
            break;
          case 'verification':
            reply.setTelemetry({verification: event});
            break;
          case 'telemetry': reply.setTelemetry(event.telemetry || event); break;
          case 'approval_required':
            turn.pending = approvalEvent(event, selected?.session_id);
            break;
          case 'done':
            terminal = true;
            reply.finish(event.latency_ms, event.tools_used, undefined, event.telemetry);
            setStatus('回答已生成');
            break;
          case 'error':
            terminal = true;
            reply.finish(Math.round(performance.now() - turn.started), undefined, event.message || '生成失败');
            break;
        }
        if (follow) scrollToLatest();
      });
      if (activeTurn !== turn) return;
      if (turn.pending) showTurnApproval(turn, restoreApprovalFocus);
      else if (!terminal) throw new Error('回答连接已中断，请重新打开会话查看进度');
    } finally {
      turn.controller = null;
      if (activeTurn === turn) drawComposer();
    }
  }

  function showTurnApproval(turn, focus = false) {
    const follow = shouldFollow();
    const card = approvalCard(turn.pending, payload => resumeApproval(turn, payload));
    turn.reply.showApproval(card);
    if (follow) scrollToLatest();
    if (focus) card.focus({preventScroll: true});
  }

  function completeRequest(turn) {
    if (activeTurn !== turn) return;
    if (!turn.pending) activeTurn = null;
    drawComposer();
    void loadSessions();
    onDataChanged?.();
  }

  function showStreamError(turn, error) {
    const message = error.name === 'AbortError' ? '已停止生成' : error.message;
    turn.reply.finish(Math.round(performance.now() - turn.started), undefined, message);
  }

  async function resumeApproval(turn, payload) {
    if (activeTurn !== turn || turn.controller) return;
    try {
      await streamTurn(turn, '/chat/approve', {
        method: 'POST', headers: {Accept: 'text/event-stream', 'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
    } catch (error) {
      if (activeTurn !== turn) return;
      const pending = error.status === 409 ? approvalEvent(error.detail, payload.session_id) : null;
      const outdated = error.status === 409 && [
        '会话当前没有待审批的工具调用', '审批请求已变更，请刷新后重试',
      ].includes(error.detail);
      if (isApprovalConflict(error) || outdated) {
        const reloaded = await openSession(payload.session_id, {force: true, preserveDraft: true, fallbackApproval: pending});
        if (!reloaded) throw new Error('审批状态已变化，请重新打开会话');
        notify('审批状态已变化，已重新加载会话');
      } else if (turn.pending) {
        throw error;
      } else {
        showStreamError(turn, error);
      }
    } finally {
      completeRequest(turn);
    }
  }

  async function sendMessage(event) {
    event.preventDefault();
    if (activeTurn) {
      activeTurn.controller?.abort();
      return;
    }
    const draft = input.value;
    const text = draft.trim() || (files.length ? '请总结附件的主要内容。' : '');
    if (!text || loadingSession) return;

    const queryFiles = [...files];
    const payload = {
      query: text, session_id: selected?.session_id || null, kb_scope: scope, stream_protocol: 'v2',
      approval_mode: approvalMode.value, agent_mode: agentModeSelect?.value || 'fast', ...model,
    };
    const reply = assistantMessage();
    const turn = createTurn(reply, payload.kb_scope);
    const user = userMessage(text, queryFiles);
    activeTurn = turn;
    showFeed(true);
    messages.append(user, reply.node);
    reply.updateStatus('正在处理问题');
    clearComposer();
    scrollToLatest();
    const options = {method: 'POST', headers: {Accept: 'text/event-stream'}};
    if (queryFiles.length) {
      const form = new FormData();
      form.append('request', JSON.stringify(payload));
      for (const file of queryFiles) form.append('files', file);
      options.body = form;
    } else {
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(payload);
    }

    try {
      await streamTurn(turn, '/chat/agent_chat', options);
    } catch (error) {
      if (activeTurn !== turn) return;
      if (isApprovalConflict(error) && payload.session_id) {
        const pending = approvalEvent(error.detail, payload.session_id);
        user.remove();
        reply.node.remove();
        showFeed(Boolean(messages.childElementCount));
        if (!input.value) input.value = draft;
        if (!files.length) files = queryFiles;
        drawComposer(true);
        const reloaded = await openSession(payload.session_id, {force: true, preserveDraft: true, fallbackApproval: pending});
        if (reloaded && activeTurn?.pending) notify('当前会话有待审批的工具，请处理后再发送草稿');
        if (!reloaded) notify('当前会话有待审批的工具，请重新打开会话', 'error');
      } else {
        showStreamError(turn, error);
      }
    } finally {
      completeRequest(turn);
    }
  }

  filter.addEventListener('input', renderSessions);
  byId('new-chat').addEventListener('click', newChat);
  titleButton.addEventListener('click', () => renameSession(selected));
  exportButton.addEventListener('click', exportSession);
  settingsButton.addEventListener('click', showSettings);
  scopeSelect.addEventListener('change', () => {
    if (scopeSelect.value === ':saved') return;
    scope = [scopeSelect.value];
    renderScope();
  });
  input.addEventListener('input', drawComposer);
  input.addEventListener('keydown', event => {
    if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (!activeTurn && !submit.disabled) composer.requestSubmit();
  });
  fileInput.addEventListener('change', () => {
    collectFiles(fileInput.files);
    fileInput.value = '';
  });
  input.addEventListener('paste', pasteAttachments);
  composer.addEventListener('dragover', event => {
    if (!event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    composer.classList.add('is-dragover');
  });
  composer.addEventListener('dragleave', event => {
    if (!composer.contains(event.relatedTarget)) composer.classList.remove('is-dragover');
  });
  composer.addEventListener('drop', event => {
    composer.classList.remove('is-dragover');
    if (!event.dataTransfer?.files.length) return;
    event.preventDefault();
    collectFiles(event.dataTransfer.files);
    input.focus();
  });
  composer.addEventListener('submit', sendMessage);
  function fillPrompt(prompt) {
    input.value = prompt;
    drawComposer();
    input.focus();
  }
  welcome.addEventListener('click', event => {
    const card = event.target.closest('button[data-prompt]');
    if (!card) return;
    if (card.dataset.scope) {
      scope = [card.dataset.scope === 'none' ? GENERAL_SCOPE : 'all'];
      renderScope();
    }
    fillPrompt(card.dataset.prompt);
  });
  renderHeader();
  renderSessions();
  drawComposer();

  return {
    loadSessions, newChat,
    async loadExamples() {
      try {
        examples = await api('/api/demo-prompts');
        renderWelcome();
      } catch {
        examples = [];
      }
    },
    setKnowledgeBases(items) {
      knowledgeBases = items;
      scopeLoaded = true;
      renderScope();
    },
  };
}
