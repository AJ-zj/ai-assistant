const CATEGORIES = new Map([
  ['preference', '偏好'],
  ['project', '项目'],
  ['constraint', '约束'],
  ['fact', '事实'],
  ['episodic', '片段'],
]);
const WORKSPACE_LIMIT = 16000;
const percent = new Intl.NumberFormat('zh-CN', {style: 'percent'});
const number = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2});
const byId = id => document.getElementById(id);

export function memoryCategoryLabel(category) {
  return CATEGORIES.get(category) || '记忆';
}

export function retentionLabel(value) {
  return Number.isFinite(value) ? percent.format(value) : '—';
}

function jsonOptions(method, payload) {
  return {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)};
}

export function initMemory({api, el, openDialog, notify, onChanged}) {
  const list = byId('memory-list');
  const listStatus = byId('memory-list-status');
  const status = byId('memory-status-filter');
  const category = byId('memory-category-filter');
  const search = byId('memory-search');
  const decay = byId('memory-decay');
  const workspaceForm = byId('memory-workspace-form');
  const workspaceInput = byId('memory-workspace-content');
  const workspaceCount = byId('memory-workspace-count');
  const workspaceStatus = byId('memory-workspace-status');
  const workspaceSave = byId('memory-workspace-save');
  const pending = new Set();
  let listRequest;
  let workspaceRequest;
  let searchTimer;
  let workspaceSaved;
  let workspaceSaving = false;

  function button(label, className = 'btn', type = 'button') {
    const node = el('button', className, label);
    node.type = type;
    return node;
  }

  function addCategories(select) {
    for (const [value, label] of CATEGORIES) select.add(new Option(label, value));
  }

  function message(node, value, error = false) {
    node.textContent = value;
    node.classList.toggle('is-error', error);
  }

  function renderStats(stats = {}) {
    byId('memory-active-count').textContent = stats.active_count ?? '—';
    byId('memory-average-retention').textContent = retentionLabel(stats.avg_retention);
    byId('memory-pinned-count').textContent = stats.pinned_count ?? '—';
    byId('memory-archived-count').textContent = stats.archived_count ?? '—';
  }

  function itemPath(row) {
    return `/api/memory/items/${encodeURIComponent(row.id)}`;
  }

  function restoreCardFocus(origin) {
    const source = origin?.closest('.memory-card');
    if (!source || (document.activeElement !== document.body && document.activeElement !== origin)) return;
    const {memoryId} = source.dataset;
    const card = [...list.children].find(node => node.dataset.memoryId === memoryId);
    const replacement = card?.querySelector(`[data-action="${origin.dataset.action}"]`);
    (replacement || status).focus({preventScroll: true});
  }

  async function changeCard(row, card, origin, payload, success) {
    if (pending.has(row.id)) return;
    const restoreFocus = document.activeElement === origin;
    pending.add(row.id);
    for (const control of card.querySelectorAll('button')) control.disabled = true;
    try {
      await api(itemPath(row), jsonOptions('PATCH', payload));
      notify(success, 'success');
      onChanged?.();
      await loadItems();
    } catch (error) {
      notify(error.message, 'error');
    } finally {
      pending.delete(row.id);
      for (const current of list.children) {
        if (current.dataset.memoryId !== row.id) continue;
        for (const control of current.querySelectorAll('button')) control.disabled = false;
      }
      if (restoreFocus) restoreCardFocus(origin);
    }
  }

  function renderCard(row) {
    const card = el('article', 'memory-card');
    card.dataset.memoryId = row.id;
    const tags = el('div', 'memory-tags');
    tags.append(el('span', 'badge memory-category', memoryCategoryLabel(row.category)));
    if (row.pinned) tags.append(el('span', 'badge badge-success', '📌 核心固化'));

    const content = el('p', 'memory-content', row.content);
    const retention = el('div', 'memory-retention');
    const retentionText = retentionLabel(row.retention);
    const retentionLine = el('div', 'memory-retention-label');
    retentionLine.append(el('span', '', '艾宾浩斯留存率'), el('strong', '', retentionText));
    const progress = el('progress', 'memory-progress');
    progress.max = 1;
    progress.value = row.retention ?? 0;
    progress.setAttribute('aria-label', '艾宾浩斯留存率');
    const metrics = el('div', 'memory-metrics');
    metrics.append(
      el('span', 'memory-half-life', `半衰期 ${number.format(row.half_life_days)} 天`),
      el('span', '', `已强化 ${row.recall_count ?? 0} 次`),
    );
    retention.append(retentionLine, progress, metrics);

    const actions = el('div', 'memory-actions memory-card-actions');
    const isArchived = row.status === 'archived';
    const controls = [
      ['reinforce', '⚡ 强化巩固', origin => changeCard(row, card, origin, {action: 'reinforce'}, '记忆已强化')],
      ['pin', row.pinned ? '📌 取消置顶' : '📌 置顶', origin => changeCard(row, card, origin, {pinned: !row.pinned}, row.pinned ? '已取消置顶' : '记忆已置顶')],
      ['edit', '✏️ 编辑', () => openEditor(row)],
      ['archive', isArchived ? '🗄️ 唤醒' : '🗄️ 归档', origin => changeCard(
        row, card, origin, {action: isArchived ? 'restore' : 'archive'}, isArchived ? '记忆已唤醒' : '记忆已归档',
      )],
      ['delete', '🗑️ 删除', () => confirmDelete(row)],
    ];
    for (const [action, label, handler] of controls) {
      const control = button(label, action === 'delete' ? 'btn memory-delete' : 'btn');
      control.dataset.action = action;
      control.disabled = pending.has(row.id);
      control.addEventListener('click', () => void handler(control));
      actions.append(control);
    }
    card.append(tags, content, retention, actions);
    return card;
  }

  async function loadItems() {
    clearTimeout(searchTimer);
    listRequest?.abort();
    const request = new AbortController();
    listRequest = request;
    const params = new URLSearchParams({status: status.value});
    if (category.value) params.set('category', category.value);
    if (search.value.trim()) params.set('q', search.value.trim());
    message(listStatus, '正在读取记忆…');
    list.setAttribute('aria-busy', 'true');
    try {
      const {items, stats} = await api(`/api/memory/items?${params}`, {signal: request.signal});
      if (listRequest !== request) return;
      const focusedAction = list.contains(document.activeElement) ? document.activeElement : null;
      renderStats(stats);
      const cards = document.createDocumentFragment();
      for (const row of items) cards.append(renderCard(row));
      list.replaceChildren(cards);
      restoreCardFocus(focusedAction);
      const filtered = params.has('q') || params.has('category');
      const empty = status.value === 'archived' ? '休眠区暂时没有记忆。' : '暂时没有活跃记忆。';
      message(listStatus, items.length ? '' : (filtered ? '没有符合筛选条件的记忆。' : empty));
    } catch (error) {
      if (listRequest !== request) return;
      list.replaceChildren();
      message(listStatus, `读取记忆失败（${error.message}）`, true);
    } finally {
      if (listRequest === request) {
        listRequest = undefined;
        list.removeAttribute('aria-busy');
      }
    }
  }

  function field(label, control) {
    const node = el('label', 'field');
    node.append(el('span', '', label), control);
    return node;
  }

  function openEditor(row) {
    const form = el('form', 'memory-editor');
    const content = el('textarea');
    Object.assign(content, {
      id: 'memory-item-content', rows: 5, required: true, autofocus: true, value: row?.content ?? '',
    });
    const categoryInput = el('select');
    categoryInput.id = 'memory-item-category';
    addCategories(categoryInput);
    categoryInput.value = row?.category ?? 'fact';
    const importance = el('input');
    Object.assign(importance, {
      id: 'memory-item-importance', type: 'number', min: 0.1, max: 1, step: 'any',
      required: true, value: row?.importance ?? 0.6,
    });
    const halfLife = el('input');
    Object.assign(halfLife, {
      id: 'memory-item-half-life', type: 'number', min: 0, max: 180, step: 'any',
      required: Boolean(row), value: row?.half_life_days ?? '', placeholder: '按类别自动设置',
    });
    const pinned = el('input');
    Object.assign(pinned, {id: 'memory-item-pinned', type: 'checkbox', checked: Boolean(row?.pinned)});
    const pinnedField = el('label', 'memory-checkbox');
    pinnedField.append(pinned, el('span', '', '置顶为核心记忆'));
    const controls = el('div', 'memory-editor-controls');
    controls.append(field('类别', categoryInput), field('重要性（0.1–1）', importance), field('半衰期（天）', halfLife));
    const errorText = el('p', 'memory-message is-error');
    errorText.setAttribute('role', 'alert');
    const actions = el('div', 'dialog-actions');
    const cancel = button('取消');
    const save = button('保存记忆', 'btn btn-primary', 'submit');
    save.id = 'memory-item-save';
    actions.append(cancel, save);
    form.append(field('记忆内容', content), controls, pinnedField, errorText, actions);
    const {close} = openDialog({title: row ? '编辑记忆' : '新增记忆', content: form});
    cancel.addEventListener('click', close);
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const text = content.value.trim();
      if (!text || [...text].length > 4000) {
        errorText.textContent = '请输入 1 至 4,000 字符的记忆。';
        content.focus();
        return;
      }
      if (halfLife.value && halfLife.valueAsNumber <= 0) {
        errorText.textContent = '半衰期必须大于 0 天。';
        halfLife.focus();
        return;
      }
      const payload = {content: text, category: categoryInput.value, importance: importance.valueAsNumber, pinned: pinned.checked};
      if (halfLife.value) payload.half_life_days = halfLife.valueAsNumber;
      if (row) {
        for (const key of Object.keys(payload)) {
          const previous = key === 'pinned' ? Boolean(row[key]) : row[key];
          if (payload[key] === previous) delete payload[key];
        }
        if (!Object.keys(payload).length) {
          close();
          return;
        }
      }
      save.disabled = true;
      errorText.textContent = '';
      try {
        await api(row ? itemPath(row) : '/api/memory/items', jsonOptions(row ? 'PATCH' : 'POST', payload));
        close();
        notify(row ? '记忆已更新' : '记忆已添加', 'success');
        onChanged?.();
        await loadItems();
        if (document.activeElement === document.body) status.focus({preventScroll: true});
      } catch (error) {
        if (errorText.isConnected) errorText.textContent = error.message;
        else notify(error.message, 'error');
      } finally {
        save.disabled = false;
      }
    });
  }

  function confirmDelete(row) {
    const content = el('div');
    const actions = el('div', 'dialog-actions');
    const cancel = button('取消');
    cancel.autofocus = true;
    const remove = button('确认删除', 'btn btn-danger');
    const errorText = el('p', 'memory-message is-error');
    errorText.setAttribute('role', 'alert');
    actions.append(cancel, remove);
    content.append(el('p', 'dialog-description', '永久删除这条记忆？删除后无法恢复。'), errorText, actions);
    const {close} = openDialog({title: '删除记忆', content});
    cancel.addEventListener('click', close);
    remove.addEventListener('click', async () => {
      remove.disabled = true;
      try {
        await api(itemPath(row), {method: 'DELETE'});
        close();
        notify('记忆已删除', 'success');
        onChanged?.();
        await loadItems();
        if (document.activeElement === document.body) status.focus({preventScroll: true});
      } catch (error) {
        if (errorText.isConnected) errorText.textContent = error.message;
        else notify(error.message, 'error');
      } finally {
        remove.disabled = false;
      }
    });
  }

  function updateWorkspaceCount() {
    const length = [...workspaceInput.value].length;
    const valid = length <= WORKSPACE_LIMIT;
    workspaceCount.textContent = `${number.format(length)} / ${number.format(WORKSPACE_LIMIT)} 字符`;
    workspaceCount.classList.toggle('is-error', !valid);
    workspaceInput.setAttribute('aria-invalid', String(!valid));
    workspaceSave.disabled = !valid || workspaceSaving || workspaceSaved === undefined || workspaceInput.value === workspaceSaved;
  }

  async function loadWorkspace() {
    if (workspaceRequest || workspaceSaving || (workspaceSaved !== undefined && workspaceSaved !== workspaceInput.value)) return;
    const previous = workspaceInput.value;
    workspaceRequest = api('/api/memory/workspace');
    try {
      const {content, configured} = await workspaceRequest;
      if (workspaceInput.value !== previous || workspaceSaving) return;
      workspaceInput.value = content;
      workspaceSaved = workspaceInput.value;
      message(workspaceStatus, configured ? '' : '保存后会创建 STERLET.md。');
      workspaceInput.disabled = false;
      updateWorkspaceCount();
    } catch (error) {
      message(workspaceStatus, `读取失败（${error.message}）`, true);
    } finally {
      workspaceRequest = undefined;
    }
  }

  workspaceForm.addEventListener('submit', async event => {
    event.preventDefault();
    if (workspaceSave.disabled) return;
    const content = workspaceInput.value;
    workspaceSaving = true;
    updateWorkspaceCount();
    message(workspaceStatus, '正在保存规则…');
    try {
      await api('/api/memory/workspace', jsonOptions('PUT', {content}));
      workspaceSaved = content;
      const newerDraft = workspaceInput.value !== workspaceSaved;
      message(workspaceStatus, newerDraft ? '上次提交的规则已保存，还有未保存的修改' : '工作区规则已保存');
      onChanged?.();
    } catch (error) {
      message(workspaceStatus, `保存失败（${error.message}）`, true);
    } finally {
      workspaceSaving = false;
      updateWorkspaceCount();
    }
  });

  workspaceInput.addEventListener('input', () => {
    if (!workspaceSaving) message(workspaceStatus, workspaceInput.value === workspaceSaved ? '' : '有未保存的修改');
    updateWorkspaceCount();
  });

  decay.addEventListener('click', async () => {
    decay.disabled = true;
    try {
      const {archived_count: archived} = await api('/api/memory/decay', {method: 'POST'});
      notify(`巡检完成，${archived} 条记忆进入休眠区`, 'success');
      onChanged?.();
      await loadItems();
    } catch (error) {
      notify(error.message, 'error');
    } finally {
      decay.disabled = false;
    }
  });

  addCategories(category);
  byId('memory-add').addEventListener('click', () => openEditor());
  status.addEventListener('change', () => void loadItems());
  category.addEventListener('change', () => void loadItems());
  search.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => void loadItems(), 200);
  });

  return {activate: () => Promise.all([loadItems(), loadWorkspace()])};
}
