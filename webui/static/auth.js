/* Keep the credential in this page's memory, including during streamed responses. */
let accessToken, user;

export function currentUserId() {
  return user?.user_id;
}

function resetSession() {
  accessToken = user = undefined;
  byId("account-members").hidden = true;
  byId("account-panel").hidden = true;
  document.getElementById("workspace").hidden = true;
  location.reload();
}

export async function accountFetch(path, options = {}) {
  const url = new URL(path, location.origin);
  if (url.origin !== location.origin) throw new Error("只能访问同源服务");
  const headers = new Headers(options.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(url, {...options, headers, mode: "same-origin", redirect: "error"});
  if (response.status === 401 && accessToken) resetSession();
  return response;
}

const byId = id => document.getElementById(id);
const post = data => ({
  method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
});

const dateTime = new Intl.DateTimeFormat("zh-CN", {dateStyle: "medium", timeStyle: "medium"});
function localTime(value) {
  const date = new Date(value);
  return value && !Number.isNaN(date.valueOf()) ? dateTime.format(date) : "—";
}

function showMembers({api, openDialog, copyText}) {
  const content = byId("members-template").content.firstElementChild.cloneNode(true);
  const generate = content.querySelector(".invite-create");
  const result = content.querySelector(".invite-result");
  const code = result.querySelector(".invite-code");
  const feedback = content.querySelector(".invite-feedback");
  function inviteFeedback(message, type) {
    feedback.textContent = message;
    feedback.classList.toggle("account-error", type === "error");
  }
  generate.addEventListener("click", async () => {
    generate.disabled = true;
    result.hidden = true;
    inviteFeedback("正在生成…");
    try {
      const invite = await api("/api/auth/invites", {method: "POST"});
      code.textContent = invite.code;
      result.querySelector(".invite-expiry").textContent = `有效期至 ${localTime(invite.expires_at)}`;
      result.hidden = false;
      inviteFeedback("");
    } catch (e) { inviteFeedback(e.message, "error"); }
    finally { generate.disabled = false; }
  });
  result.querySelector(".invite-copy").addEventListener("click", () =>
    copyText(code.textContent, "已复制邀请码", inviteFeedback));

  const form = content.querySelector("form");
  const username = form.querySelector("#member-username");
  const password = form.querySelector("#member-password");
  const create = form.querySelector("button");
  const output = form.querySelector(".member-result");
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (create.disabled) return;
    create.disabled = true;
    output.classList.remove("account-error");
    output.textContent = "正在创建…";
    try {
      const account = await api("/api/auth/users", post({username: username.value.trim(), password: password.value}));
      form.reset();
      output.textContent = `已创建成员 ${account.username}（${account.role}）\n用户 ID · ${account.user_id}`;
    } catch (e) {
      output.classList.add("account-error");
      output.textContent = e.status === 422 ? "用户名不能包含空格或控制字符，密码至少需要 8 个字符。" : e.message;
    } finally { create.disabled = false; }
  });
  openDialog({title: "成员与邀请", content});
}

const auditActions = {
  login: "登录", logout: "退出", register: "创建账号", invite_create: "生成邀请码",
  api_key_create: "创建 API Key", api_key_revoke: "吊销 API Key",
  create_kb: "创建知识库", upload_docs: "上传文档", delete_docs: "删除文档", delete_kb: "删除知识库",
  rebuild_kb: "重建索引", acl_update: "更新文档权限", search_kb: "检索知识库", connector_sync: "目录同步",
  chat_turn: "对话", chat_approve: "工具审批", session_delete: "删除会话",
  memory_delete: "删除记忆", mcp_delete: "删除 MCP 服务",
};

function showAudit({api, el, openDialog}) {
  const content = byId("audit-template").content.firstElementChild.cloneNode(true);
  const action = content.querySelector("#audit-action");
  const refresh = content.querySelector(".audit-refresh");
  const list = content.querySelector(".audit-list");
  const prev = content.querySelector(".audit-prev");
  const next = content.querySelector(".audit-next");
  const page = content.querySelector('[role="status"]');
  const limit = 20;
  let offset = 0;
  for (const [value, label] of Object.entries(auditActions)) {
    action.add(new Option(`${label} · ${value}`, value));
  }

  function logRow(item) {
    const row = el("div", "account-log");
    const tone = item.status === "success" ? "success" : item.status === "failure" ? "danger" : "warning";
    const resource = [item.resource_type, item.resource_id].filter(Boolean).join("/");
    row.append(el("span", "badge audit-action", item.action),
      el("span", `badge badge-${tone}`, item.status),
      el("time", "", localTime(item.created_at)),
      el("small", "", `资源 · ${resource || "—"}`),
      el("small", "", `用户 ID · ${item.user_id || "匿名"}`));
    return row;
  }

  async function load(start) {
    const params = new URLSearchParams({limit, offset: start});
    if (action.value) params.set("action", action.value);
    action.disabled = refresh.disabled = prev.disabled = next.disabled = true;
    page.textContent = "正在读取…";
    list.setAttribute("aria-busy", "true");
    try {
      const {logs} = await api(`/api/audit/logs?${params}`);
      // There is no total count. Keep a full last page visible if the next page is empty.
      if (start > offset && !logs.length) {
        page.textContent = `第 ${offset / limit + 1} 页 · 已到末尾`;
        return;
      }
      offset = start;
      list.replaceChildren(...logs.map(logRow));
      if (!logs.length) list.textContent = offset ? "已到末尾，请返回上一页。" : "暂无审计记录。";
      page.textContent = `第 ${offset / limit + 1} 页 · ${logs.length} 条`;
      next.disabled = logs.length < limit;
    } catch (e) {
      list.replaceChildren(el("p", "account-error", e.message));
      page.textContent = "读取失败";
    } finally {
      list.removeAttribute("aria-busy");
      list.scrollTop = 0;
      action.disabled = refresh.disabled = false;
      prev.disabled = offset === 0;
    }
  }
  action.addEventListener("change", () => load(0));
  refresh.addEventListener("click", () => load(offset));
  prev.addEventListener("click", () => load(offset - limit));
  next.addEventListener("click", () => load(offset + limit));
  openDialog({title: "最近审计日志", content, className: "audit-dialog"});
  void load(0);
}

export function initAccount(shared) {
  const {api, el, openDialog, notify} = shared;
  const dialog = byId("auth-dialog");
  const error = byId("auth-error");
  const submit = byId("auth-submit");
  const switchMode = byId("auth-switch");
  let status, register;
  let ready;

  function renderForm() {
    const bootstrap = !status.has_users;
    byId("auth-title").textContent = bootstrap ? "创建管理员账号" : register ? "注册账号" : "登录 Sterlet";
    byId("auth-hint").textContent = bootstrap ? "用第一个账号管理这个工作区。" :
      register && !status.allow_registration ? "请向管理员索取一次性邀请码。" : "";
    byId("auth-password").autocomplete = register ? "new-password" : "current-password";
    byId("auth-password").minLength = register ? 8 : 1;
    const needsInvite = register && !bootstrap && !status.allow_registration;
    byId("auth-invite-field").hidden = !needsInvite;
    byId("auth-invite").required = needsInvite;
    submit.textContent = register ? "创建账号" : "登录";
    switchMode.hidden = bootstrap;
    switchMode.textContent = register ? "已有账号，去登录" : "注册账号";
    error.textContent = "";
  }
  switchMode.addEventListener("click", () => {
    register = !register;
    byId("auth-password").value = "";
    renderForm();
  });
  dialog.addEventListener("cancel", event => event.preventDefault());
  byId("auth-form").addEventListener("submit", async event => {
    event.preventDefault();
    submit.disabled = switchMode.disabled = true;
    error.textContent = "";
    try {
      const data = {username: byId("auth-username").value.trim(), password: byId("auth-password").value};
      if (byId("auth-invite").required) data.invite_code = byId("auth-invite").value.trim();
      const session = await api(register ? "/api/auth/register" : "/api/auth/login", post(data));
      accessToken = session.access_token;
      user = session.user;
      byId("auth-form").reset();
      byId("account-name").textContent = user.username;
      byId("account-role").textContent = user.role === "admin" ? "管理员" : "普通用户";
      byId("account-members").hidden = user.role !== "admin";
      byId("account-panel").hidden = false;
      dialog.close();
      ready();
    } catch (e) {
      error.textContent = e.status === 429 ? "尝试次数过多，请稍后重试。" : e.message;
    } finally {
      submit.disabled = switchMode.disabled = false;
    }
  });

  byId("account-logout").addEventListener("click", async () => {
    try {
      await api("/api/auth/logout", {method: "POST"});
      resetSession();
    } catch (e) { notify(e.message, "error"); }
  });

  byId("account-keys").addEventListener("click", () => {
    const content = el("div", "account-stack");
    const list = el("div", "account-stack");
    const form = el("form", "account-stack");
    const label = el("label", "field", "新密钥名称");
    const name = el("input");
    name.required = true;
    label.append(name);
    const create = el("button", "btn btn-primary", "创建 API Key");
    const output = el("p", "account-secret");
    output.setAttribute("role", "status");
    form.append(label, create, output);
    content.append(form, list);
    openDialog({title: "API Key 管理", content});
    let refreshSeq = 0;
    async function refresh() {
      const seq = ++refreshSeq;
      const {api_keys} = await api("/api/auth/api_keys");
      if (seq !== refreshSeq) return;
      list.replaceChildren();
      for (const key of api_keys) {
        const row = el("div", "provider-row");
        row.append(el("span", "", `${key.name} · ${key.key_prefix}…`));
        if (key.revoked) row.append(el("span", "badge", "已吊销"));
        else {
          const revoke = el("button", "btn btn-danger", "吊销");
          revoke.addEventListener("click", async () => {
            revoke.disabled = true;
            try {
              await api(`/api/auth/api_keys/${encodeURIComponent(key.id)}`, {method: "DELETE"});
              output.textContent = "";
              await refresh();
            } catch (e) { notify(e.message, "error"); }
            finally { revoke.disabled = false; }
          });
          row.append(revoke);
        }
        list.append(row);
      }
      if (!api_keys.length) list.append(el("p", "dialog-description", "尚未创建 API Key。"));
    }
    form.addEventListener("submit", async event => {
      event.preventDefault();
      const trimmed = name.value.trim();
      if (!trimmed) {
        name.focus();
        return;
      }
      create.disabled = true;
      try {
        const result = await api("/api/auth/api_keys", post({name: trimmed}));
        output.textContent = `请立即复制保存，仅显示一次。 ${result.key}`;
        name.value = "";
        await refresh();
      } catch (e) { notify(e.message, "error"); }
      finally { create.disabled = false; }
    });
    void refresh().catch(e => notify(e.message, "error"));
  });

  byId("account-members").addEventListener("click", () => {
    if (user?.role === "admin") showMembers(shared);
  });
  byId("account-audit").addEventListener("click", () => showAudit(shared));

  return async function start() {
    status = await api("/api/status");
    if (!status.auth_required) {
      user = await api("/api/auth/me");
      return;
    }
    register = !status.has_users;
    renderForm();
    dialog.showModal();
    await new Promise(resolve => { ready = resolve; });
  };
}
