/* Keep the credential in this page's memory, including during streamed responses. */
let accessToken;

function resetSession() {
  accessToken = undefined;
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

export function initAccount({api, el, openDialog, notify}) {
  const dialog = byId("auth-dialog");
  const error = byId("auth-error");
  const submit = byId("auth-submit");
  const switchMode = byId("auth-switch");
  let status, register, user;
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
    async function refresh() {
      const {api_keys} = await api("/api/auth/api_keys");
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
      create.disabled = true;
      try {
        const result = await api("/api/auth/api_keys", post({name: name.value.trim()}));
        output.textContent = `请立即复制保存，仅显示一次。 ${result.key}`;
        name.value = "";
        await refresh();
      } catch (e) { notify(e.message, "error"); }
      finally { create.disabled = false; }
    });
    void refresh().catch(e => notify(e.message, "error"));
  });

  byId("account-audit").addEventListener("click", async () => {
    const content = el("div", "account-stack");
    content.textContent = "正在读取…";
    openDialog({title: "最近审计日志", content});
    try {
      const {logs} = await api("/api/audit/logs");
      content.replaceChildren();
      for (const item of logs) {
        const row = el("div", "account-log");
        row.append(el("strong", "", item.action),
          el("span", "badge", item.status),
          el("small", "", [item.created_at, item.user_id, item.resource_id].filter(Boolean).join(" · ")));
        content.append(row);
      }
      if (!logs.length) content.textContent = "暂无审计记录。";
    } catch (e) { content.textContent = e.message; }
  });

  return async function start() {
    status = await api("/api/status");
    if (!status.auth_required) return;
    register = !status.has_users;
    renderForm();
    dialog.showModal();
    await new Promise(resolve => { ready = resolve; });
  };
}
