# 全仓库深水区安全与工程体检报告

> 审计范围：`knowledgebase_server/`、`db_server/`、`auth/`、`tools/`、`agent/memory_manager.py`、`agent/context_manager.py`、`agent/telemetry.py`、`webui/static/{knowledge,memory,recorder,auth,markdown,chat-export,index.html}`。
> 方式：3 路只读审计 + 实机复现验证 + 最小安全修复与回归单测。

---

## 1. 总体结论

- **未发现**：SQL 注入、跨租户 `owner_id` 越权读取、路径穿越、`web_fetch`/`mcp_manager` SSRF/DNS Rebinding/重定向绕过、`_code_worker.py` 命令注入、`innerHTML`/XSS/CSP 违规、或密钥直接泄漏。
- **已修复的真实缺陷**：涵盖 **1 项 High（跨租户全局写锁阻塞）+ 7 项 Medium + 14 项 Low/Frontend 竞态与边界漏洞**。

---

## 2. 已修复的关键问题清单

### 后端、鉴权与知识库（`knowledgebase_server/` · `auth/`）
| 级别 | 位置 | 真实问题 | 修复方式 |
| :---: | :--- | :--- | :--- |
| High | `knowledgebase_server/knowledge_route.py` `rebuild_kb` | `BEGIN IMMEDIATE` 全局写锁内读大文件、跑 MinerU/OCR/Embedding，阻塞全站登录与 API Key 请求 | 锁外快照读取 + 大小上限 + 解析，最后再持短写锁批量入库与记审计 |
| Medium | `auth/routes.py` `register` / `create_user` | 60 万轮 PBKDF2 在全局写锁内执行 | 移至 `BEGIN IMMEDIATE` 之外预先计算哈希 |
| Medium | `auth/routes.py` `login` | 加锁后未重查 `users` 行（并发改密/禁用/降权时旧快照仍签发 JWT） | 锁内复核 `disabled`、`password_hash`、`role` |
| Medium | `auth/security.py` `authenticate` | 每次有效 API Key 读请求都写 `last_used_at` 争抢写锁 | 节流为每 60 秒最多更新一次 |
| Medium | `knowledgebase_server/loader/mineru.py` | 跨盘 `TemporaryDirectory.replace(cache)` 抛 `OSError` 未回退 PyMuPDF；整读 PDF 算 SHA-256；死变量 `output = cache` | 同盘创建临时目录、捕获 `OSError` 回退、改用 `hashlib.file_digest`、删死代码 |
| Medium | `knowledgebase_server/knowledge_route.py` `upload_docs` | 深层嵌套 `allowed_users_json` 抛未捕获 `RecursionError` (500) | 捕获 `(ValueError, RecursionError)` 返回 `422` |
| Low | `knowledgebase_server/loader/load.py` | Windows 保留名 `CON .txt` / `CONIN$` / `CONOUT$` 绕过 | `rstrip(" ")` 并补齐 `CONIN$`/`CONOUT$` |
| Low | `auth/routes.py` / `knowledge_route.py` | `offset=2**63` 触发 SQLite `OverflowError` (500) | 增加 `le=2**63 - 1` |
| Low | `auth/security.py` `issue_token` | `JWT_EXPIRE_MINUTES=""` 抛 `ValueError` (500) | 空串或非法值安全回退默认 `120` |
| Low | `knowledgebase_server/storage_migration.py` | `desktop.ini`/`Thumbs.db`/点文件误触发启动迁移冲突 | 忽略点文件及常见 OS 元数据文件 |

### 工具、记忆、压缩与检索（`tools/` · `agent/` · `reranker.py`）
| 位置 | 真实问题 | 修复方式 |
| :--- | :--- | :--- |
| `agent/telemetry.py` | `TurnTrace.finish` 漏统计 `sterlet.deep.synthesizer` Token；`set_attribute` 在 `try/finally` 外可能漏 `end()` | 纳入 `sterlet.deep.synthesizer` 并将属性设置移入 `try:` |
| `tools/mcp_manager.py` | 双栈主机只试 `addresses[0]`（注：`actor is None` 为离线评测/CLI 既有契约，保留不拦截） | 循环尝试全部已验公网 IP |
| `agent/context_manager.py` | 缺 `call["id"]` 抛 `KeyError`；插话打断后留孤儿 `ToolMessage`；先用 `before` 误删历史；极小预算产出空 `HumanMessage("")` / 仅标题摘要；漏计 `anchor_replaced` | 安全 `call.get("id")`、清理孤儿 `ToolMessage`、截断后重算 `after_clip`、空摘要/空 anchor 直接剔除并计入 `dropped` |
| `agent/memory_manager.py` | 向量临时失败且大小写变化会清空旧 `embedding_blob`；`_NEGATION` 漏 `别/勿/avoid/disable` | 按 `_normalized` 匹配保留旧向量，补齐否定词 |
| `knowledgebase_server/reranker.py` | 离线精排未做英文单复数词干归一（`snapshots`/`snapshot` 得 0 分） | 增加 `_offline_stem` 轻量词干归一 |
| `tools/knowledge_search.py` | 多子查询扁平合并导致高频子查询挤掉其他实体结果 | 合并前按子查询 round-robin 交替采样 |

### 前端（`webui/static/`）
- **`chat-export.js`**：反引号围栏 `codeSpan` 防止 `task_id` 逃逸；`Object.hasOwn(VERIFY_ISSUE_LABELS, code)` 防止原型键泄露；`plain()` 与 `steps` 容错非字符串/空值。
- **`recorder.js`**：`finally` 保留 `Boolean(fallbackUrl)` 禁用保护且 0 字节不建备份 URL；`refreshRecordings` 加请求序号防旧结果覆盖与 `pagehide` 回收 URL；`fallbackClearTimer` 防定时器竞态；监听音轨 `ended`；`onversionchange` 关库并重置 promise；`activate()` 切离视图后不后台开麦；`createdAt` 防 `Invalid Date`；区分 `QuotaExceededError` 并重置 `storageFailure`。
- **`knowledge.js`**：修复 `previewChunks` 负 `chunk_index` 发出 `offset=-10` 与 `!source` 残留页码；关窗失败改为 toast 提示。
- **`auth.js`**：`showAudit` 失败不破坏 `offset`；`account-keys` 加 `refreshSeq` 与空白名称拦截。
- **`memory.js`**：弹窗关闭后请求失败改用 toast 提示并兜底恢复焦点。
- **`markdown.js`**：修复 `fencePattern` 误把行首 ```` ```foo``` ```` 吞成未闭合代码块。

---

## 3. 第二轮清零项（已修复并补齐回归测试）

| 位置 | 真实问题 | 修复方式 |
| :--- | :--- | :--- |
| `knowledgebase_server/vector_store.py` | `index.sqlite` 未开 WAL；中英混合查询中文词项稀释英文 `coverage` | 写连接初始化 `busy_timeout=15000` + `journal_mode=WAL`；双语混合查询对 ASCII 关键词（≥3 字符）独立算 `coverage` 取较大值 |
| `utils/upload_validation.py` | `_valid_office` 仅信 ZIP 头部 `file_size`，防不住伪造头部的压缩炸弹 | 流式分块统计实际解压字节总量（上限 `4 * MAX_FILE_BYTES`） |
| `knowledgebase_server/loader/load.py` | `_hard_split` 按 BPE token 硬切可能破坏中文/Emoji 多字节 UTF-8（产生 `\ufffd`） | 基于 `decode_tokens_bytes` 对齐完整 UTF-8 字符边界 |
| `agent/context_manager.py` | 多模态列表型 `content` 被序列化截断成损坏 JSON 字符串 | 新增 `_clip_content` 按块保留并仅裁剪文本块（超预算时将图片替换为占位文本） |
| `tools/web_fetch.py` | 4 个挂起的慢 DNS 解析可耗尽全局池并拖垮非管理员 MCP | 扩池至 `8`，增加单主机并发上限（2）与全局上限（6）快失败保护（含提交异常释放计数） |

## 4. 仍保留的后续演进与未验证项

- `agent/memory_manager.py` `_extract` 对无显式“记住”意图的 `constraint` 策略收紧（需先与既有记忆产品口径对齐，以免影响已确认的自动记忆体验）。
- **未验证项**：`recorder.js` 的物理麦克风拔出、另存为取消和多标签页 IndexedDB 升级未在真机硬件手动复测；`.github/workflows/ci.yml` 已推送到 GitHub 远端，CI 运行结果以 GitHub Actions 页面为准。
