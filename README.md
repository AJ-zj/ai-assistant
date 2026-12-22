# 本地私有知识库 AI 助手

上传文档后，FastAPI 将文档切片写入本地索引。五个内置工具包括 `knowledge_search`（知识库检索）、`web_search`（联网搜索）、`web_fetch`（网页读取）、`get_time`（时间）和 `code_interpreter`（代码解释器）。聊天接口返回回答、引用和工具调用记录，并将会话保存到 SQLite。

## 启动

在项目根目录运行以下命令。本项目按 Python 3.14 环境锁定直接依赖（CI 使用 Python 3.13）。安装后启动 API。

```powershell
python -m pip install -r requirements.txt
python app_server.py
```

打开 [http://127.0.0.1:6605/](http://127.0.0.1:6605/) 即可进入 Sterlet 工作台。页面资源由 FastAPI 提供。`GET /api` 检查服务是否响应，`GET /api/health` 检查数据库、目录、磁盘与向量扩展，`GET /api/status` 查看模型、通道配置、工具参数、知识库和 Harness 状态。

一键容器部署使用 `docker compose up -d --build`，默认监听 8000 端口，见「容器与交付」一节。

如需调用真实对话模型，复制 `.env.example` 为 `.env` 并配置 `SILICONFLOW_API_KEY`。默认模型为 `deepseek-ai/DeepSeek-V3`，可用 `CHAT_MODEL` 和 `SILICONFLOW_BASE_URL` 切换 OpenAI 兼容服务。需要自定义向量模型时，设置 `EMBEDDING_MODEL`。缺少密钥或向量服务不可用时，文档仍可入库并用 BM25 检索。

如果开着本机代理，向量化出现 `SSL: UNEXPECTED_EOF_WHILE_READING` 并回退到 BM25，可在 `.env` 中设置以下直连名单，然后重启服务。已有名单时请追加域名，保留其他需要直连的地址。

```dotenv
NO_PROXY=127.0.0.1,localhost,api.siliconflow.cn
```

服务、示例库导入和在线评测启动时会读取 `NO_PROXY`、`HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 及其小写形式，也支持 `SSL_CERT_FILE` 和 `SSL_CERT_DIR`。进程中已有的设置优先。Compose 透传大写的 `NO_PROXY`、`HTTP_PROXY`、`HTTPS_PROXY`，容器内的 `127.0.0.1` 指容器自身。

联网搜索按博查、SerpAPI、Bing 顺序尝试，前两项可分别配置 `BOCHA_API_KEY` 和 `SERPAPI_API_KEY`。免密钥通道需要访问互联网。

`web_fetch` 可读取指定的公网 HTTP(S) 网页并生成引用。浏览器渲染依赖包含在 `requirements-dev.txt`；安装该清单后，需要渲染 JavaScript 页面时运行 `python -m playwright install chromium` 安装 Chromium。

## 账号与鉴权

默认启用鉴权（`AUTH_REQUIRED=true`）。启动前必须在 `.env` 配置 `JWT_SECRET`，长度至少 32 个字符；缺失或过短会在启动时立即报错并拒绝启动。生成命令：

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

登录成功后签发的 Access Token 使用 HS256，包含 `exp`、`iat`、`jti` 声明；有效期由 `JWT_EXPIRE_MINUTES` 控制，默认 120 分钟且上限为 120 分钟。`POST /api/auth/logout` 会立即吊销当前 `jti`，使该令牌失效。

- **管理员初始化与邀请码注册**：首个注册的账号（Web 工作台弹窗或 `POST /api/auth/register`）自动成为 `admin`，并保留 `default` 租户标识以兼容已有本地数据。首个账号创建后系统默认关闭公开注册（`ALLOW_REGISTRATION=false`）；新增成员需由 `admin` 调用 `POST /api/auth/invites` 生成 24 小时有效期的一次性邀请码后注册，或由 `admin` 调用 `POST /api/auth/users` 代建账号。登录（`POST /api/auth/login`）带防爆破锁定：同一客户端 IP 与用户名连续失败 5 次锁定 5 分钟，返回 `429` 与 `Retry-After`。
- **API Key 用法**：可通过 `POST /api/auth/api_keys` 创建持久化密钥，明文仅在创建时返回一次，格式为 `sk-sterlet-...`；服务端只保存 SHA-256 哈希。可用 `GET /api/auth/api_keys` 查询元数据，用 `DELETE /api/auth/api_keys/{key_id}` 吊销。调用受保护接口时在请求头携带：

  ```http
  X-API-Key: sk-sterlet-...
  ```

  `X-API-Key` 不能与 `Authorization: Bearer ...` 同时传入；写接口在服务启用同源校验时仍须使用同源 `Origin` 或按策略部署。
- **安全警告**：`AUTH_REQUIRED=false` 仅限本机单人调试使用。严禁在多人共享、内网团队或公网环境使用 `AUTH_REQUIRED=false`，否则所有请求均回退到无认证本地身份，丧失多租户隔离与 `/media`、文档级 ACL 保护。

## Web 工作台

- **智能对话**默认使用「敏感工具审批」。在消息里可批准、修改参数后执行或拒绝工具调用，每次审批后会继续当前回复。模型参数可设置上下文预算、MCP 开关与长期记忆开关。消息会显示压缩提示、唤醒的记忆、模型和工具调用次数，以及 Token 用量。
- 在输入框粘贴图片或将文件拖入对话区即可添加附件。回复完成后可在顶栏导出 Markdown，也可点击回复下方的 Trace 按钮复制追踪 ID。
- **知识库中心**可选切片预设、编辑文档访问权限、从原件重建索引或删除整库。目录增量同步读取服务端路径，需先在 `CONNECTOR_SYNC_ROOTS` 配置允许的根目录。召回调试实验室默认开启 Rerank 精排，可切换开关，对比命中的精排得分。
- 管理员可在侧边栏「成员与邀请」生成一次性邀请码或代建账号。登录后可在「审计日志」按动作筛选和翻页。
- **Harness 与 MCP**可配置和管理 MCP Server，查看工具参数、SDK 就绪状态和最近对话的 Span 耗时树，也可运行离线评测。
- **记忆中心**可筛选、添加、编辑和删除长期记忆，查看留存率，手动巩固、置顶、归档或唤醒记忆。工作区常驻规则可在同一页面编辑保存。
- **录音室**可在浏览器中录音，停止后自动保存到当前浏览器的本地存储，支持试听、下载和删除；可选进入页面时自动开始。麦克风需经浏览器授权，录音不会上传到服务端。
- **编排模式切换（`fast` / `deep`）**：对话顶栏支持切换「极速问答」与「深度研究」（DeepAgent 模式）。`deep` 模式由唯一的 `AgentAssembler` 装配出 `Planner -> LangGraph Send 并行 Subgraph -> Scratchpad 落盘 -> Synthesizer/HITL 工具审批 -> Verifier` 闭环。详见 [架构设计](docs/architecture.md)、[消融评测报告](docs/ablation_report.md) 与 [面试问答手册](docs/interview_handbook.md)。

## 知识库

- 支持 PDF、TXT、Markdown、CSV、Word（.docx）和 Excel（.xlsx、.xls）。`openpyxl` 读取 .xlsx，`xlrd` 读取 .xls，Pandas 可用于代码解释器中的表格分析。入库时按工作表切片，保留表名和从 1 开始的顺序编号。每张表最多读取前 2,000 行和 50 列。
- 配置视觉通道后，含图片且可提取文字少于 20 字符的 PDF 页面会渲染成 PNG 进行 OCR。识别成功的页面带有 `ocr: true` 元数据。视觉通道不可用时，继续使用 PDF 的原始文字层。
- 上传默认每片 400 字，重叠 60 字。片长可设为 64–1500，重叠可设为 0–400 且须小于片长。同名文件上传后会替换旧切片。
- `POST /knowledgebase/search_kb` 或 `POST /knowledgebase/search_all_kbs` 接受 `query`、`top_k` 和 `mode`。`hybrid` 用 RRF 合并 BM25 和向量排名，也可选 `bm25` 或 `vector`。默认附带 `rerank_score`。传 `rerank: false` 可关闭精排，未配置 SiliconFlow 密钥或精排服务失败时使用离线精排。
- `GET /knowledgebase/list_kbs` 返回文档和切片数量。`GET /knowledgebase/{kb_name}/docs` 列出文档，`GET /knowledgebase/{kb_name}/docs/{filename}/chunks` 支持 `limit` 和 `offset`。

原始文件保存在 `data/<owner>/<kb_name>/`，每个知识库索引保存在 `knowledgebases/<owner>/<kb_name>/index.sqlite`，元数据和会话保存在 `db_server/data/info.db`。升级时会迁移旧元数据，并为 `data/` 中仍存在的旧原件重建 BM25 索引。重新上传旧文件可以补建向量。仅剩旧 Chroma 索引的文档需要找回原件后重新上传。

### 快速生成并导入企业示例知识库

[示例目录](samples/demo_kb/) 已包含 7 份虚构的企业文档，可直接导入。先在工作台注册账号，再从项目根目录运行下面的命令。首位管理员的用户 ID 是 `default`，其他账号需加 `--owner 用户ID`，可通过登录后的 `GET /api/auth/me` 查看 `user_id`。

```powershell
python scripts/seed_demo_kb.py
```

- 配置了 `SILICONFLOW_API_KEY` 时，导入会像上传一样把切片发给向量服务。命令会打印各库的切片数、向量数和实际使用的索引。没有密钥或指定 `--offline` 时仅建 BM25 索引。以后可配置密钥重新导入来补建向量。
- 普通重跑会覆盖同名示例文档，保留原有文档权限和额外文件。**加 `--reset` 会清空该用户的「研发与运维规范」和「产品与售后规范」再导入，包括两库中自行添加的文档和权限。**
- 想单独试用，可同时指定 `--db-path`、`--kb-dir` 和 `--file-dir` 指向独立的测试位置。空测试库可加 `--allow-missing-owner` 跳过用户校验，该选项不会创建账号。只有需要重新生成示例文件时才运行 `python scripts/generate_demo_kb.py`。

刷新工作台，在「知识库中心」确认研发库有 4 份文档、产品库有 3 份。选中研发库，在「召回调试实验室」用默认的 Hybrid 和精排搜索“战情室召集和复盘时限”，核对第 3 页、BM25 和精排得分。未建向量或向量服务不可用时，向量得分显示为 `—`。

「智能对话」需要可用的对话模型。`--offline` 只影响导入。新建对话后可点选示例提问，或从 [10 道题和核对要点](samples/demo_kb/demo_prompts.json) 复制。点击回答中的 `[1]` 会高亮对应来源，再打开切片可核对原文。

| 选择范围 | 可直接提问 | 核对要点 |
| --- | --- | --- |
| 研发与运维规范 | P0 的响应和止血时限分别多久？恢复后何时提交 Five-Whys 报告？请分别引用页码。 | 手册第 1、3 页，5 分钟、30 分钟和 48 小时 |
| 产品与售后规范 | 根据 Word 审批表，退款 2000 元、20000 元和 20001 元各由谁审批？ | 一线客服主管、客服总监、财务与 VP 会签 |
| 全部知识库 | 网关月度错误预算消耗 85%，客户月可用性 99.90%。发布要怎么处理？客户能申请多少抵扣，何时申请？请分别引用两个库。 | 冻结非紧急发布，抵扣当月服务时长的 10%，次月 5 个工作日内提交工单 |
| 研发与运维规范 | 从云资源月度成本表提取 2026 年 1–9 月五项费用。用代码解释器按月求和、算环比并画折线图。核对月份齐全后再计算。 | 合计 777 万元，9 月最高，为 115.1 万元 |

画图前，按下文「代码解释器」启用本地或 E2B 沙箱。在审批卡片核对代码后再执行。沙箱用检索到的表格数字计算，不能直接读取知识库里的 Excel 原件。如果检索结果缺行，可在对话框附上原表再试。

向量检索优先使用 `sqlite-vec`。扩展不可用时，NumPy 会继续使用 SQLite 中已保存的向量。`GET /api/status` 可查看向量后端、代码沙箱和 SDK 状态。

## 聊天与会话

`POST /chat/agent_chat` 接收 JSON，或含 `request` 和可重复 `files` 字段的 multipart 表单。`request` 携带 JSON。支持知识库文档格式和 PNG、JPEG、WebP 图片。知识库上传和聊天附件每次最多 20 个文件，每个文件最多 50 MiB，扩展名和内容须匹配。会话 ID 为 1 至 128 个 ASCII 字母、数字、下划线或短横线。附件文字和图片描述用于当前请求。省略 `history` 时会从 SQLite 读取会话消息，`history_len` 可以限制读取轮数。传入 `kb_scope` 可以限定工具检索的库。

### 视觉与 OCR

- 填写 `DASHSCOPE_API_KEY` 即可启用 DashScope 原生视觉接口，模型默认 `qwen-vl-max`。可用 `VISION_MODEL` 指定模型。
- 如需使用 SiliconFlow，配置 `SILICONFLOW_API_KEY` 和 `VISION_MODEL`（例如 `Qwen/Qwen2.5-VL-72B-Instruct`）。同时配置两家时，默认优先 DashScope。设置 `VISION_PROVIDER=siliconflow` 可指定 SiliconFlow。视觉服务会收到图片或需 OCR 的 PDF 页面。
- 缺少视觉配置或供应商调用失败时，图片对话会收到可读提示并继续。系统弹窗和 `GET /api/status` 会显示当前的视觉可用状态。

默认流协议为 `v2`，每个 SSE 帧包含一个 JSON 事件。客户端可以按 `type` 处理 `session`、`status`、`tool_start`、`tool_end`、`citations`、`media`、`token`、`token_reset`、`done` 和 `error`。收到 `token_reset` 时清空当前回答草稿，继续接收后续正文。`kb_scope` 使用 `["__none__"]` 时仅启用通用对话与工具（兼容旧值 `[":none"]`）。设置 `stream_protocol` 为 `legacy` 会返回逐行的 `{"answer": "..."}`，设置 `stream` 为 `false` 会返回完整 JSON。

`GET` 和 `POST /chat/sessions` 用于列出或创建会话。对 `/chat/sessions/{session_id}` 使用 `GET`、`PATCH` 或 `DELETE`，可以读取消息、修改标题和检索范围，或删除会话。

### 工具审批与上下文

`approval_mode` 默认为 `auto`。选 `ask_sensitive` 时，代码执行等高风险工具需要确认。选 `ask_all` 时，所有可调用工具都需要确认。MCP 服务器也可单独要求审批或禁止执行。

收到 `approval_required` 后，把事件中的 `session_id` 和 `interrupt_id` 连同 `decision` 发给 `POST /chat/approve`。可用 `approve` 放行、`edit` 修改（提供 `edited_args`），或 `reject` 拒绝（可提供 `reason`）。恢复后可能继续等待下一次审批，也可能输出 `done`。SQLite 检查点让服务重启后仍可继续审批，路径由 `CHECKPOINT_DB_PATH` 控制。同源客户端可在读取会话时传入 `include_pending=true`，恢复未完成的回合和审批卡片。每轮完成时，`done.telemetry` 和保存的助手消息都会记录模型调用、工具执行、审批和压缩统计。

`context_budget_tokens` 默认 12000。输入过长时先截取工具输出，再用确定性摘要保留早期对话中的关键句。模型的近期消息优先保留，压缩时会收到 `context_compacted` 事件。Token 估算使用本地缓存的 `cl100k_base`，分词词表缺失时按字符估算。

### 运行追踪与 Token 用量

`GET /api/traces?limit=20` 返回当前进程最近的对话追踪（最多 50 条）。可在「Harness 与 MCP」刷新列表并展开查看回合、模型、工具和记忆召回的耗时。追踪只记录调用信息与计数，本地无需 Collector。若部署环境已配置 OpenTelemetry TracerProvider，同样的 Span 会交给该 Provider。

每轮完成时，`done.telemetry` 和保存的助手消息带有 `trace_id` 与 `usage`。用量会累加本轮各次对话模型调用的输入、输出和总 Token。供应商有返回用量时标为 `provider`，部分或全部调用需要本地估算时标为 `estimated`。审批恢复有自己的请求追踪，保存的助手消息仍保留整轮用量。

可在环境或 `.env` 设置 `LANGSMITH_TRACING=true`、`LANGSMITH_API_KEY` 和 `LANGSMITH_PROJECT`，在 LangSmith 查看 LangChain 的调用结构和耗时。对话追踪隐藏输入、输出、元数据和异常原文。 [LangSmith 隐私配置](https://docs.langchain.com/langsmith/mask-inputs-outputs)

### 长期记忆与工作区规则

长期记忆保存在 SQLite 中，在同一个工作区的各个对话间共享。助手会从正常完成的回合里识别用户明确表达的偏好、事实、项目信息和约束，比如「记住：项目代号是白鹭」。重复表达会巩固已有记忆。新回合会召回最相关的记忆并注入上下文，成功召回的记忆也会得到巩固。离线时用中英文词法匹配。配置了向量服务时，创建记忆的正文和用于向量召回的问题会发送到该服务，计算向量相似度。

记忆越久未被使用，留存率越低。约束、偏好、项目、事实和经历的初始半衰期分别为 21、14、10、7 和 3 天，重要性会调整实际衰退速度。置顶记忆保持 100% 留存率。每次巩固都会增加回忆次数和半衰期。巡检把留存率低于 15% 的未置顶活跃记忆移到休眠区，可在记忆中心手动唤醒或彻底删除。

聊天请求默认开启长期记忆，可在模型参数中关闭，或传 `enable_memory: false`。SSE 事件 `memories_recalled` 和 `memory_saved` 会报告本轮唤醒、保存或巩固的记忆，历史消息的 `telemetry` 也会保留这些记录。

`STERLET.md` 适合记录常驻工作区规则。文件默认位于 `./db_server/data/STERLET.md`，可通过 `WORKSPACE_MEMORY_PATH` 指定文件或现有目录。记忆中心支持保存最多 16,000 字符的 UTF-8 Markdown，保存后对后续对话生效。

`GET /api/memory/items` 返回记忆和统计，可按 `status`、`category`、`q` 筛选。`POST /api/memory/items` 新建记忆，`PATCH` 或 `DELETE /api/memory/items/{id}` 可编辑、巩固、归档、唤醒或删除。`POST /api/memory/decay` 立即巡检，`GET` 和 `PUT /api/memory/workspace` 读写工作区规则。`GET /api/status` 的 `memory` 字段提供概览。

### MCP 接入

在 `POST /api/mcp/servers` 登记 `stdio`、`streamable_http` 或 `sse` 服务器，通过 `POST /api/mcp/servers/{name}/sync` 同步工具。`GET /api/mcp/servers` 查看配置和工具，环境变量值会脱敏。对 `/api/mcp/servers/{name}` 使用 `PATCH` 调整启用状态与审批策略，或使用 `DELETE` 移除。已启用并同步的工具会加入下一轮对话。单次请求可以设置 `enable_mcp: false`，全局开关为 `MCP_ENABLED`。本机部署使用可信的 MCP 服务器和单个 API worker。

## 代码解释器

默认配置 `CODE_SANDBOX_MODE=disabled` 关闭代码执行。启用 `local` 后，解释器在独立临时目录的受限 Python 子进程中运行计算与绘图，最长运行 30 秒。允许的语法和库调用由白名单控制。可用图形库时，图表通过 `/media` 和 SSE `media` 事件提供。此部署默认用于本机单用户环境。子进程与服务使用同一系统账户，部署给不受信任的多用户时应使用独立的操作系统隔离。

本地模式可用 NumPy 和 Pandas 分析内存数据，并用 Matplotlib 生成 PNG 图表。`requirements.txt` 已包含 E2B SDK。启用云沙箱需配置 `CODE_SANDBOX_MODE=e2b` 和 `E2B_API_KEY`。该模式会将待执行的代码发送到 E2B。

## 结构化日志、限流与健康探针

每次 HTTP 请求在 `sterlet.access` 记录一条 JSON 行，字段限定为 `timestamp`、`level`、`trace_id`、`user_id`、`method`、`path`、`status`、`latency_ms`。响应头 `X-Trace-Id` 与本地 `TRACE_RECORDER` 及 OpenTelemetry 的 `trace_id` 一致。日志先经过 P0-b 的 `SecretMaskingFilter`，不记录请求体、Authorization、Cookie 或 API Key。

中间件执行顺序为 `CORSMiddleware` → `IdentityMiddleware` → 结构化日志 → 限流，因此 429/503 仍带 CORS 头，日志与限流都能读到已解析的用户身份。限流按认证后的 `user_id`（匿名按客户端 IP）使用滑动窗口，阈值由 `RATE_LIMIT_PER_MIN` 配置（默认 180 次/分钟），超限返回 `429` 与 `Retry-After`；`/api/health` 始终放行。

`GET /api/health` 在 `checks` 中返回 `database`（`SELECT 1` 与只读检查）、`directories`（动态读取当前向量库、原件目录和数据库父目录，检查存在/可写）、`disk`（`MIN_FREE_DISK_MB`，默认 128）与 `sqlite_vec`（仅提示，扩展不可用时自动回退 NumPy）。数据库、目录或磁盘任一关键项失败返回 `503` 与 `status: "unavailable"`，并保留原有顶层 `status`/`database` 字段。响应不包含内部密钥或绝对路径。

`POST /knowledgebase/{kb_name}/rebuild` 从 `data/<owner>/<kb_name>/` 的原件原子重建 `index.sqlite` 与 `vec0` 索引，保留各文档原有 `allowed_users_json` 和切片参数，失败整体回滚，并写入 `rebuild_kb` 审计记录。

## 企业连接器

- `POST /api/connectors/sync_dir` 接收 `root`（`CONNECTOR_SYNC_ROOTS` 白名单下的路径）、`kb_name`、`chunk_size`、`overlap`，按文件 SHA-256 增量跳过未修改文件，复用上传时的双重文件头校验与索引流程，并写入 `connector_sync` 审计。越界路径返回 400/403。
- `POST /api/connectors/webhook/{platform}` 支持 `wecom`/`wechat`/`wechat_work` 与 `feishu`/`lark`。回调不依赖浏览器会话，服务端校验平台的 Token、时间戳（±300 秒）与 `timestamp\nnonce\n平台\n + body` 的 HMAC-SHA256 签名（Base64）。请求体上限为 1 MiB，超过返回 413。未配置密钥返回 401，验签失败或有效期内重复提交同一签名返回 403。验签后在对应租户上下文中检索知识库，返回文本与编号来源引用。

## 容器与交付

`Dockerfile` 基于 Python slim 并以非 root（UID 10001）运行；`docker-compose.yml` 挂载 `./data`、`./knowledgebases`、`./db_server/data`，带 `/api/health` 健康检查与 30 秒优雅退出。首次运行需设置 `JWT_SECRET` 和 `CORS_ALLOW_ORIGINS`，并确保宿主机挂载目录可由 UID 10001 写入。

在线热备份：`python scripts/backup_db.py create --output <目录>` 使用 `sqlite3.Connection.backup` 复制活动数据库并打包原件与索引；`python scripts/backup_db.py restore <归档> --target <目录>` 校验归档路径并恢复到新目录后执行完整性检查；`verify` 子命令只检查格式。测试用临时目录验证恢复后数据一致。

## 离线验证

```powershell
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m unittest discover -s tests -v
node --test tests/chat_export.test.mjs tests/knowledge.test.mjs
python -m eval.run_eval --strict
python scripts/e2e_playwright.py
```

`node --test` 使用 Node.js 22.7 及以上版本的内置测试工具，覆盖 Markdown 来源、文件名和文档权限解析，无需安装 npm 依赖。浏览器回归还会验证邀请和代建成员、权限与重建、目录同步、附件、真实下载、复制 Trace ID、审计筛选和分页，以及 PDF 和 Excel 引用定位与审批绘图。

`--strict` 是离线 CI 硬门禁：任一离线检查不达标即非零退出，需要真实模型的指标始终诚实标记为 `N/A (offline - requires live model)`。测试和评测使用临时目录、离线模型和固定向量，并启动本地 stdio MCP 测试进程。`scripts/e2e_playwright.py` 在空闲随机端口（从不占用 6605）启动隔离服务，使用真实浏览器覆盖登录 → 建库 → 上传 → 提问 → 点击引用 → 审计日志 → 删库，要求 0 `pageerror`、0 `console.error`。评测报告包含 BM25 与 Hybrid 在精排前后的 Hit@3、MRR@3，以及工具路由、拒答、上下文压缩、审批、循环守卫和记忆衰退结果。也可通过 `POST /api/eval/run` 运行，通过 `GET /api/eval/summary` 读取当前进程最近一次报告。

### 使用公共基准评测

默认评测集 `eval/dataset.json` 是合成的 seed 用例（`business_coverage_rate=0`），只能验证框架，不能证明真实业务准确率。可用 `--dataset` 指向外部评测集，例如 CC BY 4.0 授权的 [Bank RAG Benchmark](https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark)（100 份中文 PDF + 450 条带标准答案与应命中文档的测试案例）：

```powershell
python -m eval.run_eval --strict --dataset D:/bank-rag-benchmark/dataset_bank.json
python -m eval.run_eval --live --dataset D:/bank-rag-benchmark/dataset_bank.json
```

`dataset_bank.json` 由同目录的 `convert_to_dataset.py` 生成：按问题类型每层抽样（默认 20 条，共 200 条 business 用例），PDF 全文写入 `documents`，答案与命中文档映射为 `reference`/`expected_files`，并继承原评测集的 compaction/approval/loop 守卫用例。`--dataset` 也支持通过环境变量 `STERLET_EVAL_DATASET` 指定；离线子进程会透传该变量，因此 CI 门禁同样作用于所选数据集。两套评测集互不覆盖。使用公共基准时请按其许可证署名，且不要将测试答案当作真实业务依据。

### PDF 版面解析与论文召回评测

PDF 默认先用 PyMuPDF 快速提取文本；当文件较大（默认 ≥256 KiB 且 ≥4 页）且 MinerU 可用时，会调用 MinerU 生成带页面结构的 Markdown：`MINERU_MODE=local` 使用 `mineru-kit` 本地模型，`MINERU_MODE=remote` 使用 `mineru parse --remote`。任何失败、超时或离线单元测试都会自动回退 PyMuPDF，不会阻塞入库。解析结果按 PDF SHA-256 缓存在 `data/.mineru_cache`，可用 `MINERU_CACHE_DIR` 改写。

入库默认按 Markdown 标题与 500–700 tokens 切片（`overlap=150`），并为 `section`、`page` 和章节首句锚点保留元数据；摘要即使原文没有 “Abstract” 标题也会被识别为完整独立切片，References/Acknowledgements 等噪声章节不进入索引。对长外文文档，入库还会按切片哈希生成中文检索导读写入内部 `search_prefix` 参与向量/BM25/精排（不修改原文引用内容，离线可通过 `BILINGUAL_INDEX_ENABLED=0` 关闭），同时 BM25 过滤双字及以上汉语片段的纯单字偶联噪声。界面的「自动结构切分」预设（切片长度 0）对应这一模式，`POST /knowledgebase/{kb}/rebuild` 会沿用已保存的设置重建。

论文金标评测不绑定 `chunk_index`，而是按页、章节和证据关键词判断命中：

```powershell
python -m eval.paper_recall_eval --compare eval/paper_golden_baseline.json
python -m eval.paper_recall_eval --rebuild --compare eval/paper_golden_baseline.json
```

第一条只测当前索引；`--rebuild` 会先用原件重建 `论文` 索引（需要 SiliconFlow 向量与精排服务）。基线结果保存在 `eval/paper_golden_baseline.json`。

## 许可证

CC0 1.0 Universal。 [LICENSE](LICENSE)
