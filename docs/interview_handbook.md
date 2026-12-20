# Sterlet 求职面试架构问答手册（基于真实源码）

> 本文所有类名、函数名、参数阈值与行为均对应当前仓库源码，可直接用于简历项目拆解与面试连环追问准备。

---

## 一、项目定位与架构设计（高频开场题）

### Q1. 用 60 秒介绍一下这个项目，你解决了什么问题？
**答法（STAR）**：我做的是 **Sterlet（`03-私有知识检索与工具编排Agent`）**，面向企业私有知识检索和受控工具编排。核心痛点有三个：一是单一检索召回不稳、文档权限易泄漏；二是传统单 Loop ReAct 在跨库/多文档分析时容易撑爆上下文或出现幻觉偷换；三是高风险工具（如代码执行、外部 MCP）缺乏中断审批和持久化恢复。我落地了 **微内核插件契约 + `AgentAssembler` 唯一组合根 + LangGraph `fast/deep` 双模式状态机**，保留 `BM25 + sqlite-vec + RRF + Rerank` 混合检索、多租户 ACL、SQLite 断点审批（`interrupt()`）和时间衰减长期记忆，并通过 `eval/` 跑出客观指标与消融数据。

### Q2. 为什么强调“微内核 + 组合根（Composition Root）”，而不是全塞进一个 Agent 类或“集线器”？
**答法**：网络里的“集线器（Hub）”是无脑广播，对应软件设计会演变成全局耦合；我们需要的是**面向契约的插槽注册表（`ToolRegistry`）+ 唯一组合根（`AgentAssembler`）+ 确定性路由器（LangGraph）**。具体改造中，我把原本堆在 [agent/graph.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/graph.py) 里的模型网关特判、KB 目录组装、正则防幻觉校验抽到 `agent/contracts.py` 与 `agent/plugins.py`，并把工具风险策略从 `harness.py` 收敛成工具自身的 `metadata`（`ToolSpec.from_tool`）。好处是：新增工具/模型/校验插件不需要改图路由；单测时可以直接向 `AgentAssembler` 注入假 `ModelProvider` 或自定义 `Guardrail`。

### Q3. 为什么不直接用第三方 `deepagents` 库（`create_deep_agent`）重写整个项目？
**答法**：`deepagents` 适合从零做通用长程助手，但本项目已有成熟的定制底座：文档级 ACL（`kb_scope`）、SSE v2 事件流和引用号重排（`_publish_evidence`）、长期记忆衰减（`STERLET.md`）以及 `AsyncSqliteSaver` 断点审批。直接整体替换会带来协议冲突和安全边界失控风险。因此我选择**借鉴 DeepAgent 四大核心模式（规划、并行子图、文件系统草稿、校验闭环），在现有 LangGraph `StateGraph` 上原生实现 `mode="deep"`**，同时通过 `mode="fast"` 保留简单问题的低延迟直连通道。

### Q4. LangChain 和 LangGraph 在项目里各负责什么？为什么不用 LangChain 的黑盒 RetrievalQA？
**答法**：原则是**“抽象归 LangChain、编排归 LangGraph、核心检索与权限归纯 Python”**。
- **LangChain**：只用 `ChatOpenAI` 统一网关、`astream` 流式接口、`StructuredTool` 参数校验、`with_structured_output(ResearchPlan)` 结构化规划输出与 LangSmith 观测。
- **LangGraph**：负责多节点状态机、`Send` API 并行子图、`operator.add` 归并、`AsyncSqliteSaver` 断点持久化、`interrupt()`/`Command(resume=...)` 人工审批和 `get_stream_writer()` 自定义事件流。
- **纯 Python 工程层**：BM25、向量检索、RRF 融合、精排和 ACL 过滤直接保留在 `knowledgebase_server/` 与 `tools/knowledge_search.py`，可控、可单测、可定位每一分怎么来的。

### Q5. 如何保证重构不破坏现有调用方和历史测试？
**答法**：保留 [agent/graph.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/graph.py) 的 `build_agent_graph` 作为兼容门面，内部委托给 `DEFAULT_ASSEMBLER.assemble(AgentBuildSpec(...))`，`mode` 默认 `"fast"`；并保留 `AgentState`、`_missing_query_entities` 等旧导出；`tool_policy(tool)` 优先读 `tool.metadata`，对旧测试中无 metadata 的工具回退到 `DEFAULT_BUILTIN_RISKS`。

---

## 二、DeepAgent 与 LangGraph 深挖（加分题）

### Q6. `deep` 模式的图拓扑是怎么设计的？
**答法**：`START -> planner -> (Send 并行 research_worker 子图) -> aggregate -> synthesizer <-> tools -> verifier -> END`（`verifier` 最多触发 1 次 `synthesizer` 纠偏回炉）。简单问候或 `ask_all` 审批模式会跳过并发 Worker 直接进入 `synthesizer <-> tools`。

### Q7. 并发使用 LangGraph `Send` API 踩过什么坑？怎么解决的？
**答法**：真实踩到过 `InvalidUpdateError: At key 'kb_scope': Can receive only one value per step`。原因是子图 `ResearchWorkerState` 与主图 `DeepAgentState` 同名的输入字段（`kb_scope`、`kb_catalog`）在多路并行返回时被当作并发写回主状态。解决方式是给子图声明显式 **`output_schema=ResearchWorkerOutput`**，只输出带 `Annotated[list[dict], operator.add]` reducer 的 5 个归并字段，从根源杜绝主子状态并发冲突。

### Q8. `SessionScratchpad` 解决了什么问题？怎么防安全风险？
**答法**：主对话上下文预算默认 `12,000` tokens（`DEFAULT_CONTEXT_BUDGET`），如果多路检索把整段 PDF 原文直接灌进 `messages`，很快就会触发摘要压缩而丢失页码和数字。`SessionScratchpad` 把每个 Worker 抓到的完整原文落盘到 `research_<task_id>.md`，汇总索引写进 `master_index.md`，主图只拿精炼发现和全局编号引用，必要时再用 `scratchpad_read` 按需回读。安全上做了四重防护：按 `(owner_id, session_id)` 隔离目录、正则校验文件名禁止 `..` 与路径分隔符、`resolve().is_relative_to(root)` 防越界、以及单文件 `128 KB` / 会话 `1 MB` / `32` 文件配额上限。

### Q9. Planner 使用 `with_structured_output(ResearchPlan)` 时，兼容网关或离线模型不支持怎么办？
**答法**：加了优雅降级：优先调用 `model.with_structured_output(ResearchPlan)` 拿强类型 Pydantic 计划；若网关拒绝 `response_format` 或处于离线无结构化能力环境，自动回退到确定性 `_fallback_plan`，按标点/连词拆分多主题子查询并保留专有名词，同时对 `task` 数做 `max_plan_tasks=4` 截断并过滤无权限的 `knowledge_search`。

### Q10. 多个 Worker 并行检索返回各自的 `[1]`、`[2]` 引用，汇总时怎么防止编号撞车？
**答法**：`aggregate` 节点调用 [agent/deep_planner.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_planner.py) 的 `dedupe_and_renumber`，按 `(kb_name, source, page, sheet, snippet[:120])` 去重并分配全局连续 `[1..k]` 编号，同时返回 `task_maps`，再用 `renumber_text_marks` 把每个 Worker 摘要里的局部 `[n]` 重映射为全局编号；另外 `sanitize_plan_tasks` 会先给重复 `task_id` 去重（如 `t1`、`t1_2`），防止并发 Worker 覆盖彼此的 `research_<id>.md`。

### Q11. `fast` 和 `deep` 模式怎么避免重复写两套防幻觉逻辑？
**答法**：抽成了三个共享插件——`GroundingGuardrail`（拦截未检索妄断和虚构 `[n]` 编号）、`EntitySubstitutionGuardrail`（拦截英文和中文实体偷换）和 `NumericConsistencyGuardrail`（拦截百分比/金额/时限等关键数值与检索原文不符的篡改，跳过否定句与明确标注的计算/换算句）。`fast` 模式在 `call_model` 内调用，`deep` 模式由独立的 `verifier` 节点调用，同一套契约 `GuardrailVerdict` 服务双模式。

### Q12. 实体防偷换与数值核验是怎么检测的？有哪些边界？
**答法**：`missing_entities_in_evidence` 同时抽取英文专有名词（排除停用词）和高精度中文实体（引号词 `「」/『』/《》/“”` 与 `XX算法/模型/架构/框架/协议` 后缀词，要求全词与词干都不在原文出现才判定缺失），在生成前注入 `[系统核验提醒]`，草稿后按分句排除否定表达判定偷换（真实 `qwen3:8b` 实测曾抓出旧正则因 `「` 误伤“未提及 Transformer……实际研究的是 Ours”的 bug，已修复）。`NumericConsistencyGuardrail` 用 `Decimal.normalize()` 对齐数值并按单位分组比对（如 `99.9% == 99.90%`、忽略 `2026年` 等日历日期、忽略明确标注“合计/换算/平均”的句子，且把 `code_interpreter` 输出并入 `evidence_text`）；局限在于跨单位换算和隐式语义篡改仍需配合 LLM-as-a-Judge 补充评测。

---

## 三、HITL 审批、安全与多租户（工程硬核题）

### Q13. 并行工具执行和 `deep` 模式的并行 Worker 会不会绕过人工审批（HITL）？
**答法**：不会，做了严格双层守卫：
- `deep` 的 Worker 子图只挂载 `read_only_only()`（`read_only=True` 或 `risk in {"low","read"}` 且 `approval_policy == "auto"`）的工具；一旦 `approval_mode == "ask_all"` 或 `knowledge_search` 需审批，Planner 直接绕过 Worker 走主图 `synthesizer -> tools`。
- `call_tools` 在批量并行前会逐个检查全批调用是否均为只读、免审、策略未变更、未触发 `MAX_CONSECUTIVE_CALLS`；只要有一个不满足就退化为逐个串行，并在执行前通过 `interrupt()` 挂起。

### Q14. 服务在等待审批期间重启了怎么办？审批时修改了会话 `kb_scope` 会怎样？
**答法**：审批状态通过 `AsyncSqliteSaver` 持久化在 SQLite 检查点（`checkpoints.sqlite`）中，重启后 `POST /chat/approve` 用 `Command(resume={interrupt_id: decision})` 恢复；并且 `chat_routes.py` 刻意读取暂停检查点里的 `state["kb_scope"]` 而非被中途 `PATCH` 修改后的最新会话作用域，防止跨权越界（详见 `test_resume_catalog_uses_paused_scope_without_reverting_session_edit`）。

### Q15. `code_interpreter` 怎么做沙箱防护？
**答法**：默认 `CODE_SANDBOX_MODE=disabled`。开启 `local` 后在临时目录的受限子进程运行，30 秒超时，并通过 AST 白名单拦截 `os`/`open`/`socket` 等危险调用；需要强隔离时可切到 `CODE_SANDBOX_MODE=e2b` 云沙箱。

### Q16. 怎么防止越权读取其他租户的知识库、会话或草稿文件？
**答法**：JWT HS256（启动强校验 `JWT_SECRET >= 32` 字符）+ `jti` 登出吊销 + API Key SHA-256 哈希存储；知识库按 `data/<owner>/<kb_name>/` 和 `knowledgebases/<owner>/<kb_name>/` 隔离，单文档支持 `allowed_users_json` ACL；会话、MCP、记忆表均经 `check_owner` 校验；`SessionScratchpad` 按 `(owner_id, session_id)` 分桶。

### Q17. `AUTH_REQUIRED=false` 和 `web_fetch` SSRF 是怎么处理的？
**答法**：`AUTH_REQUIRED=false` 仅限本机单人调试；`web_fetch` 和非管理员的远程 MCP 传输都做 DNS 解析后逐 IP 校验公网属性（拒绝私网/回环/保留/多播地址），并将实际连接 pin 到校验过的公网 IP 同时保留原 Host 与 TLS SNI，防止 DNS Rebinding。

### Q18. SSE 流中途如果模型先吐了半句文字又决定调用工具，或者被 `verifier` 驳回重写，前端会乱码吗？
**答法**：不会。SSE v2 设计了 **`token_reset`** 事件。模型开始产出 `tool_call_chunks` 或 `verifier` 决定回炉重试时，服务端先下发 `token_reset`，前端立即清空当前草稿缓冲区再接收新流；`legacy` 协议则缓存增量直到 `done`/`error` 才输出，避免无法撤回已发送文本。

---

## 四、RAG、记忆、MCP 与可观测性

### Q19. 混合检索为什么用 RRF + 精排而不是直接加权向量分和 BM25 分？
**答法**：向量余弦相似度与 BM25 分数量纲和分布完全不同，直接相加对参数极敏感；RRF 只依赖排名位置，跨量纲鲁棒且无需重新校准，再由 Reranker（在线不可用时自动降级离线精排）对候选池精排，并做单文档切片上限防止一篇长文档霸榜。

### Q20. `sqlite-vec` 扩展不可用怎么办？
**答法**：系统自动降级到 NumPy 在内存中计算 SQLite 已存向量的余弦相似度；如果连向量服务也不可用（如无密钥或代理 TLS 错误），上传仍可建立 BM25 索引并继续可用。

### Q21. 长期记忆怎么避免越存越脏？
**答法**：`MemoryManager` 采用**艾宾浩斯半衰期衰减**：约束/偏好/项目/事实/经历初始半衰期分别为 `21/14/10/7/3` 天，被召回或重复表达时巩固提升半衰期，置顶记忆保持 `100%` 留存；巡检将低于 `15%` 留存率的记忆移入休眠区，避免陈旧信息污染提示词。

### Q22. 怎么做 Token 估算和上下文压缩才不把 `tool_calls` 配对切碎？
**答法**：`context_manager.py` 的 `_exchanges()` 将 `AIMessage(tool_calls)` 与其对应的 `ToolMessage` 绑定为原子组，压缩时永远按组保留或裁剪；长工具输出采用头尾二分 `_clip()` 截断，并把早期历史做成确定性摘要（保留编号类关键事实），避免破坏 LLM 接口对 `tool_call_id` 配对的硬约束。

### Q23. 为什么不让 Agent 无限制重试工具？
**答法**：`call_tools` 对 `(tool_name, args)` 做规范化签名 `call_signature`，连续重复超过 `MAX_CONSECUTIVE_CALLS = 2` 次就置 `termination_reason="loop_guard"` 并注入错误提示，下一轮强切无工具模型基于已有信息收尾；同时有 LangGraph `recursion_limit`（`fast=12`、`deep>=24`）双保险。

### Q24. 运行追踪和隐私保护怎么兼顾？
**答法**：`agent/telemetry.py` 同时维护进程内有界 `TRACE_RECORDER`（按 `owner_id` 隔离，最多 50 条）与 OpenTelemetry Span，HTTP 响应头 `X-Trace-Id` 与日志、`done.telemetry` 共用同一个 `trace_id`。日志启用 `SecretMaskingFilter`，LangSmith 客户端强制 `hide_inputs=True`, `hide_outputs=True`, `hide_metadata=True`。

### Q25. MCP 工具接入怎么避免安全风险与重名冲突？
**答法**：MCP 工具通过 `tools/mcp_manager.py` 的 `build_mcp_tools` 转成带 `metadata`（`risk="medium"`、`approval_policy`、`approval_identity`）的 `StructuredTool`；非管理员禁止运行本地 `stdio` MCP；多个服务器出现同名工具或超过 `64` 字符时通过 `_unique_name` 生成唯一名；同步和调用前会脱敏环境变量密钥。

---

## 五、评测、性能与演进思路

### Q26. 你怎么量化证明 `deep` 模式和 `verifier` 有效果，而不是自嗨？
**答法**：项目里有两套评测：一是原有 `eval/run_eval.py`（检索 Hit@3/MRR@3、工具路由、拒答、安全门禁与 `--live` LLM-as-a-Judge）；二是新增的 [eval/ablation_eval.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/eval/ablation_eval.py) + [eval/deep_dataset.json](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/eval/deep_dataset.json)（32 题覆盖跨库对比、多跳推理、实体偷换陷阱和直出/拒答），严格做 **`fast` vs `deep_no_verifier` vs `deep`** 三组消融对比（离线确定性模拟与 `--live` 真实模型双模式）。面试时诚实区分**离线架构/护栏验证指标**和**线上真实模型测量指标**。

### Q27. `deep` 模式的代价是什么？什么时候不该用 `deep`？
**答法**：主要代价是**端到端延迟更高**（多了规划与 Worker 总结阶段，在本地 `qwen3:8b` 实测均值 `29.7s` vs `fast` `22.0s`）。但有意思的是，**多跳场景下 Token 反而更省**（实测 `3452.9` vs `4561.2`，下降 **`24.3%`**），因为 Worker 各自处理长原文并落盘 `SessionScratchpad`，避免了把大段原文反复塞进主对话循环。简单查单一制度、问时间或闲聊应走 `fast`（或由 `planner` 判定 `needs_research=false` 快速旁路）；跨多库对比、长报告调研和易幻觉复杂问题开 `deep`。

### Q28. 如果要支撑千人并发和多 Worker 部署，当前架构的瓶颈在哪里？怎么演进？
**答法**：当前是单进程 FastAPI + 本地 SQLite（会话、索引、检查点、进程内 `TRACE_RECORDER` 和 `_active_sessions` 内存锁）。扩容路径清晰：状态与检查点迁到 PostgreSQL（`AsyncPostgresSaver`），向量索引迁到 pgvector/Qdrant，会话并发锁与限流窗口迁到 Redis，`SessionScratchpad` 迁到对象存储（S3/MinIO），Trace 接 Jaeger/OTLP Collector——因为已经做了 `AgentAssembler` 与插件端口解耦，替换存储层无需重写图编排。

### Q29. 如果再给你一周时间，你会优先补什么？
**答法**：第一，用有效云端大模型密钥（如 `DeepSeek-V3`）补跑全量 36 题 `--live` `fast vs deep` 与延迟门禁数据（当前已完成离线 36 题含中文实体与数值篡改消融，以及本地 `qwen3:8b` 12 题消融和 32 题标准评测）；第二，给 `NumericConsistencyGuardrail` 增加跨单位安全换算校验（如 `1万元 == 10000元`）与语义级忠实度二次抽检；第三，完善 `deep` 模式下的长研报导出模板（带研究子任务清单、Scratchpad 附录和全局引用索引）。

### Q30. 谈谈你在这个项目里最自豪的一个工程细节？
**答法**：是在代码拆分和并发压测时没有跳过任何边界——不仅把 966 行的 `deep_graph.py` 拆成 `deep_planner`/`deep_worker`/`deep_tools`/`deep_graph` 四个职责清晰的小模块、用 `ResearchWorkerOutput` 彻底解决 LangGraph `Send` 并发写冲突，还在补写并发单测时抓出了 `SessionScratchpad` 在 Windows 下并发 `mkdir` + `Path.resolve()` 会偶发返回 `\\?\` 扩展前缀导致 `is_relative_to` 误报越界的真实竞态 bug（通过 `_canonical_path` 统一归一前缀 + 会话级互斥锁 + `mkstemp` 原子替换修复），并且让前端的草稿只读预览弹窗严格走租户鉴权、防路径穿越和纯文本 `<pre>` 防 XSS。
