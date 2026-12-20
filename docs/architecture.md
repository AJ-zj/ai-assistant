# Sterlet 架构设计文档

> 项目路径：`03-私有知识检索与工具编排Agent`
> 核心栈：`FastAPI 0.165` · `LangChain Core 1.8.5` · `LangGraph 1.2.12` · `AsyncSqliteSaver` · `sqlite-vec` · `MCP 2.0.0`

---

## 1. 架构理念：插件契约 + 唯一组装箱（Composition Root）

项目摒弃“把模型、策略、校验、Prompt 全揉进一个大节点”的强耦合做法，也避免“集线器式盲目广播”，采用**微内核（插件注册表）+ 端口适配器（面向接口）+ 组合根装配工厂**三层解耦：

1. **身体层（独立插件，遵循统一契约）**：各能力域互不依赖，只实现 [agent/contracts.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/contracts.py) 中的最小协议或自描述元数据。
2. **组装箱（唯一组合根）**：[agent/assembler.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/assembler.py) 中的 `AgentAssembler` 只负责接线装配，按 `AgentBuildSpec.mode`（`"fast"` / `"deep"`）输出完整可运行的 LangGraph `CompiledStateGraph`。
3. **调度大脑（LangGraph 状态机路由器）**：像交换机/路由器一样按状态、权限和核验结论做确定性流转，而不承载模型网关判断、目录 SQL 查询等具体实现细节。

```mermaid
flowchart TB
    subgraph Plugins["能力插件层 (身体 · 互不依赖)"]
        MP["OpenAICompatModelProvider<br/>模型网关适配 (stream_usage 白名单)"]
        TR["ToolRegistry / ToolSpec<br/>内置工具 + Scratchpad + MCP 自描述注册表"]
        CP["CatalogContextProvider<br/>kb_scope / 目录注入 / 记忆 / Token 压缩"]
        GR["Guardrails 中间件<br/>GroundingGuardrail + EntitySubstitutionGuardrail"]
    end

    subgraph Root["唯一组装箱 (Composition Root)"]
        ASM["AgentAssembler.assemble(AgentBuildSpec)"]
        FAC["build_agent_graph(...)<br/>向后兼容门面"]
    end

    subgraph Runtimes["LangGraph 调度大脑"]
        FAST["fast 模式<br/>agent <-> tools 低延迟单 Loop"]
        DEEP["deep 模式 (DeepAgent)<br/>Planner -> Send 并行 Subgraph -> Aggregate -> Synthesizer <-> Tools -> Verifier"]
    end

    FAC --> ASM
    MP --> ASM
    TR --> ASM
    CP --> ASM
    GR --> ASM
    ASM -->|"mode=fast"| FAST
    ASM -->|"mode=deep"| DEEP
```

---

## 2. 模块职责与文件映射

| 模块 | 职责 | 关键符号 |
| :--- | :--- | :--- |
| [agent/contracts.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/contracts.py) | 抽象端口与配置契约 | `ModelProvider`, `ToolSpec`, `ToolRegistry`, `ContextProvider`, `Guardrail`, `GuardrailVerdict`, `AgentBuildSpec`, `DEFAULT_BUILTIN_RISKS` |
| [agent/plugins.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/plugins.py) | 默认“身体”插件实现 | `OpenAICompatModelProvider`, `CatalogContextProvider`, `GroundingGuardrail`, `EntitySubstitutionGuardrail`（英/中文实体）, `NumericConsistencyGuardrail`（数值单位核验）, `verify_draft_with_guardrails` |
| [agent/scratchpad.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/scratchpad.py) | 会话隔离草稿落盘工作区 | `SessionScratchpad`（每会话互斥锁、`mkstemp` 原子写、`clear()` 随会话清理、单文件 `128 KB` / 会话 `1 MB` / `32` 文件配额） |
| [agent/assembler.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/assembler.py) | 唯一组合根装配工厂 | `AgentAssembler`, `DEFAULT_ASSEMBLER` |
| [agent/graph.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/graph.py) | `fast` 运行时与兼容门面 | `build_fast_agent_graph`, `build_agent_graph`, `AgentState` |
| [agent/deep_planner.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_planner.py) | 规划、去重重排与证据广播 | `ResearchPlan`, `ResearchTask`, `generate_research_plan`, `sanitize_plan_tasks`（去重 `task_id`）, `dedupe_and_renumber`, `renumber_text_marks`, `publish_batch_evidence`（无原地篡改） |
| [agent/deep_worker.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_worker.py) | 并行研究隔离上下文子图 | `ResearchWorkerOutput`, `ResearchWorkerState`, `build_worker_subgraph` |
| [agent/deep_tools.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_tools.py) | 工具并行/串行与 HITL 执行节点 | `build_deep_tool_executor` |
| [agent/deep_graph.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_graph.py) | DeepAgent 主状态机编排 | `DeepAgentState`, `build_deep_agent_graph`（并向后兼容重导出 `ResearchPlan`/`ResearchTask`/`ResearchWorkerOutput`） |
| [agent/harness.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/harness.py) | 审批/断点/Loop 守卫/Token 统计 | `AsyncSqliteSaver`, `interrupt`, `tool_policy`, `MAX_CONSECUTIVE_CALLS = 2` |
| [tools/tools_select.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/tools/tools_select.py) | 内置自描述工具声明 | 全部工具自带 `metadata={"risk", "read_only", "approval_policy"}` |
| [chat/chat_routes.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/chat/chat_routes.py) | SSE v2、审批恢复与草稿只读 API | `ChatRequest.agent_mode`, `GET /chat/sessions/{id}/scratchpad`, `GET /chat/sessions/{id}/scratchpad/{name}`（鉴权 + 防路径穿越） |
| [eval/routes.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/eval/routes.py) | 离线评测与消融对比 API | `GET /api/eval/ablation`（只读固定 `docs/` 报告摘要） |
| [webui/static/chat.js](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/webui/static/chat.js) / [harness.js](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/webui/static/harness.js) | DeepAgent 可视化与评测看板 | 研究子任务卡片、Scratchpad 只读预览弹窗、Verifier 徽章、`fast vs deep` 消融对比柱状图与明细表 |

---

## 3. `deep` 模式（DeepAgent 架构）图拓扑

为什么不直接用第三方 `create_deep_agent(...)` 整套重写？因为现有项目已深度集成多租户 `kb_scope` ACL、SSE v2 引用重排、时间衰减长期记忆（`STERLET.md`）与 `AsyncSqliteSaver` 断点审批；直接在 LangGraph 上按 DeepAgent 四大支柱（**规划、并行子图隔离、草稿工作区落盘、核验闭环**）实现，兼容性 100% 且每行控制流透明可控。

```mermaid
flowchart TD
    S(["START"]) --> P["planner<br/>with_structured_output(ResearchPlan)<br/>异常或离线自动回退规则拆分"]
    P -->|"needs_research=false<br/>或 ask_all 保留全量审批"| SYN["synthesizer<br/>综合汇总 · 流式输出 · 绑定全部工具"]
    P -->|"LangGraph Send API<br/>(仅限低风险只读 auto 工具)"| W1["research_worker #1<br/>独立上下文 retrieve -> summarize<br/>落盘 research_t1.md"]
    P -->|"Send API"| W2["research_worker #N<br/>独立上下文 retrieve -> summarize<br/>落盘 research_tN.md"]
    W1 --> AGG["aggregate<br/>全局去重重排 [1..k] · 写 master_index.md"]
    W2 --> AGG
    AGG --> SYN
    SYN -->|"存在 tool_calls"| T["tools<br/>只读并行 / 高危或 ask 模式 interrupt() 审批"]
    T -->|"batch_messages 未完"| T
    T -->|"batch_messages 完成"| SYN
    SYN -->|"无 tool_calls"| V["verifier<br/>Grounding + EntitySubstitution (中/英) + NumericConsistency 核验"]
    V -->|"不通过且 attempt < max_verify_attempts<br/>发 token_reset"| SYN
    V -->|"通过 / 重试耗尽剥离非法 [n]"| E(["END"])
```

### 关键工程设计细节
1. **并发子图无冲突归并**：`research_worker` 子图使用显式 `output_schema=ResearchWorkerOutput`，仅回传 `operator.add` 归并字段（`research_findings`, `research_citations`, `research_steps`, `scratchpad_files`, `worker_metrics`），避免并发写入 `kb_scope` / `kb_catalog` 触发 LangGraph `INVALID_CONCURRENT_GRAPH_UPDATE`。
2. **HITL 安全边界零妥协**：并行 Worker 仅允许执行 `read_only` 且 `approval_policy == "auto"` 的检索工具；`approval_mode == "ask_all"` 时自动绕过并行 Worker，保证每一次工具调用都走主图 `interrupt()` 断点审批；`ask_sensitive` 允许只读研究并发执行，而 `code_interpreter` 等高危工具仍会在 `synthesizer -> tools` 阶段暂停等待审批。
3. **上下文防爆与证据保留**：每个 Worker 独立处理长检索原文后写入 `SessionScratchpad`（带 per-session 互斥锁与 `mkstemp` 原子落盘），汇总时通过 `renumber_text_marks` 把 Worker 局部 `[n]` 重映射为全局编号；前端可在消息卡片内直接打开经鉴权校验的只读预览弹窗。
4. **SSE v2 事件与持久化回放**：保留全部既有事件，并增量广播与持久化 `research_plan`、`scratchpad_updated`（含 `scratchpad_list`）、`verification`；刷新历史会话后仍可完整还原研究任务卡片、草稿列表和核验结论。
5. **模型抽象与三层防幻觉核验**：LangChain 负责 `ChatOpenAI` 统一适配、`StructuredTool` 参数契约、`with_structured_output(ResearchPlan)` 规划和 `LangSmith` 观测；`default_guardrails()` 统一装配 `GroundingGuardrail`（引用/未检索妄断）、`EntitySubstitutionGuardrail`（英文与中文实体偷换）和 `NumericConsistencyGuardrail`（百分比/金额/SLA 时限数值单位核验，自动跳过否定句与明确标注的计算/换算句）。

---

## 4. 数据与安全边界

- **多租户与文档 ACL**：所有 `knowledge_search` 调用均通过 `config["configurable"]["kb_scope"]` 与认证上下文隔离；`SessionScratchpad` 按 `(owner_id, session_id)` 分桶并校验 `resolve().is_relative_to(base)` 防止路径穿越。
- **沙箱与密钥脱敏**：代码执行默认关闭（`local` 受限子进程或 `e2b` 云沙箱），日志经 `SecretMaskingFilter` 脱敏，`LangSmith` 默认隐藏输入/输出/元数据。
- **防死循环与防空回包**：`MAX_CONSECUTIVE_CALLS = 2` 拦截重复工具调用，空流响应自动重试 1 次，`verifier` 最多自动纠偏 1 次并在最终定稿前剥离所有不存在的 `[n]` 编号。
