# Sterlet 求职交付包：简历亮点、3 分钟演示脚本与分批提交清单

> 所有数据、模块名和指标均直接对应仓库源码与实测结果，严禁混用离线模拟与真实模型成绩。

---

## 1. 简历项目经历（STAR 版 · 可直接裁剪）

**项目名称**：Sterlet —— 面向企业的私有知识检索与受控工具编排 Agent（`FastAPI` · `LangGraph` · `LangChain Core` · `sqlite-vec` · `MCP`）

- **S/T（背景与目标）**：针对企业私有 RAG 在跨库/多跳提问下召回不稳定、长文档塞爆上下文、模型偷换专有名词/篡改 SLA 数值，以及高风险工具缺乏安全审批闭环等痛点，主导重构 Agent 内核与可观测评测体系。
- **A（核心工程实现）**：
  1. **微内核插件契约 + 唯一组合根重构**：抽象 `ModelProvider` / `ToolSpec` / `ContextProvider` / `Guardrail` 契约，以 `AgentAssembler` 作为唯一组装根，内置与 MCP 工具自描述风险策略；将 966 行 `deep_graph.py` 按职责拆分为 `deep_planner`、`deep_worker`、`deep_tools`、`deep_graph` 四个低耦合模块，并保留 `build_agent_graph` 兼容门面。
  2. **LangGraph `fast / deep` 双模式编排**：基于 `with_structured_output(ResearchPlan)`、`Send` 并行隔离上下文子图（显式 `ResearchWorkerOutput` 规避并发键冲突）、会话级 `SessionScratchpad`（per-session 互斥锁、`mkstemp` 原子落盘、路径穿越校验及租户鉴权只读预览 API）实现深度研究闭环，并完整兼容 SSE v2（`token_reset`/`research_plan`/`scratchpad_updated`/`verification`）与 SQLite `interrupt()` 断点审批（`ask_all` 自动绕过并行 Worker）。
  3. **三层防幻觉核验插件**：实现共享 `GroundingGuardrail`、`EntitySubstitutionGuardrail`（覆盖英/中文专有名词，按分句排除否定词误判）及 `NumericConsistencyGuardrail`（`Decimal` 归一化核验百分比/金额/时限并放行明确标注的计算/换算），通过实测修复了 `deep` 首稿缺失提醒与 Windows 并发 `resolve()` 竞态。
  4. **Web 工作台与评测闭环**：在原生 JS 工作台新增 DeepAgent 任务拆解卡片、Scratchpad 只读预览弹窗（纯文本防 XSS）、Verifier 核验详情及「Harness 与 MCP」`fast vs deep` 消融对比看板，并通过 `eval/ablation_eval.py` 与 Playwright E2E 固化回归门禁。
- **R（客观量化结果）**：
  - **离线确定性基准（36 题，含中文实体与数值篡改专项）**：`deep` 较 `fast` 任务完成率 **`58.33% → 83.33%`**，目标文件全召回率 **`58.33% → 94.44%`**；对比无核验版 `deep_no_verifier`，实体偷换率 **`27.78% → 0%`**、数值无依据率 **`5.56% → 0%`**。
  - **本地真实模型 `qwen3:8b` 分层抽样消融（12 题，0 报错）**：`deep` 目标文件全召回与引用合法率均 **`66.67% → 100.00%`**，跨库与多跳完成率达 `100%`，平均 Token 消耗较 `fast` 下降 **`24.3%`**（`4561.2 → 3452.9`）；脚本计完成率 `91.67%` vs `58.33%`（详见 `docs/ablation_report.md` 口径说明）。
  - **标准全量评测与安全回归**：离线 CI 安全与护栏门禁 **9/9 = `1.0`**；本地 `qwen3:8b` 32 题标准评测 `hit_at_3 = 88.89%`、`tool_routing_accuracy = 93.75%`（延迟与 8B 忠实度门禁因本地算力限制未过云端阈值）；自动化单元测试与 Playwright E2E（`0 pageerror, 0 console.error`）全绿。

---

## 2. 3 分钟现场演示脚本（建议顺序）

> **强烈推荐零密钥离线演示沙箱（不怕没网或 API 过期）**：
> ```powershell
> python scripts/demo_sandbox.py        # 浏览器打开 http://127.0.0.1:6610，控制台会打印临时账号密码
> ```
> 若使用真实模型，改为启动 `python app_server.py`（`http://127.0.0.1:6605/`）并提前运行 `python scripts/seed_demo_kb.py`。

| 时间 | 操作动作 | 口播亮点 |
| :--- | :--- | :--- |
| **0:00 – 0:45** | 对话页选「全部知识库」+「极速问答（`fast`）」，问跨库题：“网关错误预算已用 90%，客户当月服务可用性 99.3%。发布要怎么处理？抵扣多少？” | 展示单 Loop 低延迟体验、内联 `[1]` 高亮跳到右侧来源卡片与页码切片定位。 |
| **0:45 – 1:30** | 切到「深度研究（`deep`）」，再问同一跨库题；展开 **DeepAgent 研究过程** 面板。 | 依次点给面试官看：① 结构化拆解的并行子任务卡片；② 点击 `master_index.md` 打开经鉴权防穿越的 **Scratchpad 只读预览弹窗**；③ **Verifier 独立核验** 徽章。 |
| **1:30 – 2:00** | 演示 **Verifier 拦截幻觉**：问“幻觉演示：Transformer 在战情室手册里指标如何？”及“篡改演示：数据库快照保留几天？” | 现场看到 `token_reset` 重写与 `EntitySubstitutionGuardrail` / `NumericConsistencyGuardrail` 纠偏闭环。 |
| **2:00 – 2:30** | 切换「敏感工具审批」，问“成本趋势与故障 MTTR 统计画图”。在审批卡片点击「批准执行」。 | 讲解并行 Worker **绝不绕过 HITL 红线**，高危工具执行前必在 SQLite 检查点 `interrupt()` 挂起，批准后从断点续跑并安全渲染图表。 |
| **2:30 – 3:00** | 打开侧边栏 **Harness 与 MCP**，展示 **DeepAgent 消融对比**（切换「离线确定性模拟」与「本地 `qwen3:8b` 实测」），再顺手导出 Markdown 研报（含研究计划与核验结论）。 | 收尾强调工程严谨性：诚实区分离线与真模型指标、保留 `trace_id` 端到端追踪、支持 `scripts/verify_all.ps1` 与 GitHub Actions CI 一键验收。 |

---

## 3. Git 分批提交建议（未自动提交，供你核对后执行）

1. **原有录音室改动（独立提交，不混入本次架构重构）**
   - `app_server.py`、`webui/static/app.js`、`webui/static/index.html`、`webui/static/recorder.css`、`webui/static/recorder.js`、`README.md`（先核对 `git diff` 拆出录音行与模式切换行）
2. **微内核插件契约与核验插件升级**
   - `agent/contracts.py`、`agent/plugins.py`、`agent/assembler.py`、`agent/graph.py`、`agent/harness.py`、`tools/tools_select.py`、`tools/web_fetch.py`
3. **DeepAgent 双模式拆分与 Scratchpad 安全/鉴权 API**
   - `agent/scratchpad.py`、`agent/deep_planner.py`、`agent/deep_worker.py`、`agent/deep_tools.py`、`agent/deep_graph.py`、`chat/chat_routes.py`
4. **前端 DeepAgent 可视化与消融对比看板**
   - `eval/routes.py`、`webui/static/chat.js`、`webui/static/chat.css`、`webui/static/harness.js`、`webui/static/harness.css`、`scripts/e2e_playwright.py`
5. **评测基准、回归测试与求职文档**
   - `eval/deep_dataset.json`、`eval/ablation_eval.py`、`eval/live.py`、`tests/test_assembler_and_deep_agent.py`、`docs/`

> 提示：提交前务必确认 `.env` 未被暂存（已在 `.gitignore` 中），且不将个人密钥写入提交说明。
