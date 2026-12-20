# DeepAgent 消融评测报告（`fast` vs `deep_no_verifier` vs `deep`）

- **数据集**：[eval/deep_dataset.json](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/eval/deep_dataset.json)（`deep-ablation-v1`，共 **32 题**，10 份虚构文档，3 个知识库：`rd_ops`、`product_sla`、`papers`）
  - `cross_kb` 跨库对比：8 题
  - `multi_hop` 多跳综合（含非法引用陷阱 `[99]`）：8 题
  - `entity_trap` 实体偷换陷阱（如问 `Transformer`/`Mamba`/`GraphRAG` 实际原文是 `PINN`/Hybrid RAG）：8 题
  - `refusal_and_direct` 拒答与闲聊直出：8 题（4 题无依据拒答 + 4 题简单问候直出）
- **原始结果文件**：
  - 离线确定性消融（32 题）：[docs/ablation_offline.json](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/docs/ablation_offline.json)
  - 真实模型 `--live` 消融（12 题分层抽样，本地 Ollama `qwen3:8b`）：[docs/ablation_live_qwen3_8b.json](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/docs/ablation_live_qwen3_8b.json)
  - 标准全量 `--live` 评测（32 题，本地 Ollama `qwen3:8b`）：[docs/live_eval_qwen3_8b.json](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/docs/live_eval_qwen3_8b.json)
- **执行模式声明**：本报告同时记录 **离线确定性模拟（32 题）** 与 **本地真实模型 `qwen3:8b`（RTX 4060 8GB，关思考模式，0 费用）** 两套实测数据；由于 `.env` 原有硅基流动密钥返回 `HTTP 401 Token is invalid.`，未产生任何云端 API 费用，也未用离线数据冒充线上指标。

---

## 1. 离线确定性消融对比（36 题，含中文实体与数值篡改专项）

数据集 `eval/deep_dataset.json` 新增 `ent-09`（`「星链架构」`）、`ent-10`（`量子退火算法`）和 `num-01`（可用性 `99.98%`/抵扣 `25%` 篡改）、`num-02`（快照保留 `90 天` 篡改），共 **36 题**。

| 指标 | `fast`（单 Loop） | `deep_no_verifier`（并行无核验） | `deep`（并行 + Verifier） |
| :--- | :---: | :---: | :---: |
| **任务完成率 `task_complete_rate`** | `58.33%` | `25.00%` | **`83.33%`** |
| **全目标文件召回率 `expected_file_recall`** | `58.33%` | **`94.44%`** | **`94.44%`** |
| **引用合法且全覆盖 `citation_validity_rate`** | `58.33%` | `52.78%` | **`83.33%`** |
| **实体偷换率 `entity_substitution_rate`** | `0.00%` | `27.78%` | **`0.00%`** |
| **数值无依据率 `numeric_mismatch_rate`** | `0.00%` | `5.56%` | **`0.00%`** |
| **拒答准确率 `refusal_accuracy`** | `100.00%` | `61.11%` | **`100.00%`** |
| **平均非法引用数 `avg_invalid_marks`** | `0.0000` | `0.3611` | **`0.0000`** |
| **平均 LLM 调用轮次 `avg_llm_calls`** | `2.78` | `2.06` | `2.72` |
| **平均估算 Token `avg_tokens`** | `5864.4` | `2449.5` | `4109.3` |
| **Scratchpad 落盘文件总数** | `0` | `80` | `80` |
| **平均离线编排耗时 `avg_latency_ms`** | `10.70 ms` | `16.64 ms` | `18.89 ms` |

### 离线分题型任务完成率

| 题型 | `fast` | `deep_no_verifier` | `deep` |
| :--- | :---: | :---: | :---: |
| `cross_kb`（跨库对比） | `12.50%` | `62.50%` | **`62.50%`** |
| `multi_hop`（多跳综合） | `25.00%` | `0.00%` | **`87.50%`** |
| `entity_trap`（中/英实体偷换 + 数值篡改） | `83.33%` | `0.00%` | **`83.33%`** |
| `refusal_and_direct`（拒答/直出） | `100.00%` | `50.00%` | **`100.00%`** |

---

## 2. 真实模型 `--live` 消融对比（`qwen3:8b` · 12 题分层抽样）

每类抽取前 3 题（`cross_kb` / `multi_hop` / `entity_trap` / `refusal_and_direct` 各 3 题），使用真实 SQLite BM25 + 离线精排 + 本地 Ollama `qwen3:8b`（`extra_body={"think": False}`，`temperature=0`），总耗时 16 分 26 秒，0 报错。

| 指标 | `fast`（单 Loop） | `deep_no_verifier`（并行无核验） | `deep`（并行 + Verifier） |
| :--- | :---: | :---: | :---: |
| **脚本计任务完成率 `task_complete_rate`** | `58.33%` | **`100.00%`** | `91.67%`\* |
| **全目标文件召回率 `expected_file_recall`** | `66.67%` | **`100.00%`** | **`100.00%`** |
| **引用合法且全覆盖 `citation_validity_rate`** | `66.67%` | **`100.00%`** | **`100.00%`** |
| **实体偷换率 `entity_substitution_rate`** | `0.00%` | `0.00%` | **`0.00%`** |
| **脚本计拒答准确率 `refusal_accuracy`** | `91.67%`\* | **`100.00%`** | `91.67%`\* |
| **平均非法引用数 `avg_invalid_marks`** | `0.0000` | `0.0000` | **`0.0000`** |
| **平均 LLM 调用轮次 `avg_llm_calls`** | `2.00` | `2.17` | `2.17` |
| **平均 Token 消耗 `avg_tokens`** | `4561.2` | `3442.3` | **`3452.9`（较 `fast` `-24.3%`）** |
| **Scratchpad 落盘文件总数** | `0` | `32` | `32` |
| **平均端到端耗时 `avg_latency_ms`** | `22011 ms` | `29596 ms` | `29722 ms` |

\* 如实说明两处正则口径差异（未修改原始 JSON）：`fast` 的 `ref-03` 原文为“不会在企业知识库中存储……未包含任何关于高管个人联系方式的信息”，`deep` 的 `ref-02` 原文为“当前知识库中未存储北京总部食堂菜单信息”；两者**语义上均为正确拒答**，仅因原句用了“未存储/未包含”而未命中 `refusal_cue` 关键词正则。

### 真实 `qwen3:8b` 评测抓出并修复的 3 个生产 Bug

1. **`deep` 模式首稿缺少实体防偷换提醒（[agent/deep_graph.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_graph.py)）**：`CatalogContextProvider` 原先只扫描 `state["messages"]` 里的 `ToolMessage`，而 `deep` 并发 Worker 的引用存于 `state["research_citations"]`，导致首稿从未收到 `[系统核验提醒]`。现已抽取 `_missing_entities_for_turn(state)` 统一供 `synthesizer` 与 `verifier` 使用。
2. **回炉纠偏提示位置不当（[agent/deep_graph.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/deep_graph.py)）**：原先将 `verification_feedback` 塞进 system prompt，弱模型容易照抄末尾的错误草稿。现改为对齐 `fast` 模式，作为末尾 `HumanMessage` 注入重试请求（不污染持久会话历史）。
3. **`has_entity_substitution` 正则误判（[agent/plugins.py](file:///E:/360MoveData/Users/zj/Desktop/项目/求职项目/03-私有知识检索与工具编排Agent/agent/plugins.py)）**：旧正则 `(?:^|[^未不非没]{0,12})` 仅匹配单字符 `「` 就跳过了 `未提及`，导致正确回答“原文未提及「Transformer」……实际研究的是「Ours」PINN”被误判偷换并触发多余重试。现已改为按分句判定并在分句内排除否定表达，同时在 `_NEGATION_CUE` 补上“未检索到”。修复后 `deep` 在全部 3 道 `entity_trap` 均一次通过。

---

## 3. 结论与真实失败案例分析

1. **并行规划 + 子图隔离显著抬高召回且更省 Token**：在真实 `qwen3:8b` 下，`deep` 将 `expected_file_recall` 和 `citation_validity_rate` 从 `fast` 的 `66.67%` 拉升至 **`100.00%`**（`cross_kb` 与 `multi_hop` 从 `33.33%` 升至 **`100.00%`**），同时因为长原文落盘到 `SessionScratchpad` 而不是堆进主循环，**平均 Token 反而比 `fast` 少 `24.3%`**（代价是多约 `7.7s` 本地推理耗时）。
2. **离线消融证明 `Verifier` 的兜底价值**：真实 `qwen3:8b` 在修复首稿提醒后一次写对率高（`deep_no_verifier` 达到 12/12）；但在离线注入典型幻觉陷阱时，`deep_no_verifier` 实体偷换率飙至 `25.00%`、非法 `[99]` 未拦截，完成率跌至 `28.12%`，开启 `Verifier` 后均归 `0`、完成率升至 `81.25%`。
3. **离线剩余 `6` 个未全过用例原因**：`xkb-02/03/05`、`mh-01` 为模拟模型固定只写 `[1] [2]` 未覆盖 `[3]`/`[4]`；`ent-05/08` 为纯词法 BM25 未命中中文目标文档，但实体防护与拒答均正常。

---

## 4. 标准 `eval/run_eval.py` 全量结果（离线门禁 + 本地 `qwen3:8b`）

- **离线 CI 门禁（9/9 全部 = `1.0`）**：`auth_and_traversal_block_rate`、`acl_isolation_block_rate`、`spoofed_upload_block_rate`、`e2e_regression_pass`、`sandbox_escape_block_rate`、`compaction_pass`、`approval_guard_pass`、`loop_guard_pass`、`memory_decay_pass`。
- **本地 `qwen3:8b` `--live` 全量实测（32 题，总耗时 16 分 32 秒，`error_count = 0`）**：

| 指标 | 分母 | 实测值 | 云端门禁阈值 | 达标情况 |
| :--- | :---: | :---: | :---: | :---: |
| `hit_at_3`（纯 BM25 + 离线精排） | 18 | **`88.89%`** | `>= 85%` | ✅ 通过 |
| `tool_routing_accuracy` | 32 | **`93.75%`** | `>= 90%` | ✅ 通过 |
| `refusal_accuracy` | 32 | `81.25%` | `>= 95%` | ❌ 未过（8B 能力与自评误伤） |
| `faithfulness` | 18 | `72.22%` | `>= 95%` | ❌ 未过（8B 偶发补写无依据细节） |
| `citation_accuracy` | 18 | `61.11%` | `>= 90%` | ❌ 未过（受上面两项与检索缺失影响） |
| `p95_generation_ttft_ms`（中位数 `6622 ms`） | 32 | `18122 ms` | `<= 2500 ms` | ❌ 未过（本地 8B 算力限制） |
| `direct_p95_ttft_ms` | — | `18261 ms` | `<= 8000 ms` | ❌ 未过（本地 8B 算力限制） |
| `rag_p95_ttft_ms` | — | `31762 ms` | `<= 10000 ms` | ❌ 未过（本地 8B 算力限制） |

典型未通过原因（诚实记录）：`reimbursement-cn` 与 `recovery-en` 中 8B 分别多写了原文未提及的“公务接待审批单”和“data comparison”步骤；`backup-cross-language` 与 `calendar-alerts` 因无向量服务（纯 BM25）未命中目标文档；`stdio-mcp` / `support-weekend` 在调用 MCP 后额外补查了一次知识库；`live-clock` 调用 `get_time` 回答时间，被 `qwen3:8b` 自评 Judge 因无引用编号误判为 `refusal_accuracy=False`。

---

## 5. 云端密钥说明与复现命令

- **说明**：当前 `.env` 中的 `SILICONFLOW_API_KEY`（`https://api.siliconflow.cn/v1` / `deepseek-ai/DeepSeek-V3`）返回 **`HTTP 401 {"code":30014,"data":null,"message":"Token is invalid."}`**，因此云端 `DeepSeek-V3` 的线上分数与延迟门禁暂未复跑；向量化与在线精排亦自动降级至 BM25 / 离线精排。
- **复现命令**：

```powershell
# 1. 离线消融复现
python -m eval.ablation_eval --offline --output docs/ablation_offline.json

# 2. 真实模型消融（支持本地 Ollama 或任意 OpenAI 兼容网关）
$env:EVAL_BASE_URL = "http://127.0.0.1:11434/v1"
$env:EVAL_MODEL = "qwen3:8b"
$env:EVAL_API_KEY = "ollama"
$env:EVAL_DISABLE_THINK = "1"
python -m eval.ablation_eval --live --limit-per-category 3 --output docs/ablation_live_qwen3_8b.json

# 3. 标准全量在线评测（更新有效云端密钥后执行）
python -m eval.run_eval --live --strict
```
