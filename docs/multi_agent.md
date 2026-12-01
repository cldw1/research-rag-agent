# 多 Agent 协作与任务调度

跨论文协作已经接入现有应用服务、Web 工作台和 Streamlit 科研问答页。系统采用阶段编排、角色上下文隔离、工具白名单与运行追踪；协调者和独立论文 Worker 统一遵循文档、索引及引用协议。

## 使用入口

模型设置保留「Agent 协作模式」，Web 和 Streamlit 默认选「自动」。网页工作台的自动模式使用统一意图路由，Streamlit 保留原先的单/多 Agent 自动选择。

| 模式 | 行为 |
|---|---|
| 自动 | 通用解释或澄清无需检索；论文问答使用单 Agent；普通跨论文比较采用逐篇取证工作流，复杂比较进入完整协作路径 |
| 单 Agent | 使用已有问答链路及原有可选证据补检 |
| 多 Agent | 强制跨论文协作；条件不足时提示原因，不创建失败的问答回合 |

例如选择两篇论文后提问：「比较这两篇论文的方法与实验设置，分别给出原文引用。」

跨论文协作仍要求 2–5 篇论文及支持工具调用的模型。底层 `ResearchChatService.ask` 的默认参数为 `agent_mode='single'`，兼容已有调用者。启用新版自动路由需显式传入 `adaptive_routing=True` 与 `agent_mode='auto'`。完整多 Agent 路径还要求独立客户端工厂 `provider_factory`；工厂每次必须创建独立客户端，不能返回主 Agent 或其他 Worker 正在使用的同一个对象。凭证仅由调用闭包持有。

## 协作能力

| 部分 | 实际行为 | 代码 |
|---|---|---|
| 协调者 | 根据问题和所选文献元数据规划任务；严格校验每篇文献一个任务，非法计划回退为按文献分配原问题 | `src/agent/multi_research.py` |
| 论文 Worker | 独立客户端、消息上下文、工具循环、引用注册表和检索会话；只允许操作分配给自己的文献及绑定索引 | `PaperWorker` |
| 并发取证 | 最多同时运行两个 Worker；模型请求并行，缓存 Embedding 资源的检索执行加锁 | `multi_research.py`、`src/retrieval/session.py` |
| 统一引用 | 根据实际取回的 Chunk 合并原文；按子任务相关性、文献覆盖和完整块预算筛选，主线程统一注册，复用会话稳定编号 | `MultiResearchAgent._merge` |
| 汇总与核验 | 协调者基于原文生成草稿，核验角色使用独立消息上下文检查主张与引用；代码另行检查引用存在性、文献引用覆盖和响应完整性 | `_review`、`_valid_draft` |
| 有界修订 | 核验失败且预算充足时最多修订一次；若存在通过逐项核验的回答单元，可交付有据的子集；再次核验异常时可恢复首次有效核验及对应证据 | `MultiResearchAgent.run` |
| Harness | 整个任务共享调用预算、截止时间、取消信号与逐阶段日志；记录每次模型调用的角色、状态及实际返回的 usage | `src/agent/multi_runtime.py` |
| 保存与展示 | 主会话保存原问题、通过核验的最终答案和统一引用；Worker 摘要及取证信息保存在结果元数据，工作台展示阶段进度与历史追踪 | `src/chat_service.py`、`web/`、`pages/2_research_chat.py` |

Worker 自主选择受限工具和具体检索 query，最多两次模型请求、一次工具调用；当前版本不递归创建 Agent。核验角色单独构造消息，不继承协调者草稿生成的对话；同一主客户端顺序执行规划、汇总、核验，Worker 客户端各自独立。

Worker 失败时继续使用其他文献的真实证据，并向汇总和核验阶段明确传递缺失文献。用户取消会关闭正在调用的各客户端，取消结果不提交成功历史。内部草稿及 Worker 生成过程不流式展示，最终答案在核验结束后出现。

## 实际预算

默认 `MultiAgentPolicy`：最多 16 次应用层模型请求、2 个并发 Worker、5 篇论文、120 秒任务截止时间。规划及 Worker 为汇总、核验和可能的修订预留请求额度，所有 Worker 竞争同一个原子计数器。上下文继续使用原有 SlidingWindow。

普通跨论文比较使用 `worker_mode='workflow'`，每篇文献直接检索，无额外规划和 Worker 生成调用，随后统一综合、核验及有界修订。该路径的共享请求预算为 8 次；固定双文献离线样例分别验证完整协作 7 次与工作流 2 次调用，实际模型质量与计费成本仍需同题验证。

最终汇总最多使用 5 个 Chunk、7,400 字符，与现有单 Agent 的证据上限一致；小上下文配置可能进一步降低字符上限。每个 Worker 有自己的中间检索上下文，因此多 Agent 的总输入量通常更高。

16 次指 provider 协议调用次数；SDK 原有的传输重试仍受其自身设置限制，不能把应用计数解释为 HTTP 次数或保证无重复计费。失败或中断而未报告 usage 的请求记录为未知，不记为零 Token。任务截止时发出取消并关闭客户端，实际返回时间仍可能受底层网络库中断速度影响。

协作路径使用自己的核验和一次修订，不再叠加原有单 Agent 的 `evidence_retry`，避免绕过共享预算。

## 持久化边界

运行中的状态快照写入文档数据目录的 `agent_runs/<run_id>.json`，包含会话与回合标识、索引版本绑定、模型配置、任务结果、调用记录和阶段事件，不写 API Key、客户端或原生签名。最终结果和引用仍由现有 SQL 会话事务保存。

v2 已接入显式断点恢复：重启后可复用已完成的 Worker 与阶段响应，校验输入身份后继续未完成步骤。恢复保持已消耗的请求和活动耗时，未知调用需明确启用重试。备份包含运行 JSON，不复制进程锁；不保证远程请求恰好执行一次或无重复计费。

当前使用 Python 原生有界运行层，无需安装 LangGraph。结构化科研记忆、上下文压缩、定向补证和测评 Harness 已接入，详见 [科研记忆与 Harness 使用说明](research_memory_harness.md)。分布式队列与自动后台续跑仍不在当前实现范围。

## 验证与真实模型入口

离线验收使用真实 SQLite、FAISS 和脚本化模型协议，覆盖独立 Worker 并发、子范围限制、稳定引用、失败文献、核验与再次核验、拒绝发布未通过草稿、取消、预算和 Web 后台任务。它验证工程行为，不测量真实模型的回答质量。

本轮本地完整回归通过 758 项测试，覆盖 Web 后台任务、进程强制退出后的恢复、脚本化模型对照、证据筛选、动态路由和严格缓存回放，并验证引用字面量识别与已核验内容保留。该结果衡量工程行为，不是实际问答正确率。

真实模型对照入口：

```powershell
.venv\Scripts\python.exe scripts/evaluate_multi_agent.py --live --demo
```

该命令使用已缓存的 BGE 和两份内容已知的合成文档，真实请求 DeepSeek，分别运行单 Agent 和多 Agent，输出调用量、报告的 Token、耗时、证据覆盖、引用异常及核验状态。它是连通性与流程验收，不是论文问答准确率基准。`.env` 中需配置 `DEEPSEEK_API_KEY`。

也可以指定现有真实论文库和文档 ID：

```powershell
.venv\Scripts\python.exe scripts/evaluate_multi_agent.py --live --data-root data/copilot_v2 --document DOC_ID_A --document DOC_ID_B --question "比较两篇论文的方法和实验设置"
```

这一模式在指定文档库中新建两个测评会话，不修改已有回合。完整答案位于 `data/multi_agent_evaluation/<run_id>/`，汇总默认位于 `results/multi_agent_live.json`。脚本不推断语义准确率，失败请求不标为完成。

首轮 48 组真实调用与修正后的 A 组 12 题均已完成，原失效 A 单独保留。跨批次对照、片段预算偏差和离线重算见 [真实结果汇总](multi_agent_validated_comparison.md)。本批证据召回未显示多 Agent 优于单 Agent；人工审核的答案正确率仍未完成。


2026-11-24: [Worker query alignment and offline evidence-selection results](multi_agent_evidence_optimization.md). Offline replay is separate from the historical live answer comparison.
