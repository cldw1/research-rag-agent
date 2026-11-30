# Research RAG Agent 与 PaperAgent：后续迁移改进清单

核对日期：2026-11-24。参考版本：PaperAgent `6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b`。这是此前采用的固定版本，不代表上游最新版本。本清单基于当前本地源码、已完成实验记录和该版本的上游源码；前六项已完成代码迁移与离线验收，真实模型验收因连接失败未完成；其余未勾选项仍为后续建议。实施入口与边界见 [前六项迁移说明](quality_upgrade.md)。

## 已具备的基础

| 能力 | 当前项目 | 本次判断 |
|---|---|---|
| 文档与存储 | PDF、DOCX、MD、TXT；OCR；结构化/自适应分块；SQL 会话与版本化索引 | 保留现有实现，无需整体替换上游 corpus/library |
| 检索与引用 | BM25、BGE/FAISS、RRF、证据扩展、多文档分配、稳定引用与来源版本校验 | 继续在现有检索契约上接入新能力 |
| 问题改写 | Query Rewrite、多轮上下文、约束保留、英文词法查询 | 已有，继续做失败案例优化，不能重复列为从零迁移 |
| 多 Agent | 协调者、独立论文 Worker、核验、一次有界定向补证、全局预算 | 已实现；上游固定版本主要提供阶段式编排模式 |
| 记忆与恢复 | 有来源的规则压缩记忆、角色视图、持久化运行状态、显式恢复 | 已实现；模型语义压缩和长对话效果实测仍可补充 |
| 网页工作台 | 文献库、会话、SSE、原文阅读、高亮、设置与响应式展示 | 已接入并完成本轮界面优化，可继续增强可观察性 |
| 测评 | 检索实验、Query Rewrite、A/B/C/D Harness、60 题 A/D 答案 AI 审阅 | 已有；长对话、成本优化和独立人工校准仍需补齐 |

## 优先清单

P0 为建议优先处理；P1 为第二阶段；P2 为按使用需求安排。工作量为相对估计，均不代表已证明的效果提升。

| 编号 | 优先级 | 待办 | 当前差距与交付要求 | 工作量 |
|---|---|---|---|---|
| 1 | P0 | [x] 部分回答与证据缺口输出 | `MultiResearchAgent` 修订仍未通过核验时会整体降级为拒答。借鉴 Reflect 的 `partial_answer`，只交付逐项核验通过的结论，列出未解决项；不得直接放行原先未通过的整篇草稿 | 中 |
| 2 | P0 | [x] 逐项核验与问题完整性检查 | 当前核验主要返回整体 `supported/issues`。借鉴 Generate 的逐单元审查，再扩展为子问题→论断→来源→判定；问题是否答全与论断是否有依据分开统计 | 中—大 |
| 3 | P0 | [x] 将 Cross-Encoder 接入正式问答链路 | 本地已有独立 `Reranker` 与实验脚本，不属于从零新增。参考 `RerankStage`、标题/章节/正文输入和排名融合，适配上传文档与多文档检索；保留文档/index/chunk 身份和最终证据预算，提供开关与延迟对照 | 中 |
| 4 | P0 | [x] 实际拒答文本审计 | 参考 `eval/audit_refusals.py`，独立判断实际回答属于作答、部分作答、澄清还是拒答，区分必要拒答与误拒。先复核现有 7 个多 Agent 整体拒答案例，保留旧结果及原文 | 小—中 |
| 5 | P0 | [x] Token 成本与质量的配对评测 | 参考 `eval/run_token_efficiency.py`，在同题、同证据和明确预算下比较上下文视图、提示和核验策略；分别记录逻辑请求、实际新调用、已报告 Token、未知用量、P50/P95 与质量变化 | 中 |
| 6 | P0 | [x] 长对话记忆效果评测 | 参考 `eval/run_long_memory.py` 的 off/on/rules/semantic 对照。先比较现有无记忆与规则压缩，再加入语义压缩；覆盖话题切换、约束保持、远距离追问、文献隔离，不把工程检查当成效果提升 | 中 |
| 7 | P1 | [ ] 扩展意图、澄清与任务路由 | 已有改写和单/多 Agent 路由。参考 Guardrails/NLU/general-answer 分支，增加概念解释、论文事实、比较、文献发现及歧义澄清；通用解释与论文证据回答应有明确展示和引用规则 | 中 |
| 8 | P1 | [ ] 本地相关文献发现 | 目前有标题、文件名、标签过滤及 Chunk 检索。借鉴 `select_papers`，按标题、摘要或引言筛选整篇论文并说明相关理由，支持排除已知论文和指定数量，返回真实文献 ID | 中 |
| 9 | P1 | [ ] arXiv 联网文献搜索 | 借鉴 `ArxivSearch`，新增明确的联网开关、来源范围、结果数限制、标题/摘要相关性筛选和原始链接；按请求快照固定本轮模式，不混淆本地与联网结果 | 中 |
| 10 | P1 | [ ] 搜索结果下载、去重与入库 | 参考 arXiv 下载和网页导入流程。查找与下载分别执行；在用户明确要求后下载，按 arXiv ID/内容哈希去重，复用现有解析、索引和任务进度机制，保留逐篇结果与下载来源 | 中—大 |
| 11 | P1 | [ ] 可选模型语义记忆压缩 | 当前规则压缩已有来源与预算约束。借鉴 `SemanticMemoryCompressor`，新增超预算触发、压缩提案、独立审查、来源追溯、原子替换及失败回退；摘要只作记忆，最终论断仍回到原文 | 中—大 |
| 12 | P1 | [ ] 记忆可视化面板 | 借鉴终端 `/memory` 的可检查性，二次设计网页面板，展示当前主题、用户约束、历史来源、未解决项及压缩前后预算；需要新增展示接口，不是上游现成网页的直接复制 | 中 |
| 13 | P1 | [ ] 更清楚的阶段与子任务展示 | 已有 SSE、阶段事件和用量明细。基于现有运行记录展示论文 Worker、核验、补证、复用与失败的关系，补齐可获取的阶段耗时和成本；无计时记录的旧任务保持未知 | 中 |
| 14 | P2 | [ ] 精选论文与示例研究任务包 | 借鉴 `corpus.acquire_selected`、论文清单和评测资料，提供可选的学习/演示语料及版本记录。现有 10 篇真实 PDF 与 QASPER 不需要替换；开发语料和独立留出评测保持分离 | 小—中 |
| 15 | P2 | [ ] 统一交互式 CLI | 参考 `nano_claude.py` 的 `/trace`、`/memory`、会话保存与加载交互。复用当前 ChatService、会话和 Harness，避免网页/CLI 各维护一套业务状态 | 中 |
| 16 | P2 | [ ] 启动诊断与环境自检 | 当前 `start.py` 已可启动网页。借鉴启动体验，补充依赖、端口、模型缓存和索引状态的可理解诊断；针对原生 Windows 实现，不照搬 WSL 路径或改动密钥保存策略 | 小—中 |

其中，第 1、3—11、14—16 项有明确上游机制可借鉴；第 2 项的问题完整性部分、第 12 项的网页面板、第 13 项的多 Agent 展示需要结合本项目扩展。不能把整张表理解为上游已经有一套可直接复制的完整实现。

## 为什么先处理质量与成本

当前 60 道相关开发题的 AI 审阅结果为 A 完全正确 26/60、D 完全正确 42/60。D 的 7 道零分答案均为核验失败后的整体拒答；其已报告生成 Token 约为 A 的 3.15 倍。因此建议先解决部分交付、逐项核验和成本问题，再扩大工具或 Agent 数量。

这些是当前开发集上的暂定 AI 审阅结果，包含一条明确标记的 AI 补审，不是独立人工准确率或广泛泛化成绩。参考项目 README 中的检索、问答和 Token 数据也不能直接与本项目比较或写入本项目成绩。

## 单独规划的工程扩展

下列需求属于本项目自己的工程化方向，未在本次核对的参考版本中确认是可以直接迁移的成熟模块：

- 用户账户、租户数据隔离、权限和配额。
- MySQL、Redis、独立任务队列、Docker/Compose 与远程部署；现有 Starlette API 和 SSE 已经存在。
- LangGraph Runner 或分布式调度；当前原生 Harness 已具备显式持久化恢复，是否替换应由真实需求决定。
- 全自动无人值守恢复。当前显式恢复及未知请求处理已有实现；自动继续付费模型请求应另行设计，不能视作单纯补迁移。

## 推荐顺序

1. 先处理 1、2、4，针对现有拒答和漏答做可回归的修复。
2. 接入 3，并通过 5 比较质量、延迟与 Token 代价。
3. 建立 6 的长对话评测，再决定 11 的模型语义压缩是否值得默认启用。
4. 依次接入 7—10，形成发现文献、导入、阅读、比较的完整工作流。
5. 完成 12、13 的可观察性，再按需要安排 14—16 与工程化扩展。

新策略冻结后，使用保留论文进行独立验证；不向现有冻结实验目录回填新答案。

## 已核对的来源

- [PaperAgent 固定版本与功能说明](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/README.md)
- [阶段决策、重排序接入、部分回答与逐单元核验](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/stages.py)
- [Cross-Encoder 与排名融合](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/retrieval/rerank.py)
- [论文级相关性选择](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/discovery.py)
- [arXiv 搜索与受限下载](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/retrieval/literature.py)
- [语义记忆压缩与审查](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/memory_compression.py)
- [长对话记忆对照](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/eval/run_long_memory.py)
- [Token 配对实验](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/eval/run_token_efficiency.py)
- [实际拒答审计](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/eval/audit_refusals.py)
- 本地对照：`src/agent/multi_research.py`、`src/agent/research_memory.py`、`src/agent/multi_runtime.py`、`src/retrieval/reranker.py`、`web/presentation.py`、`web/static/app.js`、`docs/research_memory_harness.md`、`docs/multi_agent_accuracy_60_final.md`。
