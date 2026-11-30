> Implementation update (2026-11-23): the native coordinator/worker/verifier path, evidence-backed memory, bounded targeted retrieval, A/B/C/D evaluation, and explicit durable resume are implemented. See [current implementation](multi_agent.md) and [memory/harness usage](research_memory_harness.md). LangGraph integration, distributed scheduling and unattended automatic resume below remain proposals; this document retains the original design discussion.

# Research RAG Agent：Multi-Agent 与 Harness 迁移方案

日期：2026-11-23。本文是基于当前源码的设计方案；拟新增模块、预算及验收目标尚未作为功能实现或实验成绩。

## 1. 推荐方向

建议采用“共享 Harness + 按任务路由 + 协调者与检索 Workers + 有界证据核验”。普通单篇问答沿用现有 ResearchAgent；明确的多论文比较、多个相对独立的研究子问题进入多 Agent 路径。

Harness 指运行控制层：模型调用、工具调用、上下文、预算、取消、运行状态、恢复及 Trace。Evaluation Harness 指开发时的可复现测评设施；它复用相同协议与记录，但不负责生产任务调度。

Agent 按独立决策和工具循环划分。Query Rewrite、分块、RRF 和证据格式化继续作为函数或工具。多个 Python 阶段、多个 LLM 请求都不能单独证明存在多个自主 Agent。

## 2. 已确认的参考项目与可迁移内容

主要参考为此前已接入的 [DaoshanGui/PaperAgent](https://github.com/DaoshanGui/PaperAgent)，本次核对固定版本 `6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b`（2026-11-18）。该版本的研究入口主要采用阶段式编排；适合迁移阶段契约、追踪和补查机制。独立的协调者与 Workers 由本项目的任务和存储约束决定。

| 已读取的上游源码 | 可借鉴机制 | 当前本地基础 | 建议落点 |
|---|---|---|---|
| [pipeline/orchestrator.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/orchestrator.py) | 阶段编排、统一执行边界、降级状态 | ResearchChatService、ResearchAgent、evidence_retry | 调度入口与阶段结果契约 |
| [pipeline/stages.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/stages.py) | EvidenceRefiner 的有界 Retrieve/Rerank/Reflect 补查 | prepare_evidence_retry、已验证检索器 | 按具体证据缺口分配一次补查 |
| [pipeline/trace.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/trace.py) | TurnTrace、StageTrace、阶段耗时与状态 | on_event、request_usage、retrieval_settings | 带父子关系的 RunEvent / Span |
| [pipeline/prompt_context.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/prompt_context.py) | 按阶段构造上下文、保留来源 | SlidingWindow、QueryRewritePolicy | 协调者、Worker、Verifier 各自的输入视图 |
| [pipeline/memory.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/pipeline/memory.py) | 活跃话题、来源关联的事实与摘要分离 | 已存对话、稳定引用与文档索引版本 | 先保存任务与来源摘要，再按需扩展长期记忆 |
| [agent.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/agent.py)、tool_validation.py | 工具白名单与参数校验 | _execute 的白名单、字段与范围校验 | 独立 ToolGateway，附加 Worker 子范围 |
| [eval/checkpoints.py](https://github.com/DaoshanGui/PaperAgent/blob/6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b/eval/checkpoints.py) | 源码、数据、配置、索引共同组成实验指纹 | 现有评测源码快照、逐题请求/响应 | 实验缓存与回放指纹；这是评测复用机制，不是生产任务 checkpoint 引擎 |

实际移植新增源码时沿用项目的来源与授权记录，补充 THIRD_PARTY_NOTICES 中的文件映射。本文先给出接口与设计映射。

补充参考为 [Anthropic 多 Agent 研究系统](https://www.anthropic.com/research/multi-agent-research-system)、[长任务 Harness](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)，以及 [LangGraph 工作流](https://docs.langchain.com/oss/python/langgraph/workflows-agents) 与 [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)。它们提供设计模式与运行设施，不能作为本项目效果提升的证据。

## 3. 当前已经具备什么

| 能力 | 当前实际实现 | 本次迁移需要补充 |
|---|---|---|
| 工具执行 | ResearchAgent._execute 校验工具、参数、文档范围 | 所有角色共用 Gateway，Worker 只能缩小范围 |
| 运行预算 | max_rounds=5、max_tool_calls=2；上下文预算 | 整个任务共享的调用、Token 预留、检索与时间预算 |
| 取消 | CancellationToken 关闭单次调用、停止任务 | 父任务取消传播到所有 Worker 与排队任务 |
| 运行记录 | 回合结果内的工具、用量、检索设置 | 分层 run_id / task_id / span_id / parent_span_id |
| 数据与引用 | 版本绑定的文档、稳定引用、完整对话 | 并行证据合并和主流程统一编号 |
| 恢复 | 已完成历史恢复；网页运行快照可重连 | 执行中步骤的持久化 checkpoint 和恢复策略 |
| 评测 | Query Rewrite 真实调用、离线检索、逐题核验 | 单 Agent / 工作流 / 多 Agent 的预算受控配对实验 |

当前网页重启会把运行中的任务标为 interrupted；SSE 重连和历史恢复不等于重启后继续执行某个 Worker。该差异应通过节点级持久化解决。

## 4. 最小可行结构

```mermaid
flowchart TD
    U["用户问题与会话"] --> H["Harness：预算、状态、取消、记录"]
    H --> R{"任务路由"}
    R -->|普通问答| S["现有 ResearchAgent"]
    R -->|跨论文比较| P["协调者：生成有界子任务"]
    P --> A["论文 A 检索 Worker"]
    P --> B["论文 B 检索 Worker"]
    A --> M["合并证据与统一引用"]
    B --> M
    M --> V["汇总与证据核验"]
    S --> F["提交回答与运行记录"]
    V -->|存在缺口且预算允许| P
    V -->|回答或明确不足| F
```

### 三类角色

1. **Coordinator**：理解本轮问题，选择单 Agent 或多 Agent；复杂比较时拆出有界的论文/问题任务。接收证据并组织最终回答。
2. **PaperWorker**：拥有独立上下文和受限工具循环，自主选择目录、正文检索或一次细化查询；返回证据与未解决项。第一版最多两个 Worker 并发。
3. **Verifier**：读取草稿中的结论与对应原文，检查证据支持、单位、条件和跨论文归属；输出具体缺口或删改建议。规则检查与模型核验分开记分。

多个角色可使用同一个 DeepSeek 模型，区别来自职责、上下文、状态和工具范围。Worker 自主决策检索步骤才属于 Agent；固定“每篇调用一次 search”的实现应作为工作流对照。

### 适合先实现的场景

问题：“比较 RAG 和 LoRA 分别训练哪些组件、冻结哪些组件，并说明原因。”

- 协调者生成 RAG 子任务和 LoRA 子任务；每项都包含训练组件、冻结组件、原因三个检查点。
- RAG Worker 仅检索绑定的 RAG 文档，LoRA Worker 仅检索绑定的 LoRA 文档。
- 合并时保持每个结论对应的文档、条件和 Chunk。
- 核验发现某个“冻结原因”没有依据时，只补查该项；预算不足时在最终回答中明确该项缺少依据。

简单的“LoRA 是什么”“这一段是什么意思”继续走现有路径。Query Rewrite 中残留的指代消解问题应在共享问题理解层修复，增加 Worker 数量不能自动解决。

## 5. Harness 的接口与职责

以下均为拟新增或拟抽取的接口。

| 组件 | 输入/输出契约 | 实现重点 |
|---|---|---|
| RunSpec | 原问题、独立问题、conversation/turn ID、文档与 index 绑定、模型/策略版本 | 在入口冻结，Worker 继承其子范围 |
| RunBudget | 剩余调用额度、预留 Token、工具与检索次数、deadline | 请求启动前原子预留，完成后按实际用量结算 |
| ProviderGateway | 现有 Provider 的 complete / stream_complete | 汇总改写、规划、Worker、核验、生成、重试的全部调用 |
| ToolGateway | 工具名、参数、Worker 身份、允许文档集合 | Schema、子范围、索引活动状态与结果来源校验 |
| ContextAssembler | 角色、任务、上下文预算、证据句柄 | 主流程给任务，Worker 接收相关背景，Verifier 接收待核验结论与证据 |
| EvidenceRegistry | 文档 ID、index_id、chunk_id、来源位置 | 合并去重；最终引用编号由协调者单点分配 |
| RunEvents | 角色、阶段、父子 span、状态、耗时、实际用量 | 持久化事件驱动 UI；失败不写成零用量或成功 |
| Runner / CheckpointAdapter | RunSpec 与可序列化阶段状态 | 单 Agent 适配现有实现；多 Agent 执行图负责节点恢复 |

生产 Harness 与测评 Harness 都通过相同的 Provider/Tool Gateway 获取记录。测评中可以回放固定模型或工具响应，真实执行中按相同 RunSpec 和预算计费统计。

### 预算起始值（设计值，需测评调整）

| 项目 | 第一版建议 |
|---|---:|
| 同时运行 Worker | 2 |
| 一次多 Agent 请求的 Worker 子任务 | 最多 2 个；更多论文分批或退回当前检索路径 |
| 任务级 LLM 请求上限 | 8，包含改写、规划、核验、生成和重试 |
| 缺口补查 | 最多 1 轮，且有剩余额度 |
| 最终证据预算 | 沿用 5 个主要片段与 7400 字符，对照时保持相同 |
| 任务超时 | 起始 120 秒，可配置 |

所有子 Agent 共用一份预算，启动调用前通过原子计数预留；最终生成需要提前保留额度。实际 Token 在响应后结算，失败且用量未知的请求继续占用保守预留，不能按零消耗继续无限启动。

完整历史仍在现有数据库中；角色上下文只携带本阶段所需的原始问题、任务、约束和来源句柄。模型摘要不能代替原始证据，也不能自行提升为已验证事实。

## 6. 对现有源码的具体接入

### 入口

保留 `ResearchChatService.ask()` 的会话范围校验、begin/complete/fail/cancel 流程。在创建当前 ResearchAgent 的位置接入 RuntimeHarness 和任务路由。

结果继续符合现有 `question / answer / messages / registered_sources / request_usage / retrieval_settings` 契约；附加 `run_trace / subtasks / budget_usage / checkpoint_ref` 等字段。

父会话只保存父流程完整的用户/助手及必要工具回合。Worker 内部消息保存在子任务记录中，保留其工具成对关系，避免把多个模型的原生协议消息混入同一父会话。

### 引用

Worker 返回 `(document_id, index_id, chunk_id)`、查询、证据文本/定位及缺口，引用编号由协调者统一分配。现有 GlobalCitationRegistry 复用于合并后的来源集合；最终仍经 ConversationStore.complete 的文档与索引约束提交。

共享的 ResearchAgent 实例包含可变 registry、sent_this_turn 和上下文，不能直接被多个线程同时调用。Worker 各自持有运行状态；证据合并和引用写入由单个协调者执行。

### 模型、检索与线程

每个并行 Worker 使用独立的 Provider 客户端和取消回调，沿用相同模型配置；API Key 留在现有请求内存路径中。父取消信号关闭所有子客户端并取消待执行任务。

BGE 与持久化索引由资源层共享，避免为每个 Worker 再加载模型。第一版对共享 Embedding 调用进行串行或批处理调度，再根据延迟测评决定并发策略。数据库写入统一汇总或使用独立短事务，不在线程间共享 SQLAlchemy Session。

### 界面

沿用 on_event / GenerationTask / 网页 SSE，增加任务与父子阶段信息，展示“检索论文 A”“检索论文 B”“核验跨论文结论”。Worker 的中间生成内容进入任务记录；最终回答由主流程展示与提交。

## 7. 框架与持久化选择

建议分两步：先抽出薄 Harness 并保持现有 ResearchAgent 可运行；到多 Agent 阶段，使用 **LangGraph 作为复杂路径的 Runner**，节点内部调用现有 Provider 与检索接口。这样可以采用成熟的图编排与 checkpoint 能力，同时保留已经验证的数据层和调用协议。

| 保留的部分 | 引入的部分 |
|---|---|
| 文档解析、分块、SQLite 文档目录、FAISS/BM25 | 多 Agent 调度图 |
| Provider 原生协议适配和流式取消 | 明确的节点状态与条件边 |
| 现有证据、引用和会话提交 | 持久化 checkpointer 与阶段恢复 |
| 模型与检索评测脚本 | 带运行指纹的多 Agent 实验入口 |

LangGraph checkpointer 作为执行图状态的唯一来源；原有 ConversationStore 继续作为用户会话与最终引用的来源。运行元数据只记录 `run_id / turn_id / graph_thread_id / policy_version / scope_fingerprint` 等关联信息，避免维护两套相互竞争的执行状态。

checkpoint 保存任务计划、完成的 Worker、证据句柄、缺口、剩余预算和模型/策略指纹；客户端、锁、Future、API Key 不进入状态。跨进程恢复使用持久化 checkpointer，内存 Saver 仅用于测试。

恢复时重新校验文档与 index 绑定。已完整保存的步骤可以复用；若远端模型已收到请求而本地还没有保存响应，恢复状态应记录为 unknown，再依照有界重试策略处理。这种情况下不能保证 API 调用恰好一次或绝不重复计费。

## 8. Evaluation Harness 的迁移与验收

当前 36 个 Query Rewrite 案例属于单阶段检索测评，只能继续作为组件回归。多 Agent 的主要验收应该使用现有 `benchmarks/multidoc_qa/questions.json` 的跨论文题，并增加主体切换、缺失指标、矛盾证据和中断恢复案例。

| 实验 | 目的 |
|---|---|
| A：现有单 Agent | 保留已实现路径的基线 |
| B：固定分论文检索工作流 | 测量拆分查询与并行本身的收益 |
| C：Coordinator + 自主 Workers | 测量自主选工具/细化检索的增量 |
| D：C + 证据核验与一次补查 | 测量核验和定向修复的收益 |

固定模型、论文/索引版本、案例、最终证据预算和答案规则。提供调用预算受控对照，同时报告每种策略的实际调用、Token 和 P50/P95 延迟；不要把更多上下文或更多请求的收益全部归因于多 Agent。

核心质量指标为目标论文证据覆盖、完整证据 Recall、逐结论证据支持、引用归属、缺失信息处理和答案正确性。引用数字有效、Verifier 自评通过、模型输出符合 JSON 都只能作为各自的组件指标。

可靠性检查包括：全局预算不超额、父取消传播、Worker 子范围受控、并行引用无冲突、工作目录和数据不串任务、索引变化后拒绝旧状态、节点失败后成功节点复用，以及状态不确定的调用按 unknown 记录。

开发集用于调整；冻结策略后另建预留案例验证。对仅有三篇开发论文及相关改写问题的结果采用描述性配对统计，不能解释为广泛泛化能力。

## 9. 实施顺序与交付物

| 阶段 | 拟交付 | 验收条件 |
|---|---|---|
| 1. Harness 抽取 | runtime/spec、budget、provider/tool gateway、trace；现有 Agent 适配 | 单 Agent 行为保持可回归，调用统计覆盖改写和补查 |
| 2. 最小协作路径 | 路由、协调者、两个 PaperWorker、统一证据输出 | 复杂比较能拆分并独立检索；普通问题走原路径 |
| 3. 持久化与核验 | LangGraph Runner、持久化 checkpoint、Verifier、一次缺口修复 | 可取消、可恢复、有全局额度、引用和索引不串 |
| 4. 配对实验 | A/B/C/D 实验、逐题成本和质量记录、Bad Case 报告 | 能指出协作在哪些任务有效、额外成本多少、何时退回单 Agent |

拟新增模块可采用 `src/agent/runtime/`、`src/agent/workers/`、`src/agent/multi_research.py`、`src/evaluation/multi_agent.py`。具体文件名在实现时按当前模块边界调整；这些路径现在是设计建议。

第一份可演示的成果应是：同一个问题能查看单 Agent 与跨论文协作的证据、子任务、阶段预算和完整执行记录；进程中断后复用完成步骤，并用相同案例证明协作的收益与成本。
