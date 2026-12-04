# 系统架构

多文档科研问答与智能体系统（Research RAG Agent）提供 ScholarLens 网页工作台与 Streamlit 文档/实验入口，共用文档目录、版本化索引、会话服务和模型适配层。网页使用原生 HTML/CSS/JavaScript，Starlette API 与 Uvicorn 在本机运行，无需前端构建。

## 模块职责

| 模块 | 入口 | 职责 |
|---|---|---|
| 网页工作台 | [启动入口](../start.py)、[网页](../web/static/index.html) | 文献管理、会话、原文阅读与模型设置 |
| 本地 API | [路由](../web/app.py)、[适配服务](../web/workspace.py) | 请求校验、后台任务、范围校验与领域服务复用 |
| 原文阅读 | [DocumentReader](../web/reader.py) | 校验原文件、真实 PDF 页面、文字层与引用位置 |
| 网页存储 | [WorkspaceStore](../web/store.py) | 独立任务记录、标题和标签，不复制文档/会话主表 |
| 文档交互 | [文档工作台](../pages/1_document_workbench.py) | 上传、文档列表、解析预览、分块和索引管理 |
| 对话交互 | [科研对话](../pages/2_research_chat.py) | 会话、模型配置、生成状态和引用展示 |
| 统一解析 | [UnifiedDocumentParser](../src/ingestion/parsers.py) | 文件检查、结构块、来源与解析提示 |
| 分块 | [StructuredChunker](../src/ingestion/structured_chunker.py) | 结构和 Token 预算、短段合并、原文跨度 |
| 文档存储 | [LocalDocumentStore](../src/storage/document_store.py) | 去重、版本、任务、索引发布与恢复 |
| 对话存储 | [ConversationStore](../src/storage/conversations.py) | 会话范围、回合状态、消息和引用事务 |
| 聊天服务 | [ResearchChatService](../src/chat_service.py) | 范围校验、按意图调度、组织上下文、提交结果与状态 |
| 意图路由 | [Intent Router](../src/agent/intent_router.py) | 通用解释、澄清、单 Agent、逐篇工作流和复杂协作选择 |
| Agent | [ResearchAgent](../src/agent/research_agent.py) | 模型请求、工具执行、停止条件和引用注册 |
| 多 Agent | [MultiResearchAgent](../src/agent/multi_research.py) | 规划、文献 Worker、综合与证据核验 |
| 上下文 | [SlidingWindow](../src/agent/context_window.py)、[AdaptiveResearchMemory](../src/agent/adaptive_memory.py) | 本地语义筛选、来源指针、主题隔离、输入预算与工具配对 |
| 检索资源 | [RetrievalProfile](../src/retrieval/profiles.py) | 模型档位、Embedding/重排配置、设备与索引兼容性 |
| 检索 | [StructuredDocumentRetriever](../src/retrieval/structured_retriever.py) | BM25、BGE/FAISS 和 RRF |
| 证据组织 | [ResearchRAGPipeline](../src/generation/rag_pipeline.py) | Anchor-First、章节邻居、证据预算与来源 |
| 模型适配 | [Provider 工厂](../src/llm/factory.py) | 标准消息与原生协议转换、工具和流式事件 |
| 评测 | [QASPER 协议](../src/evaluation/qasper_benchmark.py) | Gold 段落对齐、检索指标和统计区间 |

## 文档数据流

网页导入和批量索引在有界线程池中执行，状态先写入 `workspace.sqlite3`，解析和索引仍通过原有 `LocalDocumentStore` 执行。SSE 发送当前服务中的进度快照；重启后未完成任务标记失败，付费请求不自动重放。

检索器使用按文档集合、活动索引版本、证据顺序、Embedding 型号和设备区分的有界缓存，每次使用仍检查活动版本。文档重建或移出后，旧缓存不能绕过范围校验。重排策略属于本轮检索会话，不修改持久化向量。英文语料可以通过提问改写获得独立的 BM25 英文查询；查询与翻译的匹配关系只保存在本轮 RetrievalSession，缓存检索器不保存对话状态。离线检索实验仍使用各自固定的查询协议。

```mermaid
flowchart TD
    UP["文件内容与格式检查"] --> HASH["哈希身份与处理任务"]
    HASH --> REUSE{"已有匹配版本？"}
    REUSE -->|是| OLD["复用结构或索引"]
    REUSE -->|否| PARSE["结构化文档与来源"]
    PARSE --> CHUNK["结构分块与预算校验"]
    CHUNK --> EMB["BGE 编码与 FAISS"]
    EMB --> FILES["新版本文件与校验清单"]
    FILES --> SQL["事务保存并切活动指针"]
    OLD --> READY["可检索文档"]
    SQL --> READY
```

解析统一输出 StructuredDocument 与 DocumentBlock。PDF 使用真实页码和 bbox，DOCX 使用段落，MD/TXT 使用段落或行号；Chunk 保存原结构块和字符范围，多段合并保留全部来源 span。

正式索引用 BGE tokenizer 检查输入，默认 adaptive 为 480 Token、1200 字符、0 overlap。同页、同章节短段可合并；长段优先寻找段落、句末和空白边界。表格、公式、代码独立处理，超额拆分时标记 `atomic_split_required`。

SQLite 保存业务记录和 Chunk，原文件、向量与 FAISS 文件按不可变版本保存。文件落盘并校验后激活索引，恢复时核对模型身份、数量、哈希及有序映射。文档移出采用软删除，保留历史版本用于恢复和引用追溯。

## 问答数据流

网页工作台在自动模式下先经过 [意图路由](../src/agent/intent_router.py)。明确的通用概念解释不调用文献检索；缺少对象、比较标准或比较所需文献时返回澄清提示。明确与科研无关的日常任务返回本地范围提示，无需生成模型。普通论文问答交给单 Agent，常规跨文献比较由逐篇取证工作流执行，复杂比较才启动独立 Worker 与核验阶段。路由本身不会额外调用生成模型，手动选择 Agent 模式仍可用。

论文问答结合 [选择性记忆](../src/agent/adaptive_memory.py) 与 [Query Rewrite](../src/retrieval/query_rewrite.py) 准备独立检索问题。记忆归档当前文献版本下至多 64 个不同研究问题，结合本地语义、关键词与最近话题选取至多 3 轮相关问答，在 4,500 字节预算内以完整问题、回答段落构成提示。旧工具结果、原文和供应商签名不再作为历史重复发送；历史回答仅用于理解指代，不能成为事实证据。独立问题不自动继承无关话题，显式话题重置和范围变化会隔离过期记忆。

原始用户消息保持不变；独立检索问题通过参考数据提供给工具调用模型，并用于普通 RAG、需要预取证据的原生供应商及条件补充检索。若模型直接复用原始问题调用搜索，执行器改用已校验的独立问题；模型生成的其他具体子问题保留。改写不能更改会话绑定的文档集合。

```mermaid
sequenceDiagram
    participant UI as 科研对话
    participant S as 聊天服务与存储
    participant A as Agent
    participant M as 模型适配
    participant R as 检索工具
    UI->>S: 会话、问题和请求 ID
    S->>S: 校验范围，读取完成历史
    S->>S: 意图路由、选择性历史记忆
    S->>A: 检索问题、相关历史与引用表
    loop 按停止条件循环
        A->>A: 选择完整历史回合
        A->>M: 消息与工具定义
        M-->>A: 工具请求或回答
        alt 工具请求
            A->>A: 按需选择工具、校验参数与证据预算
            A->>R: 优先执行所需文档阅读或检索工具
            R-->>A: 证据与来源
            A->>A: 注册引用，追加配对消息
        else 最终回答
            A->>A: 检查回合并结束
        end
    end
    A-->>S: 回答、消息、引用与用量
    S->>S: 校验并事务提交
    S-->>UI: 已保存回答与来源
```

工具 Schema 描述名称和参数，Python 执行器负责白名单、范围与次数限制。正文工具复用 Pipeline 的 `prepare` 获取证据，生成由外层 Agent 发起。失败回合保留状态，后续只重放已完成历史。

交互式单 Agent 默认使用 [证据优先调度](../src/agent/tool_scheduling.py)，从 11 种本地科研工具中按需提供相关定义，初始两次调用预算，在已请求证据线索缺失时有界追加至四次。批量调用按证据价值调整执行顺序，发给模型的结果仍按原始请求 ID 配对；引用与文档范围校验独立于调度。多 Agent Worker 和显式冻结的评测路径保持原有配置。专项实验见 [工具调用评测](tool_loop_evaluation.md)。

## 版本与会话

| 身份 | 用途 |
|---|---|
| document_id | 按原始内容哈希去重 |
| document_version | 区分解析结果和配置 |
| 分块 index_version | 区分分块配置、分块器和 tokenizer |
| 数据库 index_id | 绑定 Chunk 与 EmbeddingProfile 的保存版本 |
| conversation_id | 绑定文档集合及各自索引，隔离历史和引用 |
| request_id / turn_id | 幂等请求与回合状态 |
| tool_call_id | 工具请求与结果配对 |

完整历史保存在数据库，模型请求只选择适合当前任务与预算的历史视图。来源记忆保存文档、索引版本、Chunk、引用编号与原文哈希，不复制原文或助手生成的事实。切换模型后保留原始协议记录；索引变化后历史仍指向原来源，当前版本使用新会话。本轮引用需要重新取得相应原文依据。

### 多文档范围与检索

`conversation_documents` 保存会话当前所选文献及各自索引，按选择顺序排列，不设篇数硬上限。空闲时可事务性调整下一轮范围；已保存回答、引用及来源快照不变。原单文档字段保留为首篇绑定，以兼容已有数据。v2 库可继续单文档使用；显式备份升级到 v3 时新增关联表并回填旧会话。

[MultiDocumentRetriever](../src/retrieval/multi_document_retriever.py) 加载所选文档已保存的向量，在内存中组合 FAISS，并在所选 Chunk 集合上统一建立 BM25。组合过程不重新编码文档。一次全范围查询编码一次问题，以全范围分支名次计算 RRF；每篇每路最多保留 50 个候选，再按文档轮询选取结果，防止一篇占满前列。单文档继续使用原检索路径。

工具可传入会话范围 ID 搜索全部所选文档，也可传入其中一篇的文档 ID。其他文档被执行器拒绝。工具结果提供文档 ID 与文件名对应关系，引用保留真实文档 ID、Chunk 和索引身份。

邻段扩展按文档、章节和段落共同定位，避免不同论文相同段落编号串联。现有字符预算仍选择完整 Chunk；若某篇没有片段进入工具证据，结果和页面给出覆盖提示，来源覆盖不作为答案正确性判断。

聊天服务核对完整的文档—索引映射；开始回合、读取工具数据和提交结果时检查范围与版本。任一绑定文档移出或索引失效后，旧检索器不能继续使用；同一文献重新索引后的问答需新建会话。新增引用按当前范围校验，历史引用按不可变来源快照校验，编号在同一会话跨文档稳定分配。

输入预算预留输出与安全余量。生成输入使用序列化字节加封装余量估算，Embedding 使用实际 tokenizer，两类计数分别记录。流式片段由 GenerationTask 展示，完整回合提交后成为持久化结果。

## 运行记录与验证

结果记录意图路由、检索配置、工具轨迹、请求用量、窗口选择、记忆视图压缩统计、无效引用与截断状态。文献及工具结果作为参考数据，执行权限由固定白名单与范围校验约束；Key 不写入持久化配置。

功能测试使用固定样例与 Mock，检索质量通过 [QASPER 评测](benchmark.md) 和 [章节实验](experiments.md) 报告。调用在线模型时，选中的问题、历史和证据会发送到所选服务。
