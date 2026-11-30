# 系统架构

Research RAG Agent 提供独立网页工作台与 Streamlit 文档/实验入口，共用文档目录、版本化索引、会话服务和模型适配层。网页使用原生 HTML/CSS/JavaScript，Starlette API 与 Uvicorn 在本机运行，无需前端构建。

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
| 聊天服务 | [ResearchChatService](../src/chat_service.py) | 组织历史、运行 Agent、提交结果与状态 |
| Agent | [ResearchAgent](../src/agent/research_agent.py) | 模型请求、工具执行、停止条件和引用注册 |
| 上下文 | [SlidingWindow](../src/agent/context_window.py) | 输入预算、完整回合选择和工具配对 |
| 检索 | [StructuredDocumentRetriever](../src/retrieval/structured_retriever.py) | BM25、BGE/FAISS 和 RRF |
| 证据组织 | [ResearchRAGPipeline](../src/generation/rag_pipeline.py) | Anchor-First、章节邻居、证据预算与来源 |
| 模型适配 | [Provider 工厂](../src/llm/factory.py) | 标准消息与原生协议转换、工具和流式事件 |
| 评测 | [QASPER 协议](../src/evaluation/qasper_benchmark.py) | Gold 段落对齐、检索指标和统计区间 |

## 文档数据流

网页导入和批量索引在有界线程池中执行，状态先写入 `workspace.sqlite3`，解析和索引仍通过原有 `LocalDocumentStore` 执行。SSE 发送当前服务中的进度快照；重启后未完成任务标记失败，付费请求不自动重放。

检索器使用按“文档集合 + 活动索引版本 + 证据顺序”区分的有界缓存，每次使用仍检查活动版本。文档重建或移出后，旧缓存不能绕过范围校验。对话的提问改写会在英文语料上生成单独的 BM25 英文查询；Dense 保留独立检索问题。查询与翻译的匹配关系只保存在本轮 RetrievalSession，缓存检索器不保存对话状态。离线检索实验仍使用各自固定的查询协议。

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

对话先通过 [Query Rewrite](../src/retrieval/query_rewrite.py) 准备检索问题，再进入 Agent Loop。检测到指代、省略或连续追问时，最多读取最近三个完整回合的用户问题与最终回答；不传入旧工具结果、原文证据或供应商签名。独立英文问题直接检索；中文问题在抽样判断为英文语料时，同时生成英文词法查询。回答历史仅用于识别指代对象，不能成为事实证据。具体开关、校验和示例见 [提问改写](query_rewrite.md)。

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
    S->>A: 问题、历史与引用表
    loop 按停止条件循环
        A->>A: 选择完整历史回合
        A->>M: 消息与工具定义
        M-->>A: 工具请求或回答
        alt 工具请求
            A->>A: 校验参数、范围与预算
            A->>R: 执行目录或正文检索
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

完整历史保存在数据库，模型请求只选择适合当前预算的完整回合。切换模型后以问题/回答文本重放历史，保留原始协议记录；索引变化后，历史仍指向原来源，当前版本使用新会话。

### 多文档范围与检索

`conversation_documents` 将一个会话关联到所选文献及各自索引，按选择顺序保存，不设篇数硬上限。原单文档字段保留为首篇绑定，以兼容已有数据。v2 库可继续单文档使用；显式备份升级到 v3 时新增关联表并回填旧会话，原消息、引用和索引保持原值。

[MultiDocumentRetriever](../src/retrieval/multi_document_retriever.py) 加载所选文档已保存的向量，在内存中组合 FAISS，并在所选 Chunk 集合上统一建立 BM25。组合过程不重新编码文档。一次全范围查询编码一次问题，以全范围分支名次计算 RRF；每篇每路最多保留 50 个候选，再按文档轮询选取结果，防止一篇占满前列。单文档继续使用原检索路径。

工具可传入会话范围 ID 搜索全部所选文档，也可传入其中一篇的文档 ID。其他文档被执行器拒绝。工具结果提供文档 ID 与文件名对应关系，引用保留真实文档 ID、Chunk 和索引身份。

邻段扩展按文档、章节和段落共同定位，避免不同论文相同段落编号串联。现有字符预算仍选择完整 Chunk；若某篇没有片段进入工具证据，结果和页面给出覆盖提示，来源覆盖不作为答案正确性判断。

聊天服务核对完整的文档—索引映射；读取工具数据与提交结果时也检查版本状态。任一绑定文档移出或索引失效后，旧检索器不能继续使用；重新索引后的问答需新建会话。引用提交按每篇绑定索引校验，编号在同一会话跨文档稳定分配。

输入预算预留输出与安全余量。生成输入使用序列化字节加封装余量估算，Embedding 使用实际 tokenizer，两类计数分别记录。流式片段由 GenerationTask 展示，完整回合提交后成为持久化结果。

## 运行记录与验证

结果记录工具轨迹、请求用量、窗口选择、无效引用与截断状态。文献及工具结果作为参考数据，执行权限由固定白名单与范围校验约束；Key 不写入持久化配置。

功能测试使用固定样例与 Mock，检索质量通过 [QASPER 评测](benchmark.md) 和 [章节实验](experiments.md) 报告。调用在线模型时，选中的问题、历史和证据会发送到所选服务。
