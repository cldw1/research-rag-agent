# 多文档科研问答与智能体系统（Research RAG Agent）

面向科研文献阅读与分析的多文档问答系统，集成混合检索、动态智能体协作、长期记忆与可追溯证据核验。

多文档科研问答与智能体系统（Research RAG Agent）提供 ScholarLens 科研工作台，支持 PDF、DOCX、Markdown 和 TXT 的解析、结构化分块及索引管理，帮助用户围绕单篇或多篇论文进行精读、方法比较、结论分析与证据追溯。

系统采用 BM25 + BGE/FAISS 混合检索，结合 RRF、Cross-Encoder 重排与 Anchor-First 组织证据，并按问题意图、复杂度和文献范围选择直接解释、单 Agent、逐篇取证工作流或多 Agent 协作。多轮问答通过本地语义记忆筛选相关历史，论文结论以重新检索的原文为依据，引用可定位至具体文档、Chunk 和真实页码或段落。

工程层使用 SQLAlchemy + SQLite 管理文档、会话及引用，本地保存原文与版本化索引，支持多模型适配、流式生成、历史恢复和 Markdown 导出。检索实验与问答实验的指标、口径和复现方式统一见下方评测结果。

[快速开始](#快速开始) · [使用指南](docs/user_guide.md) · [系统架构](docs/architecture.md) · [评测结果](#评测结果) · [QASPER 协议](docs/benchmark.md)

## 核心功能

| 模块 | 能力 |
|---|---|
| 文献管理 | 批量导入、标题与标签编辑、搜索筛选、批量索引、可恢复回收站及任务进度 |
| 文档解析 | PyMuPDF 文本提取、OOXML 结构解析；可选 Tesseract 或 Docling/RapidOCR 处理扫描文档 |
| 结构化分块 | Fixed、Recursive、Structure、Adaptive 与可选 HybridChunker，结合结构和 Embedding Token 预算 |
| 混合检索 | BM25 + BGE-small-en-v1.5 / BGE-M3 + FAISS，RRF 融合、可选 Cross-Encoder 重排与 Anchor-First 证据组织 |
| 检索配置 | 快速、均衡及高质量档位，独立选择 Embedding、重排模型和候选数；自动选择 CPU/CUDA，校验索引兼容性 |
| 查询改写 | 多轮追问的指代消解与省略补全；英文查询生成、约束校验及失败回退 |
| 多文献问答 | 所选文献或全库问答，不设篇数硬上限，按相关性与上下文预算选取证据并区分来源 |
| 科研 Agent | 原生 Python Tool Calling、11 种科研工具、按需工具选择、证据优先调度、动态预算、单/多 Agent 协作与引用核验 |
| 上下文与记忆 | 主题隔离、相关历史的语义召回与段落级压缩、来源索引记忆、多文献历史锚点及任务恢复 |
| 对话体验 | 同一会话调整文献范围、流式生成与停止、重新生成、历史恢复、重命名和 Markdown 导出 |
| 模型适配 | DeepSeek、OpenAI Responses、Claude、Gemini、百炼和自定义 OpenAI-compatible 服务 |
| 引用追踪 | 会话内稳定编号，关联文档、索引版本、Chunk 及原文位置；区分数学表达式与引用编号，校验本轮来源 |
| 原文阅读 | PDF 页面与可选文字层、引用高亮、侧栏放大阅读、选段提问与已保存分块查看 |
| 持久化 | SQLAlchemy + SQLite 保存文档、Chunk、任务、会话和引用；本地文件保存原文与版本化 FAISS 索引 |
| 数据维护 | 文件哈希去重、索引复用与重建、可恢复的文档移出、备份与恢复 |

生成模型与 Embedding 分开配置。API Key 使用密码输入框，用户输入默认只保存在当前会话或服务内存中。原始文档与索引保存在本地；生成时向所选供应商发送本轮问题、选中的历史与证据。

## 系统架构

```mermaid
flowchart TD
    UI["网页工作台 / Streamlit"] --> API["本地 API 与任务进度"]
    API --> INGEST["统一解析与结构化分块"]
    API --> CHAT["会话与生成任务服务"]
    INGEST --> INDEX["BGE 编码与版本化索引"]
    INDEX --> STORE["SQLite 与本地文件"]
    CHAT <--> STORE
    CHAT --> AGENT["意图路由与 Agent 调度"]
    CHAT <--> MEM["选择性记忆与上下文预算"]
    AGENT <--> MODEL["模型协议适配"]
    AGENT <--> TOOL["按需选择与执行 11 种科研工具"]
    TOOL --> RAG["混合检索与证据组织"]
    STORE --> RAG
    RAG --> CITE["引用注册与来源定位"]
    CITE --> CHAT
```

文档处理、存储、检索、模型协议和会话编排采用独立模块。完整数据流、版本关系与代码入口见 [系统架构](docs/architecture.md)。

### 检索与证据组织

1. 将查询限定在当前会话选择的文档及对应索引版本中。
2. BM25 与 Dense 分别召回；Dense 使用归一化 BGE 向量和 FAISS IndexFlatIP。
3. RRF 融合稀疏与稠密排名，按检索场景选择候选分配策略；可选 Cross-Encoder 重排。
4. Anchor-First 优先保留命中证据，再按预算扩展相邻段落；区分各篇论文的来源。
5. 为证据注册稳定引用，生成回答后保存本轮配置、消息和来源关系。

工作台将本地检索资源与生成模型独立配置，可按文献语言、质量和延迟需求选择检索档位。

| 档位 | Embedding | 重排模型 | 候选数 |
|---|---|---|---:|
| 快速 | BGE-small-en-v1.5 | 不启用 | — |
| 均衡 | BGE-M3 | MiniLM-L6-v2 | 20 |
| 高质量 | BGE-M3 | BGE-reranker-base | 40 |

新工作区默认使用高质量档位；已有工作区优先保留原索引兼容性。设备支持自动选择、CPU 或 CUDA；更换 Embedding 模型需要主动重建不兼容索引，调整重排策略和设备无需重新编码文档。

### Agent 与上下文

| 工具 | 输入 | 输出 |
|---|---|---|
| `get_paper_outline` | 会话范围 ID 或其中一篇文档 ID | 按文档区分的章节/页面标签与 Chunk 统计 |
| `search_research_paper` | 授权范围 ID、检索问题 | 证据文本、来源位置、排名与文档覆盖信息 |
| `get_document_profile` | 文档 ID | 标题、作者、格式、页数与章节信息 |
| `read_section` / `read_pages` | 文档 ID、章节或页码范围 | 指定范围的原文片段 |
| `expand_context` | 文档 ID、已返回的 Chunk ID、相邻范围 | 相邻原文片段 |
| `search_in_section` | 文档 ID、章节与检索问题 | 章节内混合检索证据 |
| `locate_formula` / `locate_table` | 文档 ID、公式编号或表格标识 | 定位到的原始公式或表格片段 |
| `search_multiple_documents` | 授权范围 ID、检索问题 | 2–5 篇文献的独立检索证据 |
| `search_conversation_history` | 授权范围 ID、历史问题 | 已保存对话的相关片段，非论文事实证据 |

Agent 负责调用模型、校验工具参数、执行工具并回传结果。交互式单 Agent 默认采用证据优先调度：按问题动态提供相关工具，优先执行能满足请求的正文检索，初始两次工具尝试，按证据缺口追加至最多四次；主循环最多五轮模型请求。工具结果与原始请求 ID 保持配对，并拦截重复调用。启发式覆盖检查用于调度，不能替代事实与引用核验。原有固定预算评测、多 Agent Worker 及确定性文献精读路径保留；可选证据补检和终局修复另行计算。自动模式根据问题意图与复杂度选择执行路径，保留手动指定 Agent 模式的选项。

| 问题类型 | 调度方式 |
|---|---|
| 通用概念、功能说明或歧义问题 | 直接解释或澄清，不检索论文 |
| 明确与科研无关的任务 | 本地提示应用范围，无需模型调用 |
| 论文事实问答 | 单 Agent 检索、回答与引用 |
| 常规跨论文比较 | 逐篇取证、综合回答和核查 |
| 复杂跨论文研究 | 规划、独立 Worker 取证、综合与核查 |

多 Agent 协作适用于同时选择 2–5 篇论文且模型支持工具调用的场景。科研记忆归档当前文献版本下最多 64 个不同研究问题，结合本地 Embedding 相似度、关键词及话题关系召回历史，将相关问答限定在最多 3 轮与 4,500 字节的历史预算内。历史工具结果不再重复发送，原始会话和引用仍完整保存。记忆只保存可验证的来源索引指针，不能替代本轮重新取得的原文证据。

生成上下文采用带封装余量的字节预算估算，Embedding 分块使用 BGE 的真实 tokenizer。根据检索范围动态调整重排候选预算，兼顾取证质量与延迟。生成后校验引用是否来自本轮已取得的原文，区分公式、示例编号和真正的引用；证据不足时允许有界补检或修复，多文献回答可保留已通过核验的原文回答单元，而不发布未经核验的修复文本。

实现及配置见 [多 Agent 协作](docs/multi_agent.md)、[科研记忆与运行控制](docs/research_memory_harness.md) 和 [使用指南](docs/user_guide.md)。

## 快速开始

本地验证环境：Windows、Python 3.13.9、CPU。

```powershell
git clone https://github.com/cldw1/research-rag-agent.git
cd research-rag-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe start.py
```

打开 [本地工作台](http://127.0.0.1:8000)。首次启动时文献库为空，不会自动导入示例论文，也不会提前加载检索模型。

1. 在首页点击导入论文，进入文献库选择文件并建立索引。
2. 在模型与检索设置中选择供应商、模型及 API Key。
3. 返回问答空间，展开文献选择器，选取一篇或多篇论文后确认。发送首个问题时才建立新会话。
4. 点击回答中的引用，查看原文高亮或选择段落继续追问。

已有文献、索引和历史会话会在同一数据目录中保留。如需全新的独立工作区，可指定一个尚未使用的数据目录：

```powershell
.\.venv\Scripts\python.exe start.py --data-dir data/clean_workspace --port 8001
```

更换端口可运行 `start.py --port 8001`；服务仅监听本机。无需 Node.js 或前端构建。Streamlit 保留文档高级解析与 QASPER / 章节检索入口：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

BGE 首次使用会下载到 `models/embedding_cache/`，有缓存后可离线处理与检索。文档建索引不需要生成模型 Key。默认数据目录为 `data/copilot_v2/`，可通过 `COPILOT_DATA_DIR` 配置。

扫描文档可选用 OCR；依赖、模型目录与语言配置见 [文档解析与分块](docs/user_guide.md#文档解析与分块)。备份、恢复和已有数据库兼容操作见 [数据管理与备份](docs/user_guide.md#数据管理与备份)。

### QASPER 数据准备

Streamlit 保留 QASPER 论文检索与指定 PDF 的章节检索入口。交互示例使用固定种子选择的 30 篇 Validation 论文，每篇一个问题；与 Test 评测产物分别保存。

```powershell
.\.venv\Scripts\python.exe scripts/prepare_validation_sample.py
.\.venv\Scripts\python.exe scripts/build_validation_faiss.py
```

生成文件保存在 `data/processed/`。上传自己的文档可直接使用文档工作台。

## 评测结果

### QASPER 证据级检索

使用官方 Test 数据建立 416 篇论文、17,474 个 Chunk 的索引；按固定规则纳入 400 篇论文的 1,216 道文本证据题。三种方法使用相同分块、问题与论文范围。

| 方法 | Hit@5 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| BM25 | 64.72% | 51.04% | 0.3908 | 0.3767 |
| Dense | 66.94% | 54.29% | 0.4279 | 0.4098 |
| Hybrid | 73.77% | 60.05% | 0.4723 | 0.4507 |

Hybrid 相对 Dense 的 Hit@5 提高 6.83 个百分点，论文级配对 bootstrap 95% 区间为 [4.42, 9.26] 个百分点。同一证据预算下，Anchor-First 将来源段落覆盖从 60.05% 提高至 64.37%。完整协议、指标和耗时见 [QASPER 评测](docs/benchmark.md)，原始汇总见 [结构化结果](results/qasper_test_summary.json)。

### 多轮科研问答

基于 20 篇论文的公开题集，选取 30 组四轮主对话，每个版本评测 120 轮，覆盖追问指代消解、跨论文比较和二次检索等场景。使用真实模型生成、独立模型调用评分，执行失败计为不正确。

| 指标 | 初始版本 | 上一版本 | 当前版本 |
|---|---:|---:|---:|
| 正确且有据的回答 | 87/120（72.50%） | 114/120（95.00%） | 120/120（100%） |
| 追问改写相关轮次正确率 | 36/46（78.26%） | 46/46（100%） | 46/46（100%） |
| 跨论文轮次正确率 | 9/12（75.00%） | 12/12（100%） | 12/12（100%） |
| 二次检索相关轮次正确率 | 14/24（58.33%） | 24/24（100%） | 24/24（100%） |
| 执行失败 | 24 | 6 | 0 |
| 已报告任务 Token | 1,189,059 | 869,828 | 540,030 |
| P50 响应时间 | — | 10.06 s | 6.52 s |
| P95 响应时间 | — | 17.40 s | 11.81 s |

与上一版本相比，同题正确率提高 5 个百分点，任务 Token 开销减少 37.92%，P50 和 P95 分别降低 35.22% 与 32.16%，未出现执行失败或无效引用。相较初始版本，正确率累计提高 27.50 个百分点，Token 减少 54.58%。结果反映检索、意图路由、上下文管理和引用核验等系统性优化，不是单一模块的消融收益。评分采用独立模型调用，尚待人工复核。

### Agent 工具调用专项评测

使用相同的三份合成数值方法文档、24 道任务、BGE-small-en-v1.5 与 DeepSeek Flash 配置，对比四种工具与调度策略。指标采用预设答案字面匹配及引用锚点核验；不同于上述多轮对话评测，不代表开放领域问答准确率。

| 指标 | 原版两工具 | 扩展固定预算 | 扩展动态预算 | 证据优先调度 |
|---|---:|---:|---:|---:|
| 回答及引用匹配 | 20/24（83.33%） | 24/24（100%） | 23/24（95.83%） | 24/24（100%） |
| 正文证据完整覆盖 | 18/19 | 19/19 | 18/19 | 19/19 |
| 多步任务匹配 | 4/5 | 5/5 | 4/5 | 5/5 |
| 模型请求次数 | 52 | 53 | 56 | 49 |
| API 实报总 Token | 109,915 | 136,722 | 162,884 | 115,575 |

证据优先调度在该固定题集保持全部答案及引用匹配，相较扩展固定预算与扩展动态预算分别减少 15.47% 和 29.04% 的总 Token，每次循环模型请求平均暴露 2.49 个工具定义；原版两工具总 Token 仍更低，但有四道未匹配任务。详见 [专项评测协议](docs/tool_loop_evaluation.md) 与 [结构化结果](docs/benchmark_results/tool_loop_evaluation_20261204.json)。

### 中文论文证据检索

在 R100 检索评测集的 100 道原始中文问题上，使用相同英文论文语料和固定的 Gold Chunk 标注，对比不同 Embedding 与重排方案。检索不使用标准答案或标注证据构造查询。

| 检索方案 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| 初始 BGE-small 混合重排 | 1% | 3% | 3% | 0.0145 |
| BGE-small 全局混合重排 | 9% | 19% | 33% | 0.1415 |
| BGE-M3 Dense | 27% | 57% | 72% | 0.4033 |
| BGE-M3 Hybrid | 11% | 39% | 58% | 0.2401 |
| BGE-M3 Hybrid + BGE-reranker-base | 22% | 70% | 84% | 0.4233 |

BGE-M3 Dense 和混合重排的本机 CPU 中位检索时间分别约为 0.07 秒和 5.43 秒。两者体现检索质量与延迟的取舍。

### 长对话与限定文献问答

在相同论文语料上补充长对话和指定文献范围的真实模型评测，评估历史回溯、跨论文归属、问题澄清与证据覆盖。

| 测评场景 | 正确且有据 | 任务 Token | 模型调用 | P50 响应时间 |
|---|---:|---:|---:|---:|
| 四轮主对话（30 组） | 120/120（100%） | 540,030 | 252 | 6.52 s |
| 16 轮长对话（6 组） | 90/96（93.75%） | 614,518 | 303 | 7.13 s |
| 限定文献问答（12 组） | 23/24（95.83%） | 147,108 | 71 | 8.88 s |

三项测评均无执行失败、无无效引用；长对话中的延迟回忆 6/6、跨论文归属 5/6、时间指代 1/6，限定文献的澄清请求 12/12。限定文献子集与主对话存在样本重叠，各场景分别统计，不合并为独立样本正确率。完整评测口径、分项结果和限制见 [多轮科研问答评测](docs/dialogue_evaluation.md) 与 [结构化评测数据](docs/benchmark_results/dialogue_evaluation_20261201.json)。

### 分块与多文献实验

| 对照 | 数据范围 | 结果 |
|---|---|---|
| 自适应 / 结构分块 | QASPER Validation，同一批 841 题 | Hybrid Hit@5 为 73.72% / 68.25%；Chunk 数为 11,956 / 17,588 |
| 全局 / 按论文分配证据 | 3 篇论文的跨文档开发题，10 道有 Gold 的问题 | 目标论文出现率 77.78% / 100%；完整证据 Recall 为 32.50% / 44.17% |
| Hybrid / Section-Aware | 指定 HMC PDF，7 道章节问题 | Hit@5 为 6/7 / 7/7；MRR@5 为 0.786 / 0.929 |

真实 PDF 评测集包含 10 篇论文、150 道候选题、205 处证据定位，按论文划分为 45 道开发题与 105 道预留测试题。开发集已完成 45 次 DeepSeek 回答及来源初审；参考标注与回答审核状态随结果保留，预留测试集未用于报告成绩。

多文献回答、证据顺序、补检和提示约束另有固定协议与逐题对照，包含改善与退步案例。数据划分、Token 用量、审核口径和结果解释统一见 [评测结果与复现](docs/evaluation.md)。

在独立的 60 道多文献开发题实验中，A/D 两组经 AI 审阅的完全正确率分别为 43.3% 和 70.0%，D 组已报告生成 Token 约为 A 组的 3.15 倍。该实验使用开发集，包含一条补充审阅，不等于人工审核或留出集表现，详见 [多 Agent 评测](docs/multi_agent_accuracy_60_final.md)。

## 数据存储

SQLite 保存文档、Chunk、任务、会话、消息与引用，本地文件系统保存原始文档、向量与 FAISS 索引。

网页任务与标题、标签保存在同一数据目录的 `workspace.sqlite3`，备份恢复会同时包含该文件。两种界面共享原有文档和会话，不需要重新上传或复制文献。

新工作区仅初始化空目录与数据库，不预置论文；已有工作区则恢复原文、索引和会话。新索引写入并通过校验后，再事务性切换活动版本。会话支持在连续问答中调整论文范围，历史引用保持原始索引版本；同一篇文档重建索引后通过新会话使用新版本。数据维护命令见 [使用指南](docs/user_guide.md#数据管理与备份)。

## 功能截图

### 科研问答工作台

![ScholarLens 科研问答首页](docs/images/scholarlens-home.png)

<details>
<summary>展开查看文献管理、多文档问答与原文证据定位</summary>

![文献库与索引管理](docs/images/scholarlens-library.png)

![多文档问答与数字引用](docs/images/scholarlens-dialogue.png)

![引用定位与原文高亮](docs/images/scholarlens-evidence.png)

截图来自当前 ScholarLens 实际运行界面，使用独立离线演示文档与固定应答，展示界面和引用交互，不作为模型质量测评。

</details>

## 测试与复现

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/check_github_safety.py
.\.venv\Scripts\python.exe scripts/run_qasper_benchmark.py --split test --threads 8
```

自动化测试使用固定样本与 Mock，覆盖文档解析、分块、存储、检索融合、Agent Loop、工具消息配对、引用和会话恢复。有本地冻结数据或模型缓存的集成检查按条件运行。本轮本地完整回归通过 758 项测试。

检索配置、自动路由和选择性记忆另有离线功能验证：固定跨文献问答样例的完整 Agent 路径与逐篇取证工作流分别使用 7 次和 2 次模型调用；构造的 16 轮历史样例经相关性选择后保留 3 轮，历史序列化字节数由 16,011 降至 416。上述结果仅验证调度和压缩行为，不代表真实模型准确率或实际计费 Token 降幅。

[完整流程检查](scripts/acceptance_workflow.py) 验证四种文档入库、跨进程历史恢复、引用导出、备份和索引失效；默认使用固定响应，显式添加 `--live` 才调用生成模型。复现各组检索和回答实验的命令见 [评测文档](docs/evaluation.md)。

## 项目结构

```text
app.py                    # QASPER 与 PDF 检索入口
start.py                  # 一键打开网页工作台
web/                      # 本地 API、任务进度、原文阅读与静态网页
pages/                    # 文档工作台、科研对话
src/
├── ingestion/            # 统一文档结构、解析与分块
├── storage/              # SQLAlchemy 持久化与文件管理
├── retrieval/            # BM25、FAISS、融合与多文档检索
├── generation/           # 证据上下文、回答规则与引用
├── agent/                # Agent Loop、工具与上下文预算
├── llm/                  # 模型供应商协议适配
└── evaluation/           # 评测指标、证据对齐与结果审核
benchmarks/               # 固定问题、Gold 与实验协议
results/                  # 公开指标、逐题记录与统计汇总
scripts/                  # 数据准备、评测与维护命令
tests/                    # 单元测试和集成检查
docs/                     # 使用指南、架构与评测说明
```

