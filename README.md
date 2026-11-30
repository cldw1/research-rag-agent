# Research RAG Agent

**面向科研文献的可追溯问答助手：多格式文档、混合检索、工具调用与持久化会话。**

Research RAG Agent 是面向科研文献的智能助手，支持 PDF、DOCX、Markdown 和 TXT 解析、结构化分块与持久化索引，帮助用户围绕单篇或多篇论文进行多轮问答、方法比较和结论分析。

系统采用 BM25 + BGE/FAISS 混合检索，通过 RRF 融合排名、Anchor-First 组织证据，并按论文分配多文档候选。原生 Python Agent 通过工具调用查询目录和检索正文，回答关联文档、Chunk 及真实页码或段落位置。

工程层使用 SQLAlchemy + SQLite 保存文档、会话和引用，本地保存原文与版本化索引，按预算管理历史回合，支持多模型适配、流式生成、历史恢复及 Markdown 导出。

在 QASPER Test 的 1,216 道证据检索题上，Hybrid Hit@5 达到 **73.77%**，较 Dense 提高 **6.83 个百分点**。仓库提供评测协议、逐题结果和复现脚本。

**2026-11-30 最新评测：** 在 30 组四轮主对话（每个对照臂共 120 轮）中，AI 评分正确且有据的回答达到 **95.00%（114/120）**，较原版本 72.50% 提升 22.50 个百分点；同题已报告生成 Token 降低 **26.85%**。R100 检索采用 BGE-M3 与重排后，Recall@10 达到 **84%**。详见 [最新评测报告](docs/reference_alignment_20261130.md)。当前代码包含测评后的局部修复，未将其纳入已公布成绩；人工复核尚待完成。

[快速开始](#快速开始) · [使用指南](docs/user_guide.md) · [系统架构](docs/architecture.md) · [评测结果](docs/evaluation.md) · [QASPER 协议](docs/benchmark.md)

## 核心功能

| 模块 | 能力 |
|---|---|
| 文献管理 | 批量导入、标题与标签编辑、搜索筛选、批量索引、可恢复回收站及任务进度 |
| 文档解析 | PyMuPDF 文本提取、OOXML 结构解析；可选 Tesseract 或 Docling/RapidOCR 处理扫描文档 |
| 结构化分块 | Fixed、Recursive、Structure、Adaptive 与可选 HybridChunker，结合结构和 Embedding Token 预算 |
| 混合检索 | BM25 + BGE-small-en-v1.5 / BGE-M3 + FAISS，RRF 融合、可选 Cross-Encoder 重排与 Anchor-First 证据组织 |
| 提问改写 | 多轮追问指代与省略补全、英文论文 BM25 查询翻译、约束校验与失败回退，保留原始问题及改写记录 |
| 多文献问答 | 所选文献或全库问答，不设篇数硬上限，按相关性与上下文预算选取证据并区分来源 |
| 科研 Agent | 原生 Python Tool Calling，目录查询与正文检索，工具参数、文档范围和执行预算校验 |
| 上下文管理 | 按输入预算选择完整历史回合，保留工具调用及返回消息的配对关系 |
| 对话体验 | 流式生成、停止、重新生成、历史恢复、重命名、Markdown 导出 |
| 模型适配 | DeepSeek、OpenAI Responses、Claude、Gemini、百炼和自定义 OpenAI-compatible 服务 |
| 引用追踪 | 会话内稳定编号，关联具体文档、索引版本、Chunk、PDF 页码或段落/行号 |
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
    CHAT --> AGENT["Agent Loop 与上下文预算"]
    AGENT <--> MODEL["模型协议适配"]
    AGENT <--> TOOL["目录查询与正文检索"]
    TOOL --> RAG["混合检索与证据组织"]
    STORE --> RAG
    RAG --> CITE["引用注册与来源定位"]
    CITE --> CHAT
```

文档处理、存储、检索、模型协议和会话编排采用独立模块。完整数据流、版本关系与代码入口见 [系统架构](docs/architecture.md)。

### 检索与证据组织

1. 将查询限定在当前会话选择的文档及对应索引版本中。
2. BM25 与 Dense 分别召回；Dense 使用归一化 BGE 向量和 FAISS IndexFlatIP。
3. 等权 RRF 融合排名，默认常数为 60。
4. 多文档检索按论文分配候选；Anchor-First 优先保留命中证据，再按预算扩展相邻段落。
5. 为证据注册稳定引用，生成回答后保存本轮配置、消息和来源关系。

### Agent 与上下文

| 工具 | 输入 | 输出 |
|---|---|---|
| `get_paper_outline` | 会话范围 ID 或其中一篇文档 ID | 按文档区分的章节/页面标签与 Chunk 统计 |
| `search_research_paper` | 会话范围、检索问题及可选文档 ID | 证据文本、来源位置、排名与文档覆盖信息 |

Agent 负责调用模型、校验工具参数、执行工具并回传结果。单轮问答最多进行五轮模型请求和两次工具尝试；可选证据补检最多增加一次生成请求。每次请求前按预算选择完整历史回合，避免拆散工具请求与返回消息。生成上下文采用带封装余量的预算估算，Embedding 分块使用 BGE 的真实 tokenizer。

多文档证据顺序、证据不足时补检一次、强调来源与实验条件均可在界面选择；默认使用 RRF，后两项默认关闭。配置、作用范围和成本见 [使用指南](docs/user_guide.md)。

## 快速开始

本地验证环境：Windows、Python 3.13.9、CPU。

```powershell
git clone https://github.com/cldw1/research-rag-agent.git
cd research-rag-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe start.py
```

打开 [本地工作台](http://127.0.0.1:8000)：

1. 进入 **论文库**，拖入或批量选择文件；原文与解析结果在后台保存。
2. 编辑标题与标签，按类型和状态筛选，选择文献并建立检索索引。
3. 点击 **模型与检索设置**，选择供应商，填写模型名、API Key 和参数。
4. 勾选已索引文献，点击 **所选文献问答**；也可点击 **全库问答** 使用当前全部已索引文献。
5. 点击回答引用，在右侧查看原文与实际匹配的高亮；也可选中文字后提问。

更换端口可运行 `start.py --port 8001`；服务仅监听本机。无需 Node.js 或前端构建。Streamlit 保留文档高级解析与 QASPER / 章节检索入口：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

BGE 首次使用会下载到 `models/embedding_cache/`，有缓存后可离线处理与检索。文档建索引不需要生成模型 Key。默认数据目录为 `data/copilot_v2/`，可通过 `COPILOT_DATA_DIR` 配置。

扫描文档可选用 OCR；依赖、模型目录与语言配置见 [文档解析与分块](docs/user_guide.md#文档解析与分块)。备份、恢复和已有数据库兼容操作见 [数据管理与备份](docs/user_guide.md#数据管理与备份)。

### QASPER 数据准备

首页保留 QASPER 论文检索与指定 PDF 的章节检索入口。交互示例使用固定种子选择的 30 篇 Validation 论文，每篇一个问题；与 Test 评测产物分别保存。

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
| Hybrid | **73.77%** | **60.05%** | **0.4723** | **0.4507** |

Hybrid 相对 Dense 的 Hit@5 提高 **6.83 个百分点**，论文级配对 bootstrap 95% 区间为 **[4.42, 9.26] 个百分点**。同一证据预算下，Anchor-First 将来源段落覆盖从 60.05% 提高至 64.37%。完整协议、指标和耗时见 [QASPER 评测](docs/benchmark.md)，原始汇总见 [结构化结果](results/qasper_test_summary.json)。

### 分块与多文献实验

| 对照 | 数据范围 | 结果 |
|---|---|---|
| 自适应 / 结构分块 | QASPER Validation，同一批 841 题 | Hybrid Hit@5 为 73.72% / 68.25%；Chunk 数为 11,956 / 17,588 |
| 全局 / 按论文分配证据 | 3 篇论文的跨文档开发题，10 道有 Gold 的问题 | 目标论文出现率 77.78% / 100%；完整证据 Recall 为 32.50% / 44.17% |
| Hybrid / Section-Aware | 指定 HMC PDF，7 道章节问题 | Hit@5 为 6/7 / 7/7；MRR@5 为 0.786 / 0.929 |

真实 PDF 评测集包含 **10 篇论文、150 道候选题、205 处证据定位**，按论文划分为 45 道开发题与 105 道预留测试题。开发集已完成 45 次 DeepSeek 回答及来源初审；参考标注与回答审核状态随结果保留，预留测试集未用于报告成绩。

多文献回答、证据顺序、补检和提示约束另有固定协议与逐题对照，包含改善与退步案例。数据划分、Token 用量、审核口径和结果解释统一见 [评测结果与复现](docs/evaluation.md)。

## 数据存储

SQLite 保存文档、Chunk、任务、会话、消息与引用，本地文件系统保存原始文档、向量与 FAISS 索引。

网页任务与标题、标签保存在同一数据目录的 `workspace.sqlite3`，备份恢复会同时包含该文件。两种界面共享原有文档和会话，不需要重新上传或复制文献。

新索引写入并通过校验后，再事务性切换活动版本。重启后复用已保存的解析和索引；会话与引用绑定具体版本，文档重建后通过新会话使用新索引。数据维护命令见 [使用指南](docs/user_guide.md#数据管理与备份)。

## 功能截图

<details>
<summary>展开查看问答、工具调用与引用展示</summary>

![QASPER 论文选择与问答](docs/images/main.png)
![PDF Hybrid 问答](docs/images/pdf-qa.png)
![章节感知问答](docs/images/section-aware.png)
![HMC Hybrid 问答](docs/images/hmc-hybrid-qa.png)
![Agent 工具调用记录](docs/images/agent-tools.png)
![引用与原文定位](docs/images/citations.png)

</details>

## 测试与复现

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/check_github_safety.py
.\.venv\Scripts\python.exe scripts/run_qasper_benchmark.py --split test --threads 8
```

自动化测试使用固定样本与 Mock，覆盖文档解析、分块、存储、检索融合、Agent Loop、工具消息配对、引用和会话恢复。有本地冻结数据或模型缓存的集成检查按条件运行。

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

第三方代码来源与授权说明见 [代码致谢](THIRD_PARTY_NOTICES.md)。


## Multi-agent research collaboration

The Web workspace and Streamlit research chat now offer auto, single and multi-agent modes. Cross-paper comparison uses a coordinator, independently scoped paper workers, global citations and bounded evidence verification. See [implementation and usage](docs/multi_agent.md).

Run the paid live smoke comparison with `.venv\Scripts\python.exe scripts/evaluate_multi_agent.py --live --demo`. Offline tests use scripted model responses. The original 48 outcomes and corrected A rerun are complete. See the [validated comparison and budget caveats](docs/multi_agent_validated_comparison.md).


### Research memory and durable harness

Structured evidence-backed memory, bounded role context projection, one scoped evidence-gap retrieval, explicit cross-process checkpoint resume, and the A/B/C/D evaluation/replay harness are now connected to the existing service. Memory and resume controls are available in both interfaces. See [implementation, limits, and commands](docs/research_memory_harness.md).

Current related full regression checks: 323 passed in the restored local environment, including previously skipped Streamlit startup checks. Corrected A and the original B/C/D are audited across matching questions, models and indexes. Raw evidence recall is 56.7% / 39.2% / 39.2% / 49.2%; semantic correctness awaits human review. Four A inputs exceeded the declared chunk cap; offline first-five trimming preserves recall, and future controlled runs enforce the cap. See [validated comparison and limitations](docs/multi_agent_validated_comparison.md).

Worker searches now prioritize their assigned subquestion, and final evidence uses query-aware whole-chunk selection. A post-hoc local replay of the existing 12-case development cache (10 gold-eligible) raises retrieval recall from 49.2% to 69.2%, with zero generation calls and the same evidence budget. This is not a new live answer score. See [changes, offline ablations and bounded live follow-up](docs/multi_agent_evidence_optimization.md).

The four-case A/C/D live follow-up is complete. The subsequent 60-question development run has completed all 120 A/D answer reviews: 119 original API judgments plus one explicitly attributed AI source supplement for a truncated review. Provisional AI full-correct rates are 43.3%/70.0%; the 59-pair API-only comparison is 44.1%/71.2%. D uses about 3.15 times the reported generation tokens. Reserved test papers remain untouched and human accuracy stays unmeasured. See the [final 60-question report, provenance and limits](docs/multi_agent_accuracy_60_final.md).


### 回答质量、重排序与长对话评测

网页和 Streamlit 科研对话已接入多 Agent 逐项核验、问题完整性检查及有依据的部分回答；Cross-Encoder 可在模型设置中开启，使用固定版本的本地缓存，不可用时明确回退。新增实际拒答审计、同证据 Token 对照和 16 轮对话记忆实验，均默认只准备数据。远程模型验收当前因连接错误未取得有效响应，未报告新的正确率或 Token 改善成绩。实现、评测命令与已知边界见 [前六项迁移说明](docs/quality_upgrade.md)。
