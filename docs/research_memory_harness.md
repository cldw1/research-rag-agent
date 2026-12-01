# 科研记忆、定向补证、测评与断点恢复

科研记忆、定向补证与执行恢复共用 SQL 会话和持久化索引，采用 Python 原生运行层，无新增图框架依赖。

## 已接入的四部分

| 模块 | 入口 | 实际行为 |
|---|---|---|
| 科研记忆与上下文压缩 | Web 模型设置、Streamlit 侧栏「科研记忆与上下文压缩」，默认开启 | 本地语义筛选相关问题、保留来源指针、隔离文献范围与话题；为改写、规划和其他角色构造有预算的视图 |
| 多 Agent 定向补证 | 协作路径的证据核验结果 | 核验者最多提出一个受限检索任务；仅对指定的已选论文启动 Worker，然后修订并再次核验 |
| Evaluation Harness | `scripts/run_multi_agent_benchmark.py` | 固定真实论文、题集、模型、代码和索引身份，执行 A/B/C/D 对照；保存输入输出、复用已完成结果、离线回放并生成复核材料 |
| 断点恢复 | Web 未完成回合的恢复按钮、Streamlit「恢复未完成的协作任务」、应用服务 `resume_run_id` | 重启后复用已完成 Worker 和已缓存阶段响应；继续未完成步骤，保留原任务已消耗的请求额度与活动耗时 |

## 记忆与压缩规则

工作台默认使用 `src/agent/adaptive_memory.py` 的 `semantic-v3` 策略。记忆随成功回合写入现有 SQL 事务，同时可从已完成对话重建，无需另建数据库或向量库。

- 用户问题及其约束完整保存；当前问题优先，不拆分数字、否定或上下界。归档默认最多 64 个不同研究问题，近期列表最多 12 个，未解决问题最多 8 个。
- 在需要历史的追问中复用当前本地 Embedding 模型，结合词法匹配与最近话题召回最多 3 轮相关历史。语义编码失败时回退到关键词与时间，无需额外生成模型请求。显式回顾优先保留较早的相关问题及多篇论文的来源锚点；时间指代仍需结合对话顺序判断，不将其等同于学术优先权。
- 历史视图默认不超过 4,500 UTF-8 字节；较长回答选取完整段落，历史工具调用和原文不再重复发送。各角色的结构化记忆视图默认不超过 5,000 字节。
- 来源记忆默认最多 64 条，保存 `document_id / index_id / chunk_id / citation / text_hash` 指针，不复制原文或将助手答案作为事实。引用仅在当前文献版本和原文校验通过时进入记忆；最终回答须重新取得本轮所需证据。
- 改写与规划只使用问题、论文身份及相关约束；Worker 的证据指针限制到分配的文献。独立新问题不继承无关话题，显式主题重置或文献版本变化隔离过期记忆。

记忆开关控制记忆使用及历史选择，不删除已存对话与原始引用。旧版 `src/agent/research_memory.py` 策略仍作为离线评测的固定实验条件保留，已公布的回放指标不是新版语义记忆的正式测评结果。

## 定向补证的边界

Verifier 保持原有 `supported / issues` 返回协议，并可附加一个 `retrieval_requests`：

```json
{
  "supported": false,
  "issues": ["第二篇论文的实验设置证据不足"],
  "retrieval_requests": [
    {"document_id": "已选论文的真实ID", "question": "experiment setup control group"}
  ]
}
```

代码校验文献 ID、字段、查询长度及 Embedding 输入上限。越界任务不会执行。预算不足时不补检；最多增加一个 Worker，不递归派生任务。新取回的证据与初始证据去重后重新合并，保持稳定引用编号。每次独立生成与核验都重新发送完整原文，避免出现只有「先前已提供」占位符的上下文。

修订后若仍有未通过核验的部分，只交付具备有效来源且已通过逐项核验的回答单元。第二次核验结构无效时保留首次有效核验及对应证据，不发布未经核验的修复文本；不存在可用单元时说明证据不足。Verifier 的判断是模型策略结果，不能当作客观正确率。真实长对话及限定文献成绩见 [多轮科研问答评测](dialogue_evaluation.md)。

## 持久化执行与恢复

运行记录位于文档数据目录 `agent_runs/<run_id>.json`。进程锁文件防止同一运行被两个进程同时执行。JSON 写入使用同步落盘与原子替换。

可复用的内容包括已验证的改写结果、任务计划、完成的 Worker 取证、已返回的汇总／核验／修订响应。SDK 客户端、密钥、Future 和原生模型签名不进入 checkpoint。缓存响应使用可移植的文本、工具调用字段和 usage。

恢复时校验原问题、会话、已完成历史、引用注册表、文献与索引绑定、原文快照、模型配置、记忆和策略配置、实现源码及关键依赖版本。输入变化时拒绝恢复。旧版 v1 诊断快照缺少这些身份信息，不提供恢复按钮。

恢复不会刷新任务配额：历史请求仍计入默认 16 次上限，活动执行耗时仍计入 120 秒。暂停期间的墙钟时间不算活动耗时。原任务已耗尽配额时，恢复无法取得新的模型预算。

未收到确认响应的请求记为 `unknown`，不记为零 Token。界面会把恢复按钮标为「从断点继续并重试未确认步骤」，由该动作明确启用重试。服务调用需传 `retry_unknown=True`。远程请求可能已经被执行，因此不承诺恰好执行一次或无重复计费。

只有显式恢复才继续执行，应用重启不会自动调用付费模型。备份包含 checkpoint JSON，不复制进程锁。最终答案和引用仍由现有 SQL 事务统一提交；已经保存成功的原回合不能再次恢复提交。

## A/B/C/D 测评

默认使用现有三篇公开论文（Transformer、RAG、LoRA）的 12 个开发集跨论文问题，共 48 个策略与问题组合。参考标注为 AI 编写，独立人工审核仍待完成。

| 策略 | 执行路径 |
|---|---|
| A | 单 Agent，自主生成一次全选文献范围的正文检索，最多两轮模型请求；v2 排除目录工具，v3 在邻居扩展后执行 5 片段硬上限 |
| B | 固定逐篇检索与统一汇总，不运行自主 Worker 或 Verifier |
| C | 协调规划、独立 Worker、汇总，不运行 Verifier |
| D | C 加证据核验、最多一次定向补证与修订 |

固定模型与输入／输出配置。每个组合的应用层模型请求上限相同，最终证据上限为 5 个 Chunk、7,400 字符。A 的单次工具调用限制用于匹配取证上限，是受控的单 Agent 基线。各策略的实际调用数和内部取证上下文不同，报告实际 Token 和耗时，不能把更多计算带来的变化全部归因于 Agent 数量。

独立首轮问题的基础对照关闭跨回合记忆；该对照不测量长对话记忆收益。长话题召回、约束保留、文献隔离和压缩预算由专门的工程验收覆盖。

准备实验，不调用模型：

```powershell
.venv\Scripts\python.exe scripts/run_multi_agent_benchmark.py
```

执行全部真实模型对照：

```powershell
.venv\Scripts\python.exe scripts/run_multi_agent_benchmark.py --execute --output results/multi_agent_benchmark.json
```

先导运行可以增加 `--limit 2`。同一实验继续执行时使用脚本打印的运行目录，并保持题量、策略及模型参数一致：

```powershell
.venv\Scripts\python.exe scripts/run_multi_agent_benchmark.py --resume data/multi_agent_benchmark/实际运行目录 --execute
```

存在未确认请求意图时，脚本不会静默重试。明确重试用 `--retry-unknown`；重新执行已有失败结果用 `--retry-failed`。成功结果保持复用。服务断点恢复与批量测评恢复是不同入口：前者恢复一次研究任务的节点，后者复用已完成的测评组合。

只从缓存结果重算报告，不调用模型：

```powershell
.venv\Scripts\python.exe scripts/run_multi_agent_benchmark.py --resume data/multi_agent_benchmark/实际运行目录 --replay
```

完整数据保存在运行目录中：`manifest.json`、`cases.json`、`intents/`、`model_io/`、`answers/`、`records/`、`review_pack.json`、`summary.json`。模型 I/O 可通过 `ReplayProvider` 严格匹配归一化请求进行离线协议回放，缓存缺失时直接失败，禁止转向网络。

报告包含证据覆盖、全文证据召回、引用异常、实际报告的 Token、未知用量请求数和 P50/P95 延迟。答案正确性、引用支持、归属和缺失信息处理的质量分数仅在提供匹配结果哈希的人工审核记录后计算。`review_pack.json` 包含答案、原文与参考目标；填好人工审核字段后通过 `--reviews 文件路径` 汇总。没有审核时质量分数为 `null`。

首轮 48 组与修正后的 A 组 12 题已完成。原失效 A 排除在有效对照之外，最终比较使用新 A 与原 B/C/D。详见 [真实结果汇总](multi_agent_validated_comparison.md)，包括四题片段预算偏差、离线 5 片段重算和来源身份。人工语义审核仍未完成，工程验收结果与质量结论应分别报告。

## 本次验收记录

相关回归 **279 项通过、6 项跳过**。跳过项为需要本地回环套接字的 Streamlit AppTest。验证覆盖真实 SQLite／FAISS、结构化记忆与预算、受限补证、全局引用扩展、进程锁、Windows 短暂读占用、备份恢复、进程强制退出后继续运行，以及 A/B/C/D 的脚本化模型执行和严格协议回放，并新增正文基线、未执行 DSML 输出和扩展后片段上限回归。

两批模型结果和源码身份已冻结。修正后的 A 已完成，不需为本次结果核验再次调用模型。可只读生成最终对照：

```powershell
.venv\Scripts\python.exe scripts/compare_multi_agent_live.py
```

工程验收汇总位于 `results/multi_agent_migration_acceptance.json`，原真实模型结果位于 `results/multi_agent_benchmark.json`，修正 A 位于 `results/multi_agent_baseline_fixed.json`，最终对照位于 `results/multi_agent_validated_comparison.json`。不要用新源码继续写入已经完成的原实验目录。


2026-11-24: [Worker query alignment and offline evidence-selection results](multi_agent_evidence_optimization.md). Offline replay is separate from the historical live answer comparison.
