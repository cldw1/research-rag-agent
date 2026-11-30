# 论文问答评测协议

题集来源及固定版本见 [评测数据清单](../benchmarks/reference_protocol/upstream_manifest.json)。
数据和工具文件的哈希见 `benchmarks/reference_protocol/upstream_manifest.json`。
本报告仅统计本项目实际运行所得结果，不覆盖原有 60 题实验。

## 数据和分组

| 数据 | 数量 | 本项目测量方式 |
| --- | ---: | --- |
| M | 30 组 × 4 轮 | 全部 20 篇论文真实检索；每组使用自身此前生成的回答，分组间隔离 |
| E | 70 轮 | 单独使用数据给定的历史测试；同时导出 M 运行中的 E70 子集成绩，两种条件分别报告 |
| I | 100 题，五类各 20 题 | 实验性 NLU 提示词诊断，**不是生产 Agent 的意图路由准确率** |
| R | 100 题 | 同一全文语料，对比 Dense、BM25 + Dense + RRF、Hybrid + CrossEncoder；报告 Recall@1/5/10 和 MRR@10 |
| B | 55 题 | 运行实际 Agent，再独立判断回答、澄清、拒答行为；不是单独 GuardrailsStage 的组件分数 |
| long_memory | 6 组 × 16 轮，18 个探针 | 对比本项目 off / rules / wide 三种记忆策略；每轮最多 5 篇，跨轮保留完整对话的来源绑定 |

E70 来自 M120，I/R/B 与主对话也有关联，不能相加宣称独立泛化样本量。
这些题由模型辅助构建，原作者尚未完成人工语义复核。

## 对比条件

| suite | 对照组 | 检索与历史条件 |
| --- | --- | --- |
| main | baseline / current | 两组均使用实际单 Agent 和全部 20 篇语料；baseline 关闭 rewrite 和结构化记忆，current 开启二者。属于组合消融，不能单独归因于 rewrite 或记忆 |
| e2e | baseline / current | 同 main，但每题使用 E 数据给定的历史；与自主生成历史的 M 测试分开 |
| cost | full / compact | 同一逐轮冻结证据，使用多 Agent；仅改变阶段提示中的历史视图 |
| memory | off / rules / wide | 同一逐轮冻结证据，多 Agent；关闭、默认容量、较大容量的来源记忆策略 |
| reflect | off / on | 多 Agent 定向补检开关；标注需要二次检索的题在首次检索隐藏 gold，后续检索恢复，保留真实检索次数 |

cost / memory 使用包含 gold 的固定候选；cost 的论文范围由整个对话的证据归属预先确定，
memory 则按当前轮的标注选择论文范围，并跨轮维持整个对话的来源记忆，
是控制变量实验，**不能用它们的正确率替代真实检索 M/E 正确率**。
reflect 的补检开关控制定向检索，两个组都保留回答修订和证据审查。
当前记忆策略采用规则化来源投影，不包含模型语义摘要器，因此不会把 wide 称为 semantic，也不报告未开展的语义压缩实验。

R 使用原始中文问题，不偷偷使用答案或 gold 实体生成检索词；与生产中的英语检索改写分开测量。
Embedding 使用本项目 BGE-small-en-v1.5，CrossEncoder 使用本地已缓存的 MiniLM 版本。
原始 chunk 超过 512 Token 时，仅向量表示使用完整连续子视图的均值并归一化，
不丢弃文本，不改写原文与 gold chunk ID；本阶段使用 BGE-small，后续 BGE-M3 结果单独报告。

## 数据一致性与标注问题

下载的 20 篇出版方 PDF 必须匹配参考元数据中的 SHA256。
本机 PyMuPDF 与参考环境对 7 篇论文的部分文本抽取有差异，已保留各篇参考和实际文本哈希。
重建后得到 1,759 个全文 chunk；所有被题集引用的 gold ID 都必须存在，长记忆摘录逐字校验。
不能由摘要、题库答案或 support_quote 合成伪造全文。

在 12 个 M 轮次及其 7 个 E 副本中，原始 support_quote 实际位于同篇论文的其他 chunk，
没有落在标注的 gold chunk 中。`reference_datasets.annotation_issues` 列出原始 ID 和真实位置。
保留原数据，不偷偷改 gold。评分者同时看到原标注与 gold 原文，人工复核仍然待办。
若摘录在对应论文全文中也找不到，校验直接失败。

## 执行

在项目目录 PowerShell 中运行，使用已有 `.env` 的 `DEEPSEEK_API_KEY`。
以下真实调用均显式使用 `--execute`，不把密钥写进命令或结果文件。

```powershell
.\.venv\Scripts\python.exe scripts/prepare_reference_corpus.py
.\.venv\Scripts\python.exe scripts/run_reference_protocol.py --suite main --phase all --execute --environment-proxy --workers 3 --output results/reference_main.json
```

`--environment-proxy` 只让本次测评使用当前系统配置的代理；项目默认 Provider 网络设置不变。
无需代理时去掉该参数。模型和评分模型均可分别指定 `--model`、`--judge-model`。
默认使用 deepseek-flash；这是独立评分调用，但并非不同模型家族的裁判，可能有共同偏差。

其他 suite 可选择 `e2e`、`intent`、`retrieval`、`boundary`、`rewrite`、`cost`、`memory`、`reflect`。
`rewrite` 调用生产改写阶段，报告实体和约束的表面保留检查，**不是语义正确率**。
`retrieval` 只调用本地检索模型，不需要付费生成调用。
默认每个命令最多新增 2,048 次调用，`--max-new-calls` 可调整；达到上限会保存状态。
先用 `--phase prepare` 只准备输入，不调用远端模型。

程序输出独立 run 目录。相同配置和代码下，续跑时传入该目录：

```powershell
.\.venv\Scripts\python.exe scripts/run_reference_protocol.py --suite main --run data/reference_protocol/runs/实际运行目录 --phase all --execute --environment-proxy --workers 3
```

其他参数必须与原运行一致。`--limit-dialogues` 的预演与全量是不同实验，不能直接续成全量。
改变源码、语料、模型或预算配置后创建新实验；不要修改旧 manifest 绕过校验。
已经完成且请求完全相同的响应会复用。
如果此前调用中断、是否计费未知，需明确添加 `--retry-unknown` 才会重发，原尝试保留在账本中。
新增实验可通过 `--reuse-confirmed` 导入同题集、模型和语料运行的已确认响应，旧未知调用仍单独列出。
只导入通过哈希校验的 API 响应，每次仍按当前完整请求精确匹配；不复制最终答案或评分文件。
同时保留未确认请求的阻断标记，避免通过新建运行目录绕过 `--retry-unknown`。
复用响应的回放耗时不是原始 API 延迟，不能据此宣称模型变快。

### 统一续跑

先准备剩余主对话、独立 E70、Token、长记忆和补检对照，复用历史已确认响应，不调用远端模型：

```powershell
.\.venv\Scripts\python.exe scripts/resume_reference_evaluation.py --environment-proxy
```

实际续跑时串行执行这些实验，最后补全改写语义复核并更新总报告：

```powershell
.\.venv\Scripts\python.exe scripts/resume_reference_evaluation.py --execute --environment-proxy --retry-unknown
```

续跑入口在加载本地检索模型、恢复对话前，先查询当前 API Key 的余额可用状态和模型列表。
预检查不发送生成请求；余额不可用时直接提示“测评未完成”，保留原有断点。
预检查结果保存在 `results/reference_account_preflight.json`。
途中若再次出现 HTTP 402，也明确提示余额不足；只有总报告全部完成后才显示实验与 AI 评分完成。

每个实验默认最多新增 2,048 次调用；`--max-new-calls` 可调整。`--retry-unknown` 允许重发尚未确认的请求，
原有未知尝试继续保留。改变代码或模型后使用新的运行目录和源码快照，匹配的已确认响应仍可复用。

执行前先校验服务地址能否解析；DNS 失败时不创建答题记录。
执行中连接、授权或限流故障会停止实验；即使改写器或 Worker 捕获了异常，也不会把故障降级成已完成的拒答。
明确发生在发送前的地址校验失败记为本地拒绝，不列入远端未知用量。

2026-11-29 的恢复检查还修复了 Windows 长路径导致未知请求归档失败的问题。
当次 DNS 故障产生的无效记录已移入 `data/ref_recovery/20261129_network/`，
原主实验恢复为 72 条历史运行记录，保留原来 188 次已确认响应和 2 次限流后的未知尝试。
网络恢复前不报告主实验的全量正确率。

### provider_error 的诊断

第二次本机续跑在 `M-C09/current` 第 4 轮中断，新运行
`main-20261129T150923Z-627efb` 共处理 71/240 个分组轮次，尚未进入独立评分。
旧适配器只保留 `provider_error`，没有保存 HTTP 状态，因此不能从旧日志断言余额不足、参数错误或服务端异常。
当前适配器在不保存原始错误正文或密钥的前提下，保留 HTTP 状态和固定中文说明；运行错误列表、调用账本也同步保存状态。

先检查账号余额可用状态、目标模型访问权限，再至多重试一次原失败请求：

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_reference_api.py --execute --environment-proxy --probe-failed
```

不带 `--probe-failed` 时只查询账号和模型接口，不发起生成请求；不带 `--execute` 时只读取本地错误。
诊断结果位于 `results/reference_api_diagnostic.json`；生成探针保留独立调用账本，不混入准确率结果。
若账号余额不可用或目标模型不可访问，则不发送生成探针。

接口含义按官方文档核对：[错误码](https://api-docs.deepseek.com/quick_start/error_codes/)、
[余额查询](https://api-docs.deepseek.com/api/get-user-balance/)。

## 结果解释

每个 run 保留 `manifest.json`、输入对话、源码快照、逐轮回答、实际证据、模型调用账本和评分结果。
`summary.json` 分别报告主对话、E 子集、四个轮次、回答/拒答/澄清、追问、跨论文和长记忆探针。
正确要求答案完整且有实际证据支持；内部 verifier 通过不等于答案正确。
模型/工具执行失败计为失败；基础设施故障保持中断状态；缺少评分保留待评，不能当作零分或从报告中隐藏。
Token 是 API 报告值，未知用量保留为未知，生成与评分用量分开。
成本比较仅使用两组实际提供的证据完全相同且用量已知的配对。
准确率差异使用相同题目配对，区间按对话簇重采样，避免把四轮当作独立样本。
所有 AI 评分都保留裁判配置和理由，人工复核状态单列。
