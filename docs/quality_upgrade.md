# 前六项迁移：回答质量、重排序与评测

更新：2026-11-24。基于 PaperAgent 固定版本 `6fcc1a0738d126d8b1ebabcfa8fd296d5f8dab6b` 的相关机制，适配本项目文档版本、引用注册表、原生 Harness 和模型协议。来源映射见 `THIRD_PARTY_NOTICES.md`。

## 已实现

| 项目 | 实际接入 |
|---|---|
| 部分回答 | 修订后仍未全部通过核验时，只保留逐项核验通过的原始段落；没有通过的内容不进入最终答案，未回答要求单独列出 |
| 逐项核验与完整性 | 规划时生成文档范围受限的要求清单；核验覆盖每个答案单元、每个要求，并检查规划是否遗漏原问题要求。论断支持与问题完整性分别记录 |
| 正式重排序 | 通过请求级 `RetrievalSession` 接入单 Agent、全库/多文档检索及论文 Worker。上下文包含标题、章节和原文；与原检索排名融合，保留各文档候选机会 |
| 误拒答审计 | 根据实际回答文本独立分类为作答、部分作答、拒答、澄清；不根据系统的 verified/abstained 标签推断实际行为 |
| Token 配对评测 | full/compact 两种阶段上下文视图，使用冻结的同一原文证据池；只对实际证据集合一致的配对计算 Token 比率 |
| 长对话记忆评测 | 2 组、每组 16 轮开发对话，包含远距离追问、条件保留、话题切换及缺失指标；比较 off/rules/wide 三种记忆配置 |

核验属于模型策略判断，不是客观正确率。脚本化模型的离线验收只能证明协议、状态、范围和恢复行为，不能证明回答语义正确。

## 在界面中使用

运行 `.\.venv\Scripts\python.exe start.py`，打开模型与检索设置。

- 「多 Agent 逐项核验与部分回答」默认开启。Streamlit 科研对话也有对应开关。
- 「Cross-Encoder 重排序」默认关闭，可按需要开启。当前默认模型为本地缓存的 `cross-encoder/ms-marco-MiniLM-L6-v2`，固定 revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`。
- 提问时仅加载本地重排序缓存，不自动联网下载模型。模型不可用或分数异常时保留原检索顺序，并在回答和 Trace 中标明回退。
- 部分答案显示明确提示；回答过程展示通过核验的段落数与已完整回答的要求数。

原有服务调用可显式传入 `MultiAgentPolicy(verification_mode='claims-v1')`。`legacy` 保留原来的整体核验协议，便于历史对照。新旧代码、模型或策略变化后的任务不会跨身份复用执行断点。

## 核验边界

模型只提交单元 ID、判定和引用映射，程序从原草稿提取保留文本。省略或重复判定、伪造引用、替换原文、文档错配、问题映射矛盾和截断响应均不能通过。无法完整核验时不会把未知当作已支持。

长对话记忆仅将实际引用的原文 Chunk 作为事实。部分回答会被记为未解决问题。规则压缩和来源校验继续保留；第十一项模型语义压缩尚未实施。

## 误拒答审计

只准备现有 7 个系统拒答案例，不调用模型：

```powershell
.\.venv\Scripts\python.exe scripts/audit_refusals.py --only-abstained
```

本轮曾对这 7 题尝试真实模型行为审计，均返回 `model_connection`，没有有效响应。记录位于：

```text
data/quality_upgrade/refusals-20261124T153730Z-1b5a30/
results/quality_upgrade_refusal_audit.json
```

7 次逻辑请求的 usage 均未知，未填写为零，也未推断实际行为分数。后续遇到连接错误会停止当前批次。网络恢复后可显式重试未确认请求：

```powershell
.\.venv\Scripts\python.exe scripts/audit_refusals.py --resume data/quality_upgrade/refusals-20261124T153730Z-1b5a30 --only-abstained --execute --retry-unknown --max-new-calls 7 --output results/quality_upgrade_refusal_audit.json
```

未确认请求可能已到达远端，因此恢复要求显式 `--retry-unknown`。行为分类的「潜在误拒」仍依赖待人工核验的参考可回答性标签，不能作为独立准确率。

## Token 与长对话实验

准备完整实验，不调用模型：

```powershell
.\.venv\Scripts\python.exe scripts/run_token_efficiency.py --output results/quality_upgrade_cost_prepared.json
.\.venv\Scripts\python.exe scripts/run_long_memory.py --output results/quality_upgrade_memory_prepared.json
```

成本实验为 2 组对话 × 16 轮 × 2 种视图，共 64 个策略回合；记忆实验为相同 32 轮 × 3 种记忆设置，共 96 个策略回合。

- `full` 在阶段输入中附加可移植的用户/助手历史；`compact` 使用本项目的角色视图。full 是本次新增的对照，不能说成历史发布版本的默认行为。
- `off` 不使用结构化记忆；`rules` 为现有规则压缩；`wide` 放宽到 12,000 字节、32 个问题及 128 条事实，仍有预算上限。
- 每种策略维护各自生成的历史。检索使用同一冻结原文池，绕过查询相关召回与邻居扩展；这不是端到端检索优劣实验。
- 事实来源与索引身份来自已完成实验中的真实原文，历史助手回答不作为证据。改写后的追问为 AI 编写开发题，没有独立人工正确性标签。
- 保存源码、模型配置、对话、原文快照与逐次模型 I/O。确认返回的相同请求可复用；不确认的请求不静默重试。

网络恢复后，先做小规模真实模型试运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_token_efficiency.py --limit-dialogues 1 --limit-turns 2 --execute --max-new-calls 32
.\.venv\Scripts\python.exe scripts/run_long_memory.py --limit-dialogues 1 --limit-turns 2 --execute --max-new-calls 48
```

两轮试运行仅验证连通与流程，不能当作长对话效果结论。完整对照去掉缩小范围的两个参数，并按需要设置每次命令的逻辑模型调用上限。达到上限时保留已完成回合，后续通过打印的目录继续：

```powershell
.\.venv\Scripts\python.exe scripts/run_token_efficiency.py --resume data/quality_upgrade/实际成本实验目录 --execute --max-new-calls 64
.\.venv\Scripts\python.exe scripts/run_long_memory.py --resume data/quality_upgrade/实际记忆实验目录 --execute --max-new-calls 64
```

恢复时保持原 suite、模型及题量参数一致，且代码和来源身份必须一致。`--retry-unknown` 仅在明确处理未确认请求时增加。只重算报告使用 `--resume 目录 --replay`。

报告区分逻辑调用、实际新调用、复用调用、已报告 Token、未知用量及 P50/P95。质量复核模板为运行目录中的 `review_pack.json`。使用 `--reviews 文件` 导入匹配结果哈希、有 reviewer/reviewer_type 和理由的评分，AI 与人工分开汇总；未评分时正确率保持空值。

## 新版答案正确性实验

原有 A/B/C/D 入口新增 `--verification-mode claims-v1` 和 `--rerank`。60 题封装入口默认使用新核验模式，并使用独立的 `multi_agent_accuracy_60_quality_upgrade` 输出前缀，避免覆盖历史结果。只准备新一轮：

```powershell
.\.venv\Scripts\python.exe scripts/run_multi_agent_accuracy.py
```

添加 `--execute` 才真实生成及评审；`--rerank` 会对 A/D 两组同时开启重排序。历史已完成目录仍可只读复用原答案用于旧结果审查；不能将其标为新版策略成绩。

本次没有重生成或改写既有 60 题答案。43.3%/70.0% 仍只属于原冻结实现及当时的 AI 审阅。


## 本轮验收记录

- 全量回归：657 passed（131.31 秒）。
- 浏览器：实际完成示例问答、逐项核验与部分交付；检查引用、设置保存、移动端布局及重排序实际应用，控制台无错误。生成模型为明确的脚本化示例响应，没有远程模型调用。
- 本地真实 Cross-Encoder：成功加载固定版本缓存，在真实冻结论文片段上完成打分和排序，文档范围与原文内容保持一致。这是模型接入验收，不是检索效果提升数据。
- 长对话：脚本化模型完成 16 轮，恢复后不重复调用；输入或答案身份变化会拒绝复用。
- 已重新核对原实验 120 份答案，全部与原记录哈希一致。
- 真实远程行为审计 7 次请求均未取得有效响应，使用量未知。成本与长对话真实实验仍为 prepared，未报告新的准确率或 Token 改善。

结构化验收记录：`results/quality_upgrade_acceptance.json`。
