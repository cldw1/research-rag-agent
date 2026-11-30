# 参考题集的实际证据复评

更新：2026-11-30。

## 发现的问题

单 Agent 通过工具拿到的原文在 `result.messages` 的工具返回中。
旧评分适配只读取 `result.rag_context.sources`，而正常工具调用路径的这个字段为空。
因此，有实际检索原文的答案被传给评分模型时，`provided_evidence` 却为空。

例如主对话 `M-001/current`：回答引用了 AgentBench 的 Introduction 和 Conclusion，
工具结果中确实有相应原文；旧评分判定 `correct=true`、`grounded=false`，理由明确指出评分输入没有证据。
这属于评分输入遗漏，旧版“正确且有据”分数不能直接作为能力结论。

## 修正边界

`scripts/review_reference_evidence.py` 只重评已冻结的答案：

- 单 Agent 从本轮保存的工具消息恢复证据，不从回答文本、参考答案或 gold 摘录补充证据。
- 多 Agent 以最终合并的 `rag_context` 为边界，不把未进入合并预算的 Worker 原文提供给评分者。
- 逐个校验引用编号、论文 ID、chunk ID 与本轮注册来源；证据正文须与该原始 chunk 完全相同，仅允许首尾空白差异。
- 同一轮重复证据的占位提示不算新证据；原文被裁切或身份不一致时校验失败，不用语料全文悄悄补全。
- 生成答案、工具调用、生成配置、原始评分和 API 账本均保留，不改写历史运行。
- 证据未变化的题复用原评分；证据变化的题使用原裁判模型配置和相同评分规则重新评分。

此次审计包含 435 条分组轮次：主对话 240、独立 E70 对照 140、边界测试 55。
其中需要补入实际工具证据的记录分别为 186、115、53，共 354 条。
其余 81 条没有改变评分输入；其中包括原本就应计错的模型/工具执行失败，不因这次修正删除。

## 执行和核对

只准备，不发起模型调用：

```powershell
.\.venv\Scripts\python.exe scripts/review_reference_evidence.py --environment-proxy
```

执行复评，默认最多新增 512 次评分调用：

```powershell
.\.venv\Scripts\python.exe scripts/review_reference_evidence.py --execute --environment-proxy --retry-unknown --workers 1
```

目录由原生成 manifest、逐条修正记录、裁判配置和复评脚本哈希确定。
相同输入再次执行时复用已完成评分，未确认请求仍需 `--retry-unknown`。
新评分位于 `data/reference_protocol/evidence_reviews/`，汇总位于 `results/reference_evidence_review.json`。
`scripts/summarize_reference_benchmark.py` 校验原始答案哈希后采纳复评结果；复评没完成时保持待评状态。

所有 AI 评分仍待人工抽查。同模型家族的裁判可能存在共同偏差；修正输入遗漏并不解决这一限制。

## 本次续跑的调用上限

`cost` 的 240 条回答已经生成，首次在评分阶段达到单次新增 2,048 次调用的上限，完成了 127 条评分。
这是脚本的调用次数上限，与账户余额错误分别处理。续跑复用已有回答，补齐剩余 113 条评分。
本次继续长记忆和补检对照时使用每个实验 4,096 次的新增调用上限，生成和评分用量继续分开记录。
