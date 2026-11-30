# 提问改写

对话入口默认启用 Query Rewrite，适用于网页工作台和 Streamlit 持久化对话。原有 QASPER、PDF 检索实验遵循各自协议，不自动加入模型改写。

| 场景 | 行为 |
|---|---|
| “Explain momentum.” 后追问 “What are its limitations?” | 使用最近对话补全为独立检索问题，例如 “What are the limitations of the momentum method?” |
| 无历史的完整英文问题 | 直接检索，不增加改写调用 |
| 独立新话题 | 不导入旧话题和条件；中文翻译请求也不附带无关历史 |
| 中文问题检索英文论文 | 生成经校验的英文查询用于 BM25；BGE-small Dense 优先使用该译文，BGE-M3 Dense 使用原语言独立问题 |
| 中文或混合语料 | 不自动加入英文词法翻译 |
| 改写格式错误、丢失关键约束、超出 Embedding 长度或模型调用失败 | 保留原问题，记录回退状态 |

## 执行边界

一次回答最多发起一次独立改写请求。按规则识别追问，最多读取最近三个完整回合，每个历史问题最多 1200 字符、回答最多 600 字符；总输入受独立预算和当前模型输入预算共同约束。旧工具消息、引用原文、模型签名不会进入改写请求。历史答案仅用于消解指代，不能用于补入研究结论。

模型只允许输出 `standalone_query` 与 `sparse_query_en`，不能选择文档、工具或路径。v2 补充无代词的省略追问识别；对数字顺序、正负号、常见中英数量上下界、否定对象、比较和排他条件使用共享校验，英文 BM25 译文也接受相同检查。普通连字符词和句末标点不作为新模型名称；QA 等通用术语缩写只在原文有对应术语时允许。Embedding 使用实际 tokenizer 检查，不静默截断。这些规则仍不能证明两句话语义等价，也无法识别所有自然语言条件的对应关系。

改写请求不向界面推送 JSON。停止生成时取消改写并中断本轮，不继续回退检索。改写调用也计入 `model_calls` 和 `request_usage`；失败时未知 Token 数保留为空，不按零计费统计。

## 接入与记录

`ResearchChatService.ask()` 与 `ResearchAgent` 均接收 `query_rewrite_policy`：

```python
from src.retrieval.query_rewrite import QueryRewritePolicy

# 默认配置已开启；显式禁用可用于固定回答对照实验。
policy = QueryRewritePolicy(enabled=False)
result = service.ask(
    conversation_id, question, provider, retriever, request_id,
    query_rewrite_policy=policy,
)
```

`QueryRewritePolicy(translate_english_corpus=False)` 可单独关闭英文翻译。`max_history_turns`、`max_query_chars` 与 `input_budget` 控制改写输入。输入预算使用已有的保守序列化字节估算，并非供应商计费 Token。

会话结果的 `query_rewrite` 保存原问题、独立检索问题、英文词法查询、触发原因、采用/跳过/回退状态、历史回合数和模型尝试次数。网页回答的检索记录、Streamlit 的工具与上下文详情可查看这些数据；恢复历史时仍使用原始用户消息。`retrieval_settings.body_searches` 记录各次检索是否应用英文词法翻译。匹配关系限定于本轮，且只对完全相同的检索问题生效，不会串到另一轮或其他工具子问题。

证据不足时的可选补充检索继续使用本轮独立问题；英文词法翻译仅在当前匹配问题的检索中使用。BGE-small Dense 优先使用校验后的译文，BGE-M3 Dense 保留原语言；所选文档范围不受翻译字段控制。此前英文翻译仅进入 BM25 的实验仍按原协议记录。

## 参考与验证

36 个开发案例的模型输出、配对检索、调用用量与失败案例见 [真实模型测评](query_rewrite_v2_live_evaluation.md)；修复验证见 [v2 修复记录](query_rewrite_v2_evaluation.md)，[修复前基线](query_rewrite_evaluation.md) 保留原始检索对照。参考改写数据与真实模型数据分开记录。

参考 [PaperAgent](https://github.com/DaoshanGui/PaperAgent) 的独立英文词法查询契约，复用项目现有的 `lexical_query.py` 校验；历史预算、Agent 接入、回退与本轮查询隔离由本项目实现。第三方代码说明见 [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md)。

离线检查覆盖指代补全、独立问题跳过、英文词法翻译、数字及方法标识符保留、异常回退、停止生成、流式输出隔离、会话持久化、引用和补充检索。固定模型响应验证的是执行契约，不代表真实模型改写质量或检索指标提升；既有 QASPER 指标不计入本次改写效果。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_query_rewrite.py -q
```
