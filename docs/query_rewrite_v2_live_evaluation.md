# Query Rewrite v2 真实模型测评

日期：2026-11-23。本次已取得并核对真实 DeepSeek 响应；以下数据使用模型实际输出，未用人工参考改写代替。

## 执行与口径

- 运行：`20261123T091825Z-9debb6ab`；36 个案例全部完成，33 次真实请求、33 个唯一响应，3 个完整英文问题跳过改写。
- 三篇开发论文、248 个 Chunk；36 个案例复用 12 个 Gold 问题，单论文与三论文范围各 36 组配对。
- 模型：`deepseek-flash`，temperature=0，输出上限 600 Token。实际服务返回模型名与配置一致。
- Top-5 Hybrid、candidate_k=50、BGE-small-en-v1.5；英文翻译仅进入 BM25，Dense 仍接收原语言独立问题。
- 校验了源码快照、逐题请求与响应、唯一响应 ID、Token 用量和全部配对分母；各项均可从保存记录重算。
- Gold 与参考改写未送入模型；历史仅提供话题名称。标注由 AI 编写，独立人工复核待完成。未生成最终答案。

## 真实检索结果

| 范围 | 指标 | 原问题 | 真实改写 | 变化 |
|---|---|---:|---:|---:|
| 单论文 | Hit@5 | 38.89% | 61.11% | +22.22 个百分点 |
| 单论文 | 完整证据 Recall@5 | 37.50% | 56.94% | +19.44 个百分点 |
| 单论文 | MRR@5 | 0.2741 | 0.4727 | +0.1986 |
| 单论文 | nDCG@5 | 0.2941 | 0.4885 | +0.1944 |
| 三论文 | Hit@5 | 22.22% | 41.67% | +19.44 个百分点 |
| 三论文 | 完整证据 Recall@5 | 18.06% | 37.50% | +19.44 个百分点 |
| 三论文 | MRR@5 | 0.1861 | 0.3481 | +0.1620 |
| 三论文 | nDCG@5 | 0.1733 | 0.3436 | +0.1703 |

单论文 Hit@5：9 个案例改善、1 个下降、26 个不变；三论文：7 个改善、0 个下降、29 个不变。

中文显式追问组（12 个案例）的单论文 Hit@5 从 1/12 提升至 6/12；三论文从 0/12 提升至 4/12。
英文显式追问组（12 个案例）的单论文 Hit@5 均为 9/12，但不同案例间仍存在一增一降；不能据此声称没有个案退步。

## 调用用量与耗时

- 实际 Token：输入 13,459，输出 1,273，合计 14,732。
- 33 次改写阶段平均 1.035 秒，中位数 0.982 秒，P95 1.439 秒。
- 耗时含改写阶段的准备、调用与校验，不含模型客户端初始化和最终回答生成；不能当作完整问答延迟。
- 30 个结果标记为 rewritten、3 个 unchanged、3 个 skipped；无网络失败、无解析/约束回退。rewritten 也包括只新增英文词法翻译的情况。

## 仍需改进的案例

### 检索退步

`lora-01-en` 原问题 “Which weights does it freeze, and which matrices does it train?” 的单论文 Hit@5 为 1；
模型改为 “In LoRA weight adaptation, which weights does it freeze, and which matrices does it train?” 后变为 0。
模型补入主题并不保证向量或融合排序更好。可进一步验证保留原查询候选的受控融合，但本轮没有修改生产排序或重跑付费请求。

### 主题补全仍可能不足

30 个需要历史的案例均传入了历史，但命名话题检查发现 6 个案例的最终查询仍没有带入预期论文/方法名。
这是待复核的语义检查线索，不是模型正确率。约束校验通过只证明满足已实现的规则，不证明指代消解成功。

| 案例 | 最终独立检索问题 |
|---|---|
| rag-01-en | What pretrained models does it use for retriever and generator, and how large is the generator? |
| rag-06-zh | 它使用哪个快照、段落大小、语料规模和向量索引？ |
| rag-07-en | Which four datasets does it use, and which metric is reported? |
| rag-07-zh | 它评测了哪四个开放域问答数据集，使用什么指标？ |
| lora-07-zh | 它如何避免部署后额外的推理延迟？ |
| rag-07-ellipsis-en | Which four datasets and what evaluation metric? |

此外，`attention-07-zh` 把“它们”保留在不自然的补全句中，虽然出现 Transformer 关键词，仍需语义审查。

## 结论与后续优先级

当前改写在这批开发案例上提高了整体证据检索表现，中文追问收益明显；真实模型执行和数据核验已完成。
效果结论仅覆盖三篇开发论文及相关改写问题，不代表独立测试集、线上用户或最终答案正确率，也不替换既有 QASPER 主指标。

下一步优先补充“仍未独立”的语义检查，再验证英文 Dense 查询与原查询保留策略；保持同样文档范围、Top-5 预算和配对对照。

## 原始数据

- 完整模型与检索结果（本地文件：`results/query_rewrite_v2_live.json`）
- 核验与配对分析（本地文件：`results/query_rewrite_v2_live_analysis.json`）
- [修复记录](query_rewrite_v2_evaluation.md)
- 请求、响应、案例和源码快照：`data/query_rewrite_evaluation/runs/20261123T091825Z-9debb6ab`。
