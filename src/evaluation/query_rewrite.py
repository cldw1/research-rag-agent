"""Development cases and diagnostics for conversational rewriting.

Reference queries are authored counterfactuals, never claimed as LLM outputs.
No reference answer, gold passage or locator is supplied to the rewriter.
"""

import json
from collections import defaultdict

from src.retrieval.query_rewrite import QueryRewritePolicy, parse_rewrite, prepare_rewrite


# Chosen before ranking. These reuse the existing three-paper development split.
SPECS = [
    ('attention-01', 'Transformer encoder', 'What is its layer count and output dimension?',
     '它有多少层，输出维度是多少？', 'Transformer 编码器有多少层，输出维度是多少？'),
    ('attention-04', 'Transformer decoder self-attention', 'How does it preserve the autoregressive property?',
     '它如何保证自回归性质？', 'Transformer 解码器的自注意力如何保证自回归性质？'),
    ('attention-07', 'Transformer positional encodings', 'Why are they needed, and why choose sinusoids over learned embeddings?',
     '为什么需要它们，为什么选择正弦函数而不是可学习嵌入？',
     '为什么 Transformer 需要位置编码，为什么选择正弦函数而不是可学习嵌入？'),
    ('attention-10', 'Transformer Adam optimizer and learning-rate warmup', 'What settings does it use, and what warmup schedule is reported?',
     '它的参数设置和学习率预热方案是什么？', 'Transformer 使用的 Adam 参数设置和学习率预热方案是什么？'),
    ('rag-01', 'RAG retriever and generator', 'What pretrained models does it use for retriever and generator, and how large is the generator?',
     '它的检索器和生成器分别使用什么预训练模型，生成器有多大？',
     'RAG 的检索器和生成器分别使用什么预训练模型，生成器有多大？'),
    ('rag-04', 'RAG task fine-tuning', 'Which components are updated during it, which stay fixed, and why?',
     '这个过程中哪些组件更新，哪些保持固定，为什么？', 'RAG 任务微调时哪些组件更新，哪些保持固定，为什么？'),
    ('rag-06', 'RAG Wikipedia corpus and vector index', 'Which snapshot, passage size, corpus size, and vector index does it use?',
     '它使用哪个快照、段落大小、语料规模和向量索引？', 'RAG 使用哪个维基百科快照、段落大小、语料规模和向量索引？'),
    ('rag-07', 'RAG open-domain QA evaluation', 'Which four datasets does it use, and which metric is reported?',
     '它评测了哪四个开放域问答数据集，使用什么指标？', 'RAG 评测了哪四个开放域问答数据集，使用什么指标？'),
    ('lora-01', 'LoRA weight adaptation', 'Which weights does it freeze, and which matrices does it train?',
     '它冻结哪些权重，训练哪些矩阵？', 'LoRA 冻结哪些权重，训练哪些矩阵？'),
    ('lora-03', 'LoRA low-rank factors A and B', 'How are they initialized, and why is the initial pretrained mapping preserved?',
     '它们如何初始化，为什么能保持初始预训练映射？', 'LoRA 的 A 和 B 如何初始化，为什么能保持初始预训练映射？'),
    ('lora-07', 'LoRA deployment and inference latency', 'How does it avoid extra inference latency after deployment?',
     '它如何避免部署后额外的推理延迟？', 'LoRA 如何避免部署后额外的推理延迟？'),
    ('lora-09', 'LoRA main evaluation', 'Which model families and downstream benchmarks does it include?',
     '它的主要评测涵盖哪些模型家族和下游基准？', 'LoRA 的主要评测涵盖哪些模型家族和下游基准？'),
]


def topic_history(topic):
    return [[{'role': 'user', 'content': 'Let us discuss ' + topic + '.'},
             {'role': 'assistant', 'content': 'The current topic is ' + topic + '.'}]]


def development_cases(dataset):
    questions = {q['question_id']: q for q in dataset['questions']}
    cases = []
    for qid, topic, english, chinese, chinese_reference in SPECS:
        q = questions[qid]
        if not q['answerable'] or q['paper_id'] not in {p['paper_id'] for p in dataset['papers'] if p['split'] == 'dev'}:
            raise ValueError('Only answerable development questions are permitted')
        reference_en = 'For ' + topic + ': ' + q['question']
        for language, question, reference in [('en', english, reference_en), ('zh', chinese, chinese_reference)]:
            cases.append({'case_id': qid + '-' + language, 'gold_question_id': qid, 'paper_id': q['paper_id'],
                          'group': 'explicit_follow_up_' + language, 'question': question,
                          'history': topic_history(topic), 'requires_history': True,
                          'reference_query': reference, 'reference_sparse_en': reference_en if language == 'zh' else None})
    # Three complete questions per language; translation does not need old history.
    for qid in ('attention-01', 'rag-01', 'lora-01'):
        first = next(c for c in cases if c['case_id'] == qid + '-en')
        second = next(c for c in cases if c['case_id'] == qid + '-zh')
        for language, old in [('en', first), ('zh', second)]:
            cases.append({**old, 'case_id': qid + '-standalone-' + language,
                          'group': 'standalone_' + language, 'question': old['reference_query'],
                          'history': [], 'requires_history': False})
    # Natural subject omissions without explicit pronouns: these also need history.
    for qid, language, question in [
        ('attention-01', 'en', 'How many layers and what output dimension?'),
        ('attention-10', 'zh', '优化器参数与预热方案是什么？'),
        ('rag-04', 'en', 'Which components are updated or frozen during task training, and why?'),
        ('rag-07', 'en', 'Which four datasets and what evaluation metric?'),
        ('lora-03', 'zh', '初始化方式是什么，为什么能保持初始映射？'),
        ('lora-07', 'zh', '如何避免部署后的额外推理延迟？'),
    ]:
        old = next(c for c in cases if c['case_id'] == qid + '-' + language)
        cases.append({**old, 'case_id': qid + '-ellipsis-' + language,
                      'group': 'implicit_ellipsis_' + language, 'question': question})
    return cases


def aggregate(records):
    """No inferential CI for three papers and correlated bilingual paraphrases."""
    groups = defaultdict(list)
    for record in records:
        for group in ('all', record['group']):
            for name, variant in record['variants'].items():
                groups[(record['scope'], group, name)].append(variant)
    return [{'scope': scope, 'group': group, 'variant': name, 'n': len(values),
             'metrics': {key: sum(v['metrics'][key] for v in values) / len(values)
                         for key in values[0]['metrics']},
             'mean_retrieval_seconds': sum(v['seconds'] for v in values) / len(values)}
            for (scope, group, name), values in sorted(groups.items())]


def constraint_diagnostics(retriever, config):
    """Challenge parser with known-correct/incorrect rewrites; not model outputs."""
    history = topic_history('GRPO and PPO training without SFT; LoRA adaptation')
    en = 'Compare its accuracy with PPO at at least 32 tokens without SFT.'
    zh = '它在不使用 SFT 的情况下如何与 PPO 比较？'
    cases = [
        ('faithful_en', en, 'Compare GRPO accuracy with PPO at at least 32 tokens without SFT.', None, True),
        ('lost_number', en, 'Compare GRPO accuracy with PPO at at least 64 tokens without SFT.', None, False),
        ('lost_method', en, 'Compare GRPO accuracy at at least 32 tokens without SFT.', None, False),
        ('lost_negation', en, 'Compare GRPO accuracy with PPO at at least 32 tokens using SFT.', None, False),
        ('invented_method', en, 'Compare BERT accuracy with PPO at at least 32 tokens without SFT.', None, False),
        ('flipped_english_bound', en, 'Compare GRPO accuracy with PPO at at most 32 tokens without SFT.', None, False),
        ('flipped_numeric_roles', 'Compare its results at 32 and 64 tokens, respectively.',
         'Compare GRPO results at 64 and 32 tokens, respectively.', None, False),
        ('faithful_translation', zh, 'GRPO 在不使用 SFT 的情况下如何与 PPO 比较？',
         'How does GRPO compare with PPO without using SFT?', True),
        ('translation_lost_negation', zh, 'GRPO 在不使用 SFT 的情况下如何与 PPO 比较？',
         'How does GRPO compare with PPO when using SFT?', False),
        ('translation_invented_method', zh, 'GRPO 在不使用 SFT 的情况下如何与 PPO 比较？',
         'How does GRPO compare with PPO and BERT without using SFT?', False),
        ('flipped_chinese_bound', '它至少使用 32 个 token 吗？', 'GRPO 至多使用 32 个 token 吗？',
         'Does GRPO use at most 32 tokens?', False),
    ]
    records = []
    for name, question, query, sparse, expected in cases:
        messages, meta = prepare_rewrite(question, history, retriever, config, QueryRewritePolicy())
        if messages is None:
            raise ValueError('Constraint challenge unexpectedly skipped')
        output = json.dumps({'standalone_query': query, 'sparse_query_en': sparse}, ensure_ascii=False)
        try:
            parse_rewrite(output, question, messages, QueryRewritePolicy(),
                          english_required=meta['english_lexical_required'])
            accepted, reason = True, None
        except ValueError as exc:
            accepted, reason = False, str(exc)
        records.append({'name': name, 'question': question, 'candidate_query': query,
                        'candidate_sparse_en': sparse, 'expected_accept': expected,
                        'accepted': accepted, 'passed': accepted == expected, 'reason': reason})
    return {'case_count': len(records), 'passed': sum(r['passed'] for r in records),
            'unsafe_accepts': [r['name'] for r in records if r['accepted'] and not r['expected_accept']],
            'records': records}
