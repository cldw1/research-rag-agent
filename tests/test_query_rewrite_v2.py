"""Regression cases from the development audit plus independent edge cases."""

import json
from types import SimpleNamespace

import pytest

from src.evaluation.query_rewrite import constraint_diagnostics, development_cases
from src.llm.provider import ModelConfig
from src.retrieval.lexical_query import english_sparse_query
from src.retrieval.query_constraints import identifiers, validate_constraints
from src.retrieval.query_rewrite import QueryRewritePolicy, needs_history, parse_rewrite, prepare_rewrite


ENGLISH = SimpleNamespace(chunks=[{'text': 'A research paper discusses deep learning models and experimental evaluation.'}])
CONFIG = ModelConfig()


@pytest.mark.parametrize('question', [
    'How many layers and what output dimension?', 'Which four datasets and what evaluation metric?',
    'Which components are updated or frozen during task training, and why?',
    '优化器参数与预热方案是什么？', '初始化方式是什么，为什么能保持初始映射？',
    '如何避免部署后的额外推理延迟？', 'Which datasets were used?', '训练参数是什么？',
])
def test_subjectless_research_follow_ups_request_history(question):
    assert needs_history(question)


@pytest.mark.parametrize('question', [
    'What is momentum?', 'Which datasets does BERT use?', 'Which datasets does Transformer use?',
    '初始化 LoRA 的方法是什么？', '新话题：它如何工作？', 'Explain LoRA.',
])
def test_independent_subjects_and_explicit_new_topics_do_not_import_history(question):
    assert not needs_history(question)


def test_all_original_development_contexts_and_reference_queries_are_supported():
    from pathlib import Path
    dataset = json.loads((Path(__file__).resolve().parents[1] / 'benchmarks/pdf_qa/development.json').read_text(encoding='utf-8'))
    cases = development_cases(dataset)
    planned = 0
    for case in cases:
        messages, meta = prepare_rewrite(case['question'], case['history'], ENGLISH, CONFIG, QueryRewritePolicy())
        if case['requires_history']:
            assert meta['history_turns'] > 0, case['case_id']
        if messages:
            planned += 1
            parse_rewrite(json.dumps({'standalone_query': case['reference_query'],
                                      'sparse_query_en': case['reference_sparse_en']}, ensure_ascii=False),
                          case['question'], messages, QueryRewritePolicy(),
                          english_required=meta['english_lexical_required'])
    assert planned == 33
    diagnostics = constraint_diagnostics(ENGLISH, CONFIG)
    assert diagnostics['passed'] == diagnostics['case_count'] == 11
    assert diagnostics['unsafe_accepts'] == []


@pytest.mark.parametrize('source,target', [
    ('at least 32 tokens', '32 or more tokens'),
    ('不超过 32 个 token', 'at most 32 tokens'),
    ('不少于 8 个样本', 'no fewer than 8 samples'),
    ('32 and 64 tokens', '32 and 64 tokens'),
    ('LoRA 不使用 SFT', 'LoRA does not use SFT'),
    ('LoRA 而不是 SFT', 'LoRA rather than SFT'),
    ('LoRA 是否使用 SFT', 'Does LoRA use SFT'),
])
def test_equivalent_bounds_order_and_polarity_are_accepted(source, target):
    validate_constraints(source, target)


@pytest.mark.parametrize('source,target', [
    ('at least 32 tokens', 'at most 32 tokens'),
    ('32 and 64 tokens', '64 and 32 tokens'),
    ('-1 and 1', '1 and 1'),
    ('LoRA 不使用 SFT', 'LoRA uses SFT'),
    ('Compare GRPO without SFT with PPO', 'Compare GRPO without PPO with SFT'),
    ('only GRPO', 'GRPO'),
    ('at most 32 tokens', 'under 32 tokens'),  # Inclusive versus strict bound.
])
def test_changed_constraints_are_rejected(source, target):
    with pytest.raises(ValueError):
        validate_constraints(source, target)


@pytest.mark.parametrize('query,translation', [
    ('GRPO 不使用 SFT 时与 PPO 比较', 'Compare GRPO and PPO when using SFT'),
    ('GRPO 与 PPO 比较', 'Compare GRPO, PPO and BERT'),
    ('LoRA 至少使用 32 个 token', 'LoRA uses at most 32 tokens'),
    ('LoRA 分别使用 32 和 64 个 token', 'LoRA uses 64 and 32 tokens respectively'),
])
def test_bm25_contract_itself_rejects_translation_drift(query, translation):
    with pytest.raises(ValueError):
        english_sparse_query(query, translation)


def test_identifiers_ignore_sentence_punctuation_and_ordinary_compounds():
    assert identifiers('LoRA. GPT-3. BGE-small-en-v1.5.') == identifiers('LoRA: GPT-3: BGE-small-en-v1.5:')
    assert identifiers('self-attention. fine-tuning: low-rank.') == set()
    assert english_sparse_query('LoRA 的 self-attention 和 fine-tuning 方法',
                                'LoRA methods for self attention and fine tuning')


def test_grounded_technical_abbreviations_are_not_invented_models():
    assert english_sparse_query('RAG 的问答评测指标是什么？', 'What is the QA evaluation metric for RAG?')
    with pytest.raises(ValueError):
        english_sparse_query('RAG 的评测指标是什么？', 'What is the QA evaluation metric for RAG?')
    with pytest.raises(ValueError):
        english_sparse_query('RAG 的问答评测指标是什么？', 'What is the BERT QA evaluation metric for RAG?')
