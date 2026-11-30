"""Evaluation integrity: repeated block IDs must never turn foreign hits into gold."""

from types import SimpleNamespace

from scripts.evaluate_query_rewrite import live_summary, score_for_paper
from src.evaluation.query_rewrite import aggregate, development_cases


def test_foreign_same_numbered_blocks_are_misses_at_their_original_ranks():
    def chunk(did):
        return {'paper_id': did, 'chunk_id': did + ':c1', 'source_metadata': {
            'spans': [{'block_id': 'b000001', 'char_start': 0, 'char_end': 10}]}}
    foreign, target = chunk('foreign'), chunk('target')
    retriever = SimpleNamespace(chunks=[foreign, target])
    aligned = [{'span': ['b000001', 0, 10]}]
    missed = score_for_paper(retriever, [foreign], 'target', aligned)
    assert missed['hit'] == missed['full_evidence_recall'] == 0
    scored = score_for_paper(retriever, [foreign, target], 'target', aligned)
    assert scored['hit'] == scored['full_evidence_recall'] == 1 and scored['mrr'] == .5
    assert foreign['source_metadata']['spans']  # Scoring cannot mutate stored evidence.


def test_cases_are_only_development_and_histories_contain_no_gold_answer():
    import json
    from pathlib import Path
    dataset = json.loads((Path(__file__).resolve().parents[1] / 'benchmarks/pdf_qa/development.json').read_text(encoding='utf-8'))
    cases = development_cases(dataset)
    assert len(cases) == len({c['case_id'] for c in cases}) == 36
    assert sum(c['requires_history'] for c in cases) == 30
    assert {c['paper_id'] for c in cases} == {'attention', 'rag', 'lora'}
    for case in cases:
        for turn in case['history']:
            assert set(turn[0]) == set(turn[1]) == {'role', 'content'}
            assert turn[1]['content'].startswith('The current topic is ')


def test_aggregate_keeps_scope_group_and_variant_denominators_separate():
    records = [{'scope': 'single_paper', 'group': 'follow_up',
                'variants': {'raw': {'metrics': {'hit': hit}, 'seconds': .1}}} for hit in (0., 1.)]
    values = aggregate(records)
    assert len(values) == 2
    assert all(v['n'] == 2 and v['metrics']['hit'] == .5 for v in values)


def test_failed_connection_is_blocked_without_model_metrics_or_zero_token_claim():
    summary = live_summary([{'status': 'request_failed', 'received_response': False, 'usage': [{}],
        'metadata': {'model_attempts': 1, 'status': 'fallback', 'error_code': 'target_unavailable'}}],
        36, requested=True)
    assert summary['status'] == 'blocked' and summary['received_model_responses'] == 0
    assert not summary['effectiveness_measured'] and not summary['all_cases_completed']
    assert all(value is None for value in summary['known_token_totals'].values())


def test_model_parse_fallback_is_a_real_response_but_not_accepted_rewrite_quality():
    summary = live_summary([{'status': 'completed', 'received_response': True,
        'metadata': {'model_attempts': 1, 'status': 'fallback'},
        'usage': [{'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}]}], 2, requested=True)
    assert summary['status'] == 'partial' and summary['received_model_responses'] == 1
    assert not summary['effectiveness_measured']
    assert summary['known_token_totals']['total_tokens'] == 110


def test_completed_live_population_keeps_skipped_control_separate_from_api_counts():
    summary = live_summary([
        {'status': 'completed', 'received_response': True, 'metadata': {'status': 'rewritten', 'model_attempts': 1},
         'usage': [{'total_tokens': 50}]},
        {'status': 'completed', 'received_response': False, 'metadata': {'status': 'skipped', 'model_attempts': 0}, 'usage': []},
    ], 2, requested=True)
    assert summary['status'] == 'completed' and summary['all_cases_completed']
    assert summary['attempted_model_requests'] == summary['received_model_responses'] == 1
    assert summary['effectiveness_measured']
