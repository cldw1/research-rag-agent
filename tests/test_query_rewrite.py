"""Offline rewrite contracts and real persisted chat/retrieval integration."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.agent.context_window import ByteTokenEstimator, validate_turn
from src.agent.research_agent import ResearchAgent
from src.chat_service import ResearchChatService
from src.embedding import MODEL_NAME, MULTILINGUAL_MODEL
from src.llm.control import CancellationToken, GenerationCancelled
from src.llm.provider import Completion, ModelError, ModelEvent, ToolCall
from src.retrieval.evidence_retry import EvidenceRetryPolicy
from src.retrieval.query_rewrite import QueryRewritePolicy, parse_rewrite, prepare_rewrite
from src.retrieval.session import RetrievalSession
from tests.chat_helpers import FakeProvider, make_resources
from web.presentation import readable_trace


HISTORY = [[{'role': 'user', 'content': 'Explain the momentum method.'},
            {'role': 'assistant', 'content': 'The momentum method updates position [1].'}]]


def rewritten(query, sparse=None, **kwargs):
    return Completion(json.dumps({'standalone_query': query, 'sparse_query_en': sparse}, ensure_ascii=False), **kwargs)


@pytest.fixture
def resource(tmp_path):
    r = make_resources(tmp_path / 'catalog')
    yield r
    r.store.close()


def test_rewrite_reads_only_bounded_portable_history_and_not_tool_or_provider_state(resource):
    history = [[{'role': 'user', 'content': 'old topic'},
                {'role': 'assistant', 'content': 'old answer'}]] * 8
    history += [[{**HISTORY[0][0], 'reference_context': 'PRIVATE PASSAGE'},
                 {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call'}],
                  'provider_state': {'content': 'PRIVATE SIGNATURE'}},
                 {'role': 'tool', 'content': 'PRIVATE TOOL'}, HISTORY[0][-1]]]
    messages, meta = prepare_rewrite('What are its limitations?', history, resource.retriever,
                                     resource.config, QueryRewritePolicy())
    serialized = json.dumps(messages)
    assert all(secret not in serialized for secret in ('PRIVATE PASSAGE', 'PRIVATE SIGNATURE', 'PRIVATE TOOL'))
    data = json.loads(messages[-1]['content'].split('\n', 1)[1])
    assert len(data['recent_conversation']) == meta['history_turns'] <= 3
    assert ByteTokenEstimator().count(messages) == meta['input_estimate'] <= meta['input_budget']


@pytest.mark.parametrize('question,history,policy,reason', [
    ('What is momentum?', HISTORY, QueryRewritePolicy(), 'standalone'),
    ('What are its limitations?', [], QueryRewritePolicy(), 'no_history'),
    ('What are its limitations?', HISTORY, QueryRewritePolicy(enabled=False), 'disabled'),
    ('What are its limitations?', HISTORY, QueryRewritePolicy(input_budget=512), 'rewrite_budget_exceeded'),
])
def test_skips_unneeded_or_unavailable_rewrites(resource, question, history, policy, reason):
    messages, meta = prepare_rewrite(question, history, resource.retriever, resource.config, policy)
    assert messages is None and meta['reason'] == reason and meta['model_attempts'] == 0


@pytest.mark.parametrize('query', [
    'Compare its accuracy at 16 tokens.',  # loses numeric constraint
    'Compare its accuracy at 32 and 999 tokens, without SFT.',  # invents digits
    'Compare its accuracy at 32 tokens, without PPO.',  # drops identifier
    'Compare its accuracy at 32 tokens using SFT.',  # loses negation
    'Its accuracy at 32 tokens without SFT.',  # loses comparison
    'Compare PPO accuracy at 32 tokens without SFT.',  # adds an unsupported identifier
])
def test_rejects_constraint_drift(resource, query):
    question = 'Compare its accuracy at 32 tokens without SFT.'
    messages, _ = prepare_rewrite(question, HISTORY, resource.retriever, resource.config, QueryRewritePolicy())
    with pytest.raises(ValueError):
        parse_rewrite(rewritten(query).content, question, messages, QueryRewritePolicy())


@pytest.mark.parametrize('text', [
    'Here is the answer.', '{}', '[]',
    '{"standalone_query":"momentum","sparse_query_en":null,"paper_id":"outside"}',
    '{"standalone_query":123,"sparse_query_en":null}',
    '{"standalone_query":"momentum","sparse_query_en":"unexpected translation"}',
])
def test_rejects_non_queries_and_extra_authority_fields(resource, text):
    messages, _ = prepare_rewrite('What are its limitations?', HISTORY, resource.retriever,
                                  resource.config, QueryRewritePolicy())
    with pytest.raises(ValueError):
        parse_rewrite(text, 'What are its limitations?', messages, QueryRewritePolicy())


def test_english_translation_preserves_identifiers_and_numeric_dates(resource):
    question = 'GRPO 在 2026 年 11 月的实验是否不使用 SFT？'
    messages, meta = prepare_rewrite(question, [], resource.retriever, resource.config, QueryRewritePolicy())
    assert meta['english_lexical_required'] and meta['history_turns'] == 0
    good = 'Do GRPO experiments in 2026 month 11 not use SFT?'
    assert parse_rewrite(rewritten(question, good).content, question, messages,
                         QueryRewritePolicy(), english_required=True) == (question, good)
    for bad in ('GRPO experiments without SFT in November 2026?', 'Experiments without SFT in 2026 month 11?'):
        with pytest.raises(ValueError):
            parse_rewrite(rewritten(question, bad).content, question, messages,
                          QueryRewritePolicy(), english_required=True)


def test_english_query_does_not_inherit_unrelated_history_and_chinese_corpus_is_not_translated(resource):
    messages, _ = prepare_rewrite('独立的新话题是什么？', HISTORY, resource.retriever,
                                  resource.config, QueryRewritePolicy())
    assert json.loads(messages[-1]['content'].split('\n', 1)[1])['recent_conversation'] == []
    chinese = Mock(chunks=[{'text': '这是中文科研论文中的方法说明。' * 20}])
    messages, _ = prepare_rewrite('介绍研究方法', [], chinese, resource.config, QueryRewritePolicy())
    assert messages is None


@pytest.mark.parametrize('tools', [False, True])
def test_follow_up_uses_standalone_query_but_persists_original_and_counts_usage(resource, tools):
    question, query = 'What are its limitations?', 'What are the limitations of the momentum method?'
    config = replace(resource.config, supports_tools=tools)
    cid = resource.conversations.create(resource.document.document_id, config)
    service = ResearchChatService(resource.conversations)
    service.ask(cid, 'Explain momentum.', FakeProvider(config, [
        *([Completion(tool_calls=(ToolCall('old', 'search_research_paper', json.dumps({
            'paper_id': resource.document.document_id, 'question': 'momentum'})),))] if tools else []),
        Completion('Momentum updates position [1].')]), resource.retriever, 'first')
    responses = [rewritten(query, usage={'prompt_tokens': 50, 'completion_tokens': 10})]
    if tools:
        responses.append(Completion(tool_calls=(ToolCall('next', 'search_research_paper', json.dumps({
            'paper_id': resource.document.document_id, 'question': question})),)))
    responses.append(Completion('The source does not report limitations [1].'))
    provider = FakeProvider(config, responses)
    search = Mock(wraps=resource.retriever.search)
    resource.retriever.search = search
    events = []
    result = service.ask(cid, question, provider, resource.retriever, 'second', on_event=events.append)
    assert search.call_args.kwargs['query'] == query
    assert result['question'] == result['messages'][0]['content'] == question
    assert result['query_rewrite']['retrieval_query'] == query
    assert result['model_calls'] == len(responses) == len(result['request_usage'])
    assert result['request_usage'][0]['prompt_tokens'] == 50
    assert resource.conversations.history(cid)[1]['result']['query_rewrite'] == result['query_rewrite']
    validate_turn(result['messages'])
    assert result['cited_numbers'] == [1] and events[0]['kind'] == 'rewrite_start'
    assert readable_trace(result)['stages'][0]['details'][1]['value'] == query
    unused = FakeProvider(config, [])
    assert service.ask(cid, question, unused, resource.retriever, 'second') == result
    assert unused.requests == []


@pytest.mark.parametrize('embedding_name', [MODEL_NAME, MULTILINGUAL_MODEL])
def test_lexical_query_obeys_embedding_profile_and_never_leaks_into_another_request(resource, embedding_name):
    question, sparse = 'momentum 方法如何更新位置？', 'How does the momentum method update position?'
    config = replace(resource.config, supports_tools=False)
    lexical_scores = Mock(wraps=resource.retriever.bm25.get_scores)
    resource.retriever.bm25.get_scores = lexical_scores
    resource.model.encode = Mock(wraps=resource.model.encode)
    resource.model.rag_embedding_name = embedding_name
    provider = FakeProvider(config, [rewritten(question, sparse), Completion('Position is updated [1].')])
    agent = ResearchAgent(provider, resource.retriever)
    result = agent.run(question)
    assert 'how' in lexical_scores.call_args.args[0]
    expected_dense = question if embedding_name == MULTILINGUAL_MODEL else sparse
    assert expected_dense in resource.model.encode.call_args.args[0][0]
    assert (sparse in resource.model.encode.call_args.args[0][0]) == (embedding_name == MODEL_NAME)
    assert agent.retriever.snapshot()['body_searches'][0]['lexical_translation_applied']
    assert result['query_rewrite']['sparse_query_en'] == sparse
    assert RetrievalSession(resource.retriever)._lexical_pair is None
    agent.retriever.search('different topic', resource.retriever.paper_id)
    assert lexical_scores.call_args.args[0] == ['different', 'topic']
    assert 'different topic' in resource.model.encode.call_args.args[0][0]
    assert sparse not in resource.model.encode.call_args.args[0][0]


@pytest.mark.parametrize('failure', [Completion('bad json'), ModelError('model_timeout', 'private provider detail'),
                                     rewritten('word ' * 400), rewritten('momentum', finish_reason='length')])
def test_bad_or_oversized_rewrites_fall_back_without_storing_exception_text(resource, failure):
    config = replace(resource.config, supports_tools=False)
    provider = FakeProvider(config, [failure, Completion('Evidence [1].')])
    result = ResearchAgent(provider, resource.retriever).run('What are its limitations?', HISTORY)
    assert result['query_rewrite']['status'] == 'fallback'
    assert result['rag_context']['question'] == 'What are its limitations?'
    assert result['model_calls'] == 2 and len(result['request_usage']) == 2
    assert 'private provider detail' not in json.dumps(result)


def test_cancelled_rewrite_never_falls_back_or_searches(resource):
    token = CancellationToken()
    provider = FakeProvider(resource.config, [])
    def cancel(*args, **kwargs):
        token.cancel()
        raise RuntimeError('socket closed')
    provider.complete = cancel
    resource.retriever.search = Mock()
    with pytest.raises(GenerationCancelled):
        ResearchAgent(provider, resource.retriever).run('What are its limitations?', HISTORY, cancellation=token)
    resource.retriever.search.assert_not_called()


def test_streaming_hides_rewrite_json_from_answer_deltas(resource):
    config = replace(resource.config, supports_tools=False, stream=True)
    provider = FakeProvider(config, [rewritten('What are the momentum method limitations?')])
    def stream(*args, **kwargs):
        yield ModelEvent('text_delta', text='Evidence [1].')
        yield ModelEvent('completed', completion=Completion('Evidence [1].'))
    provider.stream_complete = stream
    events = []
    result = ResearchAgent(provider, resource.retriever).run('What are its limitations?', HISTORY,
                                                           on_event=events.append)
    assert [e['text'] for e in events if e['kind'] == 'text_delta'] == ['Evidence [1].']
    assert result['model_calls'] == 2 and len(provider.requests) == 1


def test_retry_uses_the_same_rewritten_question(resource):
    config = replace(resource.config, supports_tools=False)
    query = 'What are the momentum method limitations?'
    provider = FakeProvider(config, [rewritten(query), Completion('Insufficient evidence [1].')])
    agent = ResearchAgent(provider, resource.retriever)
    result = agent.run('What are its limitations?', HISTORY)
    from src.agent.evidence_retry import apply_evidence_retry
    from src.retrieval.evidence_retry import prepare_evidence_retry
    import src.agent.evidence_retry as retry_module
    original = retry_module.prepare_evidence_retry
    try:
        retry_module.prepare_evidence_retry = Mock(wraps=prepare_evidence_retry)
        apply_evidence_retry(agent, result, HISTORY, EvidenceRetryPolicy(enabled=True))
        assert retry_module.prepare_evidence_retry.call_args.args[1] == query
    finally:
        retry_module.prepare_evidence_retry = original
