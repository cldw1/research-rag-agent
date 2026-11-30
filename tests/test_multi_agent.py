"""Real SQLite/FAISS integration, scripted model protocol (no paid API calls)."""

import json
from dataclasses import replace
from threading import Barrier, Lock

import pytest

from src.agent.multi_runtime import AgentRuntime, BudgetProvider, MultiAgentPolicy, select_agent_mode
from src.chat_service import ResearchChatService
from src.llm.control import CancellationToken, GenerationCancelled
from src.llm.provider import Completion, ModelError, ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider
from tests.test_multidoc import collection


def setup_models(r, *, root=None, fail_document=None, fail_summary_document=None, barrier=None, token=None):
    plan = Completion(json.dumps({'tasks': [{'document_id': did, 'focus': 'Compare methods'} for did in r.ids]}))
    parent = FakeProvider(r.config, root or [plan, Completion('Momentum [1]; control group [2].'),
        Completion('{"supported":true,"issues":[]}')])
    clients, lock = [], Lock()

    class Worker:
        config = r.config
        supports_required_tools = True
        closed = False

        def __init__(self):
            self.requests = []
            with lock:
                clients.append(self)

        def close(self):
            self.closed = True

        def complete(self, messages, **kwargs):
            self.requests.append(messages)
            did = next(d for d in r.ids if f'document {d}.' in messages[0]['content'])
            if len(self.requests) == 1:
                if barrier:
                    barrier.wait(timeout=5)
                if token:
                    token.cancel()
                    token.check()
                if did == fail_document:
                    raise ModelError('worker_fixture_failed', 'fixture')
                return Completion(tool_calls=(ToolCall('search', 'search_research_paper',
                    json.dumps({'paper_id': did, 'question': 'momentum experiment methods'})),),
                    usage={'prompt_tokens': 10, 'completion_tokens': 5})
            if did == fail_summary_document:
                raise ModelError('worker_summary_failed', 'fixture')
            return Completion('Supported paper evidence [1].', usage={'prompt_tokens':20,'completion_tokens':5})

    return parent, Worker, clients


def ask(r, parent, factory, **kwargs):
    return ResearchChatService(r.conversations).ask(r.cid, 'Compare the methods across papers.', parent,
        r.retriever, 'multi-test', agent_mode='multi', provider_factory=factory,
        query_rewrite_policy=QueryRewritePolicy(enabled=False), **kwargs)


def test_independent_workers_parallel_citations_history_and_checkpoint(collection):
    r = collection
    parent, factory, clients = setup_models(r, barrier=Barrier(2))
    events = []
    result = ask(r, parent, factory, on_event=events.append)
    assert result['agent_mode'] == 'multi'
    assert result['multi_agent']['answer_status'] == 'verified'
    assert result['model_calls'] == 7  # plan + 2 * (search request + summary) + synthesis + verification
    assert result['invalid_citations'] == []
    assert {s['paper_id'] for s in result['cited_sources']} == set(r.ids)
    assert [s['paper_id'] for s in result['cited_sources']] == r.ids
    assert len(result['retrieval_settings']['body_searches']) == 2
    assert len(clients) == 2 and all(c.closed and len(c.requests) == 2 for c in clients)
    assert all(e['kind'] != 'text_delta' for e in events)
    saved = r.conversations.history(r.cid)[0]
    assert saved['status'] == 'completed'
    assert len(saved['messages']) == 2  # worker/native tool transcripts stay outside parent history
    journal = json.loads((r.store.root / 'agent_runs' / (result['multi_agent']['run_id'] + '.json')).read_text(encoding='utf-8'))
    assert journal['status'] == 'completed' and len(journal['tasks']) == 2
    assert all(c['status'] == 'completed' for c in journal['calls'])
    again = ask(r, parent, factory)
    assert again['answer'] == result['answer'] and len(clients) == 2


def test_invalid_plan_cannot_expand_scope(collection):
    r = collection
    parent, factory, _ = setup_models(r, root=[Completion(json.dumps({'tasks': [
        {'document_id': r.outside.document_id, 'focus': 'Steal evidence'}]})),
        Completion('Momentum [1]; control group [2].'), Completion('{"supported":true,"issues":[]}')])
    result = ask(r, parent, factory)
    assert {s['paper_id'] for s in result['registered_sources']} == set(r.ids)
    assert any(e['stage']=='plan' and e['status']=='fallback' for e in result['multi_agent']['events'])


def test_new_multi_agent_turn_reuses_saved_citation_numbers(collection):
    r = collection
    parent, factory, _ = setup_models(r)
    first = ask(r, parent, factory)
    parent2, factory2, _ = setup_models(r)
    second = ResearchChatService(r.conversations).ask(r.cid, 'Compare the methods across papers.', parent2,
        r.retriever, 'second-turn', agent_mode='multi', provider_factory=factory2,
        query_rewrite_policy=QueryRewritePolicy(enabled=False))
    key = lambda result: {(s['paper_id'],s['chunk_id']):s['citation'] for s in result['registered_sources']}
    assert key(first) == key(second)
    assert len(r.conversations.history(r.cid)) == 2


def test_failed_worker_is_explicit_missing_document(collection):
    r = collection
    parent, factory, _ = setup_models(r, fail_document=r.ids[1], root=[Completion('{}'),
        Completion('Momentum [1]. Evidence for the second paper is missing.'),
        Completion('{"supported":true,"issues":[]}')])
    result = ask(r, parent, factory)
    assert result['missing_document_ids'] == [r.ids[1]]
    assert result['multi_agent']['tasks'][1]['status'] == 'failed'
    assert any(c['status']=='unknown' for c in result['multi_agent']['calls'])


def test_worker_summary_failure_preserves_actual_body_evidence(collection):
    r = collection
    parent, factory, _ = setup_models(r, fail_summary_document=r.ids[1])
    result = ask(r, parent, factory)
    assert result['multi_agent']['tasks'][1]['status'] == 'partial'
    assert result['multi_agent']['tasks'][1]['sources']
    assert not result['missing_document_ids']
    assert result['multi_agent']['answer_status'] == 'verified'


def test_structural_check_rejects_omitted_paper_even_if_verifier_says_supported(collection):
    r = collection
    parent, factory, _ = setup_models(r, root=[Completion('{}'), Completion('Momentum alone [1].'),
        Completion('{"supported":true,"issues":[]}')])
    result = ask(r, parent, factory, multi_agent_policy=MultiAgentPolicy(max_model_calls=8))
    assert result['multi_agent']['answer_status'] == 'abstained'
    assert result['multi_agent']['verification'][0]['supported'] is False


def test_rejected_draft_repaired_once_and_reverified(collection):
    r = collection
    parent, factory, _ = setup_models(r, root=[Completion('{}'), Completion('Unsupported claim [1].'),
        Completion('{"supported":false,"issues":["unsupported claim"]}'),
        Completion('Momentum [1]; control group [2].'), Completion('{"supported":true,"issues":[]}')])
    result = ask(r, parent, factory)
    assert result['multi_agent']['answer_status'] == 'verified'
    assert len(result['multi_agent']['verification']) == 2
    assert result['model_calls'] == 9


def test_unknown_citations_fail_closed_at_shared_budget(collection):
    r = collection
    parent, factory, _ = setup_models(r, root=[Completion('{}'), Completion('Invented [999].'),
        Completion('{"supported":true,"issues":[]}')])
    result = ask(r, parent, factory, multi_agent_policy=MultiAgentPolicy(max_model_calls=8))
    assert result['multi_agent']['answer_status'] == 'abstained'
    assert '999' not in result['answer'] and result['invalid_citations'] == []
    assert result['model_calls'] <= 8


def test_cancellation_does_not_commit_partial_turn(collection):
    r = collection
    token = CancellationToken()
    parent, factory, clients = setup_models(r, token=token)
    with pytest.raises(GenerationCancelled):
        ask(r, parent, factory, cancellation=token)
    assert r.conversations.history(r.cid)[0]['status'] != 'completed'
    assert all(c.closed for c in clients)


def test_routing_is_explicit_bounded_and_preserves_single_agent(collection):
    r = collection
    choose = lambda mode, q, config=r.config: select_agent_mode(mode, q, r.retriever, config, lambda:None, MultiAgentPolicy())
    assert choose('auto', 'Explain momentum.') == 'single'
    assert choose('auto', 'Compare the methods.') == 'multi'
    assert choose('auto', '比较两篇论文的方法') == 'multi'
    assert choose('single', 'Compare methods.') == 'single'
    assert choose('auto', 'Compare methods.', replace(r.config,supports_tools=False)) == 'single'
    with pytest.raises(ModelError):
        choose('multi', 'Compare methods.', replace(r.config,supports_tools=False))


def test_atomic_budget_reserves_completion_calls_and_unknown_usage(tmp_path):
    runtime = AgentRuntime(MultiAgentPolicy(max_model_calls=8), checkpoint_dir=tmp_path)
    try:
        for _ in range(5):
            runtime.begin_call('worker', reserve=3)
        with pytest.raises(ModelError, match='budget'):
            runtime.begin_call('worker', reserve=3)
        for _ in range(3):
            runtime.begin_call('final', reserve=0)
        with pytest.raises(ModelError):
            runtime.begin_call('final', reserve=0)
        assert len(runtime.state['calls']) == 8
        assert all(c['usage']=={} for c in runtime.state['calls'])
    finally:
        runtime.close('failed')


def test_failed_verification_and_failed_repair_never_publish_draft(collection):
    r = collection
    parent, factory, _ = setup_models(r, root=[Completion('{}'), Completion('UNSAFE DRAFT [1].'),
        Completion('{"supported":false,"issues":["unsupported"]}'),
        Completion('UNSAFE REPAIR [1].'), Completion('{"supported":false,"issues":["still unsupported"]}')])
    result = ask(r, parent, factory)
    assert result['multi_agent']['answer_status'] == 'abstained'
    assert 'UNSAFE' not in result['answer']
    assert all('UNSAFE' not in m['content'] for m in result['messages'])
    assert result['model_calls'] == 9


def test_expired_run_does_not_start_another_remote_call(tmp_path):
    runtime = AgentRuntime(MultiAgentPolicy(), checkpoint_dir=tmp_path)
    runtime._expire()
    try:
        with pytest.raises(ModelError) as error:
            runtime.begin_call('worker', reserve=3)
        assert error.value.code == 'agent_deadline'
        assert runtime.state['calls'] == []
    finally:
        runtime.close('failed')


def test_web_worker_mode_settings_progress_and_saved_projection_without_http(collection):
    from web.workspace import Workspace
    r = collection
    parent, worker_factory, clients = setup_models(r)
    parent.close = lambda: None
    first = True

    def factory(config, key):
        nonlocal first
        if first:
            first = False
            return parent
        return worker_factory()

    w = Workspace(r.store.root, embedding_loader=lambda:(r.model,r.counter,r.profile), provider_factory=factory)
    try:
        # This fixture exercises the historical whole-answer verifier protocol.
        settings = w.configure('browser', {'agent_mode':'multi', 'stream':False, 'api_key':'private-fixture-key', 'claim_audit':False})
        assert settings['agent_mode']=='multi' and 'private-fixture-key' not in json.dumps(settings)
        with pytest.raises(ValueError):
            w.configure('browser', {'agent_mode':'unbounded'})
        job = w.submit('chat', {'question':'Compare the methods across papers.'}, session_id=r.cid, setting=w.settings('browser'))
        future = w.futures.get(job['id'])
        if future:
            future.result(timeout=15)
        assert w.public_job(job['id'])['status']=='completed'
        result = r.conversations.history(r.cid)[0]['result']
        w.present_result(r.cid, result)
        assert result['multi_agent']['answer_status']=='verified'
        assert len(clients)==2
        assert 'private-fixture-key' not in json.dumps(result)
        from web.presentation import readable_trace, usage_summary
        assert any(stage['name']=='证据核验' for stage in readable_trace(result)['stages'])
        assert usage_summary(result)['call_count']==7
    finally:
        w.close()
