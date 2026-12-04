"""Interactive adaptive tool limits and scope-local history, no live API."""
import json
from unittest.mock import Mock

import pytest

from src.agent.context_window import validate_turn
from src.agent.history_tool import HistoryTool, recall_only
from src.agent.loop_policy import AdaptiveLoopBudget
from src.agent.research_agent import ResearchAgent
from src.chat_service import ResearchChatService
from src.llm.provider import Completion, ModelError, ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider, make_resources, tool_answer


NO_REWRITE = QueryRewritePolicy(enabled=False)


@pytest.fixture
def r(tmp_path):
    item = make_resources(tmp_path)
    yield item
    item.store.close()


def call(r, cid, name, **args):
    return Completion(tool_calls=(ToolCall(cid, name, json.dumps({'paper_id':r.document.document_id, **args})),))


def agent(r, responses, **kwargs):
    return ResearchAgent(FakeProvider(r.config, responses), r.retriever,
        document_reading=True, query_rewrite_policy=NO_REWRITE, **kwargs)


def test_budget_classification_and_hard_limit():
    assert AdaptiveLoopBudget('What is momentum?',1,False).initial == 2
    assert AdaptiveLoopBudget('上一轮的回答呢？',1,True).initial == 3
    assert AdaptiveLoopBudget('Compare the two papers.',2,False).initial == 4
    assert AdaptiveLoopBudget('逐步推导公式',1,False).initial == 4
    b = AdaptiveLoopBudget('momentum',1,False)
    for _ in range(8):
        b.attempted = b.limit
        b.extend_if_needed(successful=0, covered=0, document_count=1)
    assert b.limit == 4 and len(b.extensions) == 2


def test_early_stop_does_not_spend_budget(r):
    a = agent(r, [call(r,'m','read_section',section='Methods'), Completion('Momentum uses an update [1].')])
    result = a.run('Explain momentum.')
    assert result['tool_budget']['attempted'] == 1 and result['model_calls'] == 2
    assert result['tool_budget']['initial_limit'] == 2


def test_recovery_extends_budget_after_two_failed_tools(r):
    a = agent(r, [call(r,'a','read_section',section='missing'), call(r,'b','locate_formula',formula='99'),
                  call(r,'c','read_section',section='Methods'), Completion('Momentum uses an update [1].')])
    result = a.run('Explain momentum.')
    assert [t['status'] for t in result['tool_calls']] == ['failed','failed','completed']
    assert result['tool_budget']['final_limit'] == 3 and result['tool_budget']['extensions'] == ['no_usable_result']
    assert result['tool_budget']['attempted'] == 3 and result['model_calls'] == 4
    validate_turn(result['messages'])


def test_duplicate_tool_is_not_dispatched_and_counts_as_attempt(r):
    a = agent(r, [call(r,'a','read_section',section='Methods'), call(r,'b','read_section',section='Methods'),
                  Completion('Momentum uses an update [1].')])
    a._execute = Mock(wraps=a._execute)
    result = a.run('Explain momentum.')
    assert result['tool_calls'][1]['error_code'] == 'duplicate_tool_call'
    assert a._execute.call_count == 1 and result['tool_budget']['executed'] == 1
    assert result['tool_budget']['attempted'] == 2 and result['tool_budget']['duplicate_calls'] == 1
    assert a.provider.requests[-1]['tools'] is None
    validate_turn(result['messages'])


def test_complex_batch_has_hard_cap_and_paired_overflow(r):
    batch = tuple(call(r,str(i),name,**args).tool_calls[0] for i,(name,args) in enumerate([
        ('read_section',{'section':'Methods'}), ('read_section',{'section':'Results'}),
        ('get_document_profile',{}), ('get_paper_outline',{}), ('search_research_paper',{'question':'momentum'})]))
    a = agent(r,[Completion(tool_calls=batch), Completion('Momentum uses an update [1].')])
    result = a.run('Derive the momentum equation.')
    assert result['tool_budget']['initial_limit'] == 4 and result['tool_budget']['attempted'] == 4
    assert result['tool_budget']['executed'] == 4
    assert result['tool_calls'][-1]['error_code'] == 'tool_budget_exceeded'
    assert a.provider.requests[-1]['tools'] is None
    validate_turn(result['messages'])


def test_history_recall_from_persisted_turn_without_fresh_citations(r):
    cid = r.conversations.create(r.document.document_id,r.config)
    service = ResearchChatService(r.conversations)
    service.ask(cid,'Explain momentum.',tool_answer(r),r.retriever,'first',query_rewrite_policy=NO_REWRITE)
    model = FakeProvider(r.config,[call(r,'recall','search_conversation_history',question='first turn'),
        Completion('We discussed momentum.')])
    result = service.ask(cid,'What did we discuss in the first turn?',model,r.retriever,'recall',
        document_reading=True, query_rewrite_policy=NO_REWRITE)
    assert result['answer_kind'] == 'conversation_recall' and not result['missing_citations']
    assert result['cited_sources'] == [] and result['evidence_document_ids'] == []
    assert result['tool_calls'][0]['matched_turns'] == 1
    payload = json.loads(result['messages'][2]['content'])
    assert payload['matches'][0]['question_excerpt'] == 'Explain momentum.'
    assert payload['history_only'] and 'sources' not in payload
    assert r.conversations.history(cid)[-1]['status'] == 'completed'


def test_history_is_not_evidence_for_paper_question(r):
    history = [[{'role':'user','content':'What is momentum?'},{'role':'assistant','content':'Old answer [1].'}]]
    a = agent(r,[call(r,'h','search_conversation_history',question='momentum'), Completion('A paper claim.')])
    with pytest.raises(ModelError) as err:
        a.run('What is momentum?',history)
    assert err.value.code == 'no_evidence'
    assert not a.registry.get_all_sources()


def test_archive_outside_projected_window_and_scope_validation(r):
    old = [{'role':'user','content':'Earliest discussion about momentum'}, {'role':'assistant','content':'Old answer.'}]
    recent = [{'role':'user','content':'Experiment'}, {'role':'assistant','content':'New answer.'}]
    a = agent(r,[call(r,'h','search_conversation_history',question='earliest turn'), Completion('Momentum.')],
        history_archive=[(1,old),(30,recent)])
    result = a.run('What did we discuss in the first turn?',[recent])
    assert json.loads(result['messages'][2]['content'])['matches'][0]['turn_number'] == 1
    with pytest.raises(ModelError):
        a.history_tool.search_conversation_history('foreign','momentum')


def test_history_excerpt_is_bounded_and_chinese_recall():
    h = HistoryTool('scope',max_bytes=1500)
    h.turns = [(1,[{'role':'user','content':'动量'*1000},{'role':'assistant','content':'结论'*1000}])]
    payload = h.search_conversation_history('scope','最早的问题')
    assert payload['matches'][0]['excerpt_truncated']
    assert len(json.dumps(payload,ensure_ascii=False).encode('utf-8')) <= 1500
    assert recall_only('上一轮我问了什么？') and not recall_only('上一轮提到的公式怎么推导？')


def test_oversized_result_does_not_register_unsent_evidence(r):
    a = agent(r,[call(r,'a','read_section',section='Methods'), call(r,'b','read_section',section='Results'),
                 Completion('Momentum uses an update [1].')])
    execute = a._execute
    def oversized(tool_call, sent):
        payload = execute(tool_call,sent)
        if tool_call.id == 'b':
            payload['note'] = 'x' * 50000
        return payload
    a._execute = oversized
    result = a.run('Explain momentum.')
    assert result['tool_calls'][1]['error_code'] == 'tool_context_budget_exceeded'
    assert result['tool_budget']['context_limited'] and not result['invalid_citations']
    first_sources = json.loads(result['messages'][2]['content'])['sources']
    assert result['registered_sources'] == first_sources
    assert all(source['section'] == 'Methods' for source in first_sources)
    validate_turn(result['messages'])


def test_scope_change_excludes_prior_turn_from_recall_archive(r):
    from src.ingestion.structured_chunker import ChunkConfig
    cid = r.conversations.create(r.document.document_id,r.config)
    service = ResearchChatService(r.conversations)
    service.ask(cid,'Explain momentum.',tool_answer(r),r.retriever,'first',query_rewrite_policy=NO_REWRITE)
    other = r.store.ingest(b'# Results\n\nExperiment measures time.', 'other.md').document
    r.store.build_index(other.document_id,r.model,r.profile,r.counter,ChunkConfig(strategy='structure'))
    retriever = r.store.load_retriever(other.document_id,r.model,r.profile)
    r.conversations.update_documents(cid,[other.document_id])
    model = FakeProvider(r.config,[Completion(tool_calls=(ToolCall('h','search_conversation_history',
        json.dumps({'paper_id':other.document_id,'question':'first turn'})),)), Completion('No matching history in the current scope.')])
    result = service.ask(cid,'What did we discuss in the first turn?',model,retriever,'recall',document_reading=True,
                         agent_mode='auto', adaptive_routing=True)
    assert result['tool_calls'][0]['matched_turns'] == 0
    assert json.loads(result['messages'][2]['content'])['matches'] == []
    assert result['query_rewrite']['reason'] == 'conversation_recall'
    assert result['intent_routing']['reason'] == 'explicit_history_recall'
    assert result['model_calls'] == 2
