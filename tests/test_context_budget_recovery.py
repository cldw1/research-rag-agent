"""Oversized provenance must not prevent reading the original evidence."""

import json
from dataclasses import replace

import pytest

from src.agent.context_window import SlidingWindow, validate_turn
from src.agent.research_agent import ResearchAgent
from src.agent.tool_context import compact_tool_messages
from src.llm.provider import Completion, ModelError, ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider, make_resources


def exchange(evidence='The effect is NOT established; p < 0.05 is conditional.'):
    payload={'tool_name':'search_research_paper','evidence':evidence,'sources':[
        {'citation':1,'paper_id':'a','chunk_id':'c','title':'Paper','page_number':3,
         'source_metadata':{'spans':[{'bbox':[1,2,3,4]}]*1000},'persistent_index_id':'index'}]}
    return [{'role':'user','content':'Explain the paper.'},
        {'role':'assistant','content':None,'tool_calls':[{'id':'call','type':'function','function':{'name':'search_research_paper','arguments':'{}'}}]},
        {'role':'tool','tool_call_id':'call','content':json.dumps(payload)}]


def test_compaction_keeps_exact_evidence_ids_and_pairs_without_mutating_storage():
    original=exchange();before=json.dumps(original)
    view,saved=compact_tool_messages(original)
    assert saved>10000 and json.dumps(original)==before
    raw=json.loads(original[-1]['content']);small=json.loads(view[-1]['content'])
    assert small['evidence']==raw['evidence']
    assert small['sources'][0]['citation']==1 and small['sources'][0]['chunk_id']=='c'
    assert small['sources'][0]['page_number']==3
    assert 'source_metadata' not in small['sources'][0]
    validate_turn(view,complete=False)


def test_real_agent_recovers_and_preserves_full_citation_provenance(tmp_path):
    r=make_resources(tmp_path/'library')
    try:
        for c in r.retriever.chunks:
            c['source_metadata']={'spans':[{'bbox':[1,2,3,4],'block_id':'source'}]*1000}
        config=replace(r.config,context_window=12000,stream=False)
        provider=FakeProvider(config,[Completion(tool_calls=(ToolCall('search','search_research_paper',json.dumps({
            'paper_id':r.document.document_id,'question':'momentum experiment'})),)),Completion('Momentum uses a position update [1].')])
        agent=ResearchAgent(provider,r.retriever,query_rewrite_policy=QueryRewritePolicy(enabled=False))
        result=agent.run('Explain the methods.')
        assert result['context_recovery'] and len(provider.requests)==2
        assert all(s['input_estimate']<=s['input_budget'] for s in result['context_selections'])
        stored=next(m for m in result['messages'] if m['role']=='tool')
        sent=next(m for m in provider.requests[-1]['messages'] if m['role']=='tool')
        assert json.loads(stored['content'])['evidence']==json.loads(sent['content'])['evidence']
        assert 'source_metadata' in json.loads(stored['content'])['sources'][0]
        assert 'source_metadata' in result['registered_sources'][0]
        assert 'source_metadata' not in json.loads(sent['content'])['sources'][0]
        validate_turn(result['messages'])
    finally:r.store.close()


def test_evidence_that_still_exceeds_budget_is_never_silently_cut(tmp_path):
    r=make_resources(tmp_path/'library')
    try:
        provider=FakeProvider(replace(r.config,context_window=4000),[])
        agent=ResearchAgent(provider,r.retriever)
        messages=exchange('Do not drop this condition. '*4000)
        with pytest.raises(ModelError) as error:agent._select_context([],messages)
        assert error.value.code=='context_budget_exceeded'
        assert error.value.context_budget['input_estimate']>error.value.context_budget['input_budget']
        assert not provider.requests and len(json.loads(messages[-1]['content'])['evidence'])>50000
    finally:r.store.close()


def test_arbitrary_json_and_document_text_are_not_reinterpreted_as_metadata():
    messages=exchange()
    messages[-1]['content']=json.dumps({'tool_name':'other_tool','sources':[{'source_metadata':'must stay'}],'evidence':'original'})
    view,saved=compact_tool_messages(messages)
    assert view==messages and saved==0


def test_failed_turn_projects_real_code_and_unknown_usage_without_sdk_text(tmp_path):
    from web.workspace import Workspace
    from src.llm.provider import ModelConfig
    r=make_resources(tmp_path/'library')
    w=Workspace(r.store.root,embedding_loader=lambda:(r.model,r.counter,r.profile))
    try:
        cid=r.conversations.create(r.document.document_id,ModelConfig(),'Failed request')
        jid=w.store.add('chat',{'question':'Explain the methods.'},cid)
        tid,_=r.conversations.begin(cid,'Explain the methods.',ModelConfig(),jid)
        r.conversations.fail(cid,tid,'context_budget_exceeded')
        w.store.update(jid,'error',error='PRIVATE_SDK_EXCEPTION',result={'error_code':'context_budget_exceeded',
            'context_budget':{'input_estimate':40000,'input_budget':30756}})
        value=w.session(cid);turn=value['turns'][0]
        assert turn['error_code']=='context_budget_exceeded' and '上下文预算' in turn['error']
        assert turn['error_details']['input_estimate']==40000
        assert 'PRIVATE_SDK_EXCEPTION' not in json.dumps(value)
        assert value['metrics']['usage']['untracked_turns']==1
        assert value['metrics']['usage']['total_tokens'] is None
    finally:w.close();r.store.close()


def test_unknown_failure_codes_do_not_expose_raw_error_details():
    from web.errors import turn_error
    code,message=turn_error('sdk-secret-code','failed')
    assert code=='generation_failed' and 'secret' not in message
