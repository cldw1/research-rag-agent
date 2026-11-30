"""Regression cases extracted from the 48-case real-model execution audit."""

import json
from dataclasses import replace

import pytest

from src.agent.research_agent import ResearchAgent, has_unexecuted_tool_protocol, limit_evidence_chunks
from src.chat_service import ResearchChatService
from src.evaluation.multi_agent import output_diagnostics
from src.llm.provider import Completion,ModelError,ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider,tool_answer
from tests.test_multidoc import collection


def test_single_baseline_exposes_only_complete_scope_body_search(collection):
    r = collection
    provider = FakeProvider(r.config,[Completion(tool_calls=(ToolCall('body','search_research_paper',json.dumps({
        'paper_id':r.retriever.paper_id,'question':'momentum experiment methods'})),)),Completion('Methods [1] [2].')])
    result = ResearchChatService(r.conversations).ask(r.cid,'Compare methods.',provider,r.retriever,'fixed-baseline',
        query_rewrite_policy=QueryRewritePolicy(enabled=False),single_agent_body_only=True,
        single_agent_limits={'max_tool_calls':1,'max_rounds':2})
    tools = provider.requests[0]['tools']
    assert [t['function']['name'] for t in tools]==['search_research_paper']
    assert tools[0]['function']['parameters']['properties']['paper_id']['enum']==[r.retriever.paper_id]
    assert result['evidence_document_ids'] and result['model_calls']==2
    assert output_diagnostics(result)['structurally_usable']


def test_directory_result_is_not_body_evidence_for_a_comparison(collection):
    r = collection
    provider = FakeProvider(r.config,[Completion(tool_calls=(ToolCall('outline','get_paper_outline',json.dumps({
        'paper_id':r.retriever.paper_id})),)),Completion('Unsupported comparison from headings alone.')])
    with pytest.raises(ModelError) as error:
        ResearchChatService(r.conversations).ask(r.cid,'Compare the methods.',provider,r.retriever,'outline-is-not-evidence',
            query_rewrite_policy=QueryRewritePolicy(enabled=False))
    assert error.value.code=='no_evidence'
    assert r.conversations.history(r.cid)[0]['status']=='failed'


def test_baseline_policy_enforces_schema_at_execution_boundary(collection):
    r = collection
    agent = ResearchAgent(FakeProvider(r.config,[]),r.retriever,body_search_only=True)
    for call in [ToolCall('o','get_paper_outline',json.dumps({'paper_id':r.retriever.paper_id})),
                 ToolCall('s','search_research_paper',json.dumps({'paper_id':r.ids[0],'question':'methods'}))]:
        with pytest.raises(ModelError) as error:
            agent._execute(call,set())
        assert error.value.code=='body_search_policy_violation'


@pytest.mark.parametrize('bars',['||','\uff5c\uff5c'])
def test_unexecuted_deepseek_protocol_is_not_saved_as_an_answer(collection,bars):
    r = collection
    protocol=f'<{bars}DSML{bars} calls>\n<{bars}DSML{bars} invoke name="search_research_paper">'
    assert has_unexecuted_tool_protocol(protocol)
    provider = tool_answer(r,answer=protocol)
    with pytest.raises(ModelError) as error:
        ResearchChatService(r.conversations).ask(r.cid,'Explain momentum.',provider,r.retriever,'protocol-'+('wide' if bars!='||' else 'ascii'))
    assert error.value.code=='unexecuted_tool_protocol'
    assert r.conversations.history(r.cid)[0]['status']=='failed'


def test_completed_transport_without_evidence_is_not_structurally_usable():
    result = {'answer':'No retrieved evidence.','evidence_document_ids':[],'invalid_citations':[],'missing_citations':False}
    diagnostics = output_diagnostics(result)
    assert diagnostics['structurally_usable'] is False
    assert diagnostics['structural_issues']==['no_body_evidence']


def expanded_payload():
    from src.generation.context_builder import build_context
    chunks = [{'paper_id':'paper-a' if i<5 else 'paper-b','chunk_id':str(i),
               'text':'Complete evidence sentence '+str(i),'title':'Fixture'} for i in range(7)]
    text,sources = build_context(chunks,max_chars=10000)
    return {'evidence':text,'sources':sources,'context_chars':len(text),'chunk_count':len(sources),
            'selected_document_ids':['paper-a','paper-b'],'covered_document_ids':['paper-a','paper-b'],
            'missing_document_ids':[]}


def test_post_expansion_cap_keeps_whole_blocks_and_updates_coverage():
    from src.agent.research_agent import register_evidence
    from src.agent.citation_registry import GlobalCitationRegistry
    original = expanded_payload()
    capped = limit_evidence_chunks(original)
    assert len(capped['sources'])==capped['chunk_count']==5
    assert len(original['sources'])==7
    assert capped['context_chars']==len(capped['evidence'])
    assert capped['missing_document_ids']==['paper-b']
    assert 'Complete evidence sentence 4' in capped['evidence']
    assert 'Complete evidence sentence 5' not in capped['evidence']
    assert len(register_evidence(capped,GlobalCitationRegistry(),set())['sources'])==5


def test_cap_applies_only_to_controlled_baseline_retrieval(collection,monkeypatch):
    r = collection
    payload = expanded_payload()
    baseline = ResearchAgent(FakeProvider(r.config,[]),r.retriever,body_search_only=True)
    normal = ResearchAgent(FakeProvider(r.config,[]),r.retriever)
    monkeypatch.setattr(baseline.search,'run',lambda *args:payload)
    monkeypatch.setattr(normal.search,'run',lambda *args:payload)
    assert len(baseline._retrieve('q',r.retriever.paper_id)['sources'])==5
    assert len(normal._retrieve('q',r.retriever.paper_id)['sources'])==7
