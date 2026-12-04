"""Regression coverage for the opt-in scheduling candidate, without model API calls."""
import json
from pathlib import Path

from src.agent.context_window import validate_turn
from src.agent.research_agent import ResearchAgent
from src.agent.tool_scheduling import EvidenceFirstBudget,EvidenceFirstSchedule
from src.evaluation.tool_loop_benchmark import prepare_corpus
from src.ingestion.structured_chunker import ByteBudgetCounter
from src.llm.provider import Completion,ModelConfig,ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from src.storage.embedding_profile import EmbeddingProfile
from tests.chat_helpers import FixtureEmbedding,FakeProvider,make_resources


def test_shortlist_only_offers_relevant_metadata_and_history():
    schedule=EvidenceFirstSchedule('What is the calibration slope on page 2?',1,False)
    assert 'read_pages' in schedule.names() and 'search_research_paper' in schedule.names()
    assert 'get_document_profile' not in schedule.names() and 'search_conversation_history' not in schedule.names()
    assert 'locate_table' not in schedule.names() and 'locate_formula' not in schedule.names()
    assert EvidenceFirstSchedule('Who authored this document?',1,False,profile_only=True).names()=={'get_document_profile'}
    assert EvidenceFirstSchedule('What did we discuss in the first turn?',1,True,recall_only=True).names()=={'search_conversation_history'}
    assert 'search_multiple_documents' in EvidenceFirstSchedule('Compare runtime',2,False).names()
    assert 'search_multiple_documents' not in EvidenceFirstSchedule('Compare runtime',6,False).names()


def test_progressive_budget_extends_only_for_evidence_gap():
    b=EvidenceFirstBudget('Compare the methods',2,False)
    assert b.initial==2
    b.attempted=2
    b.extend_if_needed(successful=1,covered=2,document_count=2)
    assert b.limit==2
    b.extend_if_needed(successful=1,covered=2,document_count=2,missing={'results'},relevant=False)
    assert b.limit==2
    b.extend_if_needed(successful=1,covered=1,document_count=2)
    assert b.limit==3 and b.extensions==['missing_document_coverage']
    b.attempted=3
    b.extend_if_needed(successful=1,covered=2,document_count=2,missing={'results'})
    assert b.limit==4 and b.extensions[-1]=='missing_requested_evidence'


def test_replay_actual_t17_batch_prioritizes_results_and_pairs_original_calls(tmp_path):
    dataset=json.loads((Path(__file__).resolve().parents[1]/'benchmarks/tool_loop/cases.json').read_text(encoding='utf-8'))
    model,counter=FixtureEmbedding(),ByteBudgetCounter()
    profile=EmbeddingProfile('fixture','v1',3,counter.identity,512)
    store,ids=prepare_corpus(dataset,tmp_path,model,counter,profile)
    try:
        did=ids['a']
        retriever=store.load_scoped_retriever([did],model,profile)
        def call(cid,name,**args):
            return ToolCall(cid,name,json.dumps({'paper_id':did,**args}))
        first=(call('outline','get_paper_outline'),call('profile','get_document_profile'))
        second=tuple(call(str(i),'read_section',section=s) for i,s in enumerate(('1 Overview','2 Methods','3 Results','4 Limitations')))
        provider=FakeProvider(ModelConfig(max_output_tokens=600),[Completion(tool_calls=first),Completion(tool_calls=second),Completion('Alder error 0.018 [1].')])
        provider.requires_tool_definitions_for_history=True
        agent=ResearchAgent(provider,retriever,document_reading=True,deterministic_reading=False,
            tool_schedule='evidence_first_v2',query_rewrite_policy=QueryRewritePolicy(enabled=False))
        case=next(c for c in dataset['cases'] if c['id']=='T17')
        result=agent.run(case['question'])
        trace={t['tool_call_id']:t for t in result['tool_calls']}
        assert trace['profile']['error_code']=='tool_not_selected'
        assert trace['1']['status']==trace['2']['status']=='completed'
        assert trace['0']['status']==trace['3']['status']=='failed'
        assert result['tool_budget']['attempted']==3 and result['tool_budget']['final_limit']==3
        assert not result['tool_schedule']['missing_cues']
        assert {s['section'] for s in result['registered_sources']} >= {'2 Methods','3 Results'}
        initial_names={s['function']['name'] for s in provider.requests[0]['tools']}
        assert 'get_document_profile' not in initial_names and len(initial_names)<11
        assert all('get_paper_outline' in {s['function']['name'] for s in req['tools']} for req in provider.requests)
        validate_turn(result['messages'])
        assert [m['tool_call_id'] for m in result['messages'] if m['role']=='tool']==['outline','profile','0','1','2','3']
    finally:
        store.close()


def test_ordinary_query_exposes_few_tools_and_stops_early(tmp_path):
    r=make_resources(tmp_path)
    try:
        call=ToolCall('body','search_research_paper',json.dumps({'paper_id':r.document.document_id,'question':'momentum'}))
        provider=FakeProvider(r.config,[Completion(tool_calls=(call,)),Completion('Momentum updates position [1].')])
        a=ResearchAgent(provider,r.retriever,document_reading=True,tool_schedule='evidence_first_v2',
            query_rewrite_policy=QueryRewritePolicy(enabled=False))
        result=a.run('Explain momentum.')
        assert result['tool_budget']['initial_limit']==result['tool_budget']['final_limit']==2
        assert result['tool_budget']['attempted']==1 and result['model_calls']==2
        assert result['tool_schedule']['exposed_tool_counts']==[2,2]
    finally:
        r.store.close()
