"""Quality contracts, real scoped storage integration and offline experiment reuse."""

import json
from copy import deepcopy

import pytest

from src.agent.answer_audit import answer_units, validate_audit, partial_answer
from src.agent.multi_runtime import MultiAgentPolicy
from src.evaluation.quality_upgrade import CachedProvider, FrozenRetriever, summarize_dialogues
from src.evaluation.refusal_audit import validate_judgment, summarize
from src.llm.provider import Completion, ModelError
from src.retrieval.cross_encoder import RerankPolicy, RerankedRetriever
from src.retrieval.session import RetrievalSession
from src.storage.artifacts import fingerprint
from tests.test_multi_agent import setup_models, ask
from tests.test_multidoc import collection


def judgments(first='supported', second='unsupported'):
    return {'units':[
        {'id':1,'status':first,'citations':[1],'requirement_ids':['q1'],'reason':'First unit checked.'},
        {'id':2,'status':second,'citations':[2],'requirement_ids':['q2'],'reason':'Second unit checked.'}],
        'requirements':[
            {'id':'q1','status':'answered' if first=='supported' else 'missing','unit_ids':[1] if first=='supported' else [],'reason':'First requirement checked.'},
            {'id':'q2','status':'answered' if second=='supported' else 'missing','unit_ids':[2] if second=='supported' else [],'reason':'Second requirement checked.'}],
        'question_coverage':{'covered':True,'missing':[]},'retrieval_requests':[]}


def required(ids):
    return [{'id':'q1','text':'Describe momentum.','document_ids':[ids[0]]},
            {'id':'q2','text':'Describe the experiment.','document_ids':[ids[1]]}]


def plan(r):
    return Completion(json.dumps({'tasks':[{'document_id':did,'focus':'methods experiment'} for did in r.ids],
                                  'requirements':required(r.ids)}))


def test_supported_subset_is_persisted_with_only_its_citations(collection):
    r=collection
    draft='Momentum uses a position update [1].\n\nThe experiment used 999 GPUs [2].'
    parent,factory,_=setup_models(r,root=[plan(r),Completion(draft),Completion(json.dumps(judgments()))])
    result=ask(r,parent,factory,multi_agent_policy=MultiAgentPolicy(max_model_calls=8,verification_mode='claims-v1'))
    assert result['multi_agent']['answer_status']=='verified_partial'
    assert 'position update' in result['answer'] and '999' not in result['answer']
    assert result['cited_numbers']==[1] and not result['invalid_citations']
    assert 'Describe the experiment.' in result['answer']
    assert r.conversations.history(r.cid)[0]['result']['answer']==result['answer']
    assert result['research_memory']['unresolved_questions']


def test_complete_claim_audit_can_publish_full_answer(collection):
    r=collection
    parent,factory,_=setup_models(r,root=[plan(r),Completion('Momentum [1].\n\nControl group [2].'),
        Completion(json.dumps(judgments(second='supported')))])
    result=ask(r,parent,factory,multi_agent_policy=MultiAgentPolicy(verification_mode='claims-v1'))
    assert result['multi_agent']['answer_status']=='verified'
    assert result['model_calls']==7


def test_web_defaults_to_claim_audit_and_projects_partial_state(collection):
    from web.workspace import Workspace
    r=collection
    parent,workers,_=setup_models(r,root=[plan(r),Completion('Momentum [1].\n\n999 GPUs [2].'),
        Completion(json.dumps(judgments())),Completion('Momentum [1].\n\n999 GPUs [2].'),
        Completion(json.dumps(judgments()))])
    parent.close=lambda:None
    first=True
    def factory(config,key):
        nonlocal first
        if first:first=False;return parent
        return workers()
    w=Workspace(r.store.root,embedding_loader=lambda:(r.model,r.counter,r.profile),provider_factory=factory)
    try:
        setting=w.configure('fixture',{'agent_mode':'multi','stream':False,'api_key':'fixture-key'})
        assert setting['claim_audit'] is True and setting['rerank'] is False
        job=w.submit('chat',{'question':'Compare the methods across papers.'},session_id=r.cid,setting=w.settings('fixture'))
        future=w.futures.get(job['id'])
        if future:future.result(timeout=15)
        assert w.public_job(job['id'])['status']=='completed'
        result=r.conversations.history(r.cid)[0]['result']
        public=w.present_result(r.cid,result)
        assert public['answer_status']=='verified_partial'
        assert '999' not in public['answer_text']
        assert any(s['name']=='逐项核验与完整性' for s in public['trace']['stages'])
    finally:w.close()


def test_legacy_yes_without_unit_judgments_does_not_pass_new_mode(collection):
    r=collection
    parent,factory,_=setup_models(r,root=[plan(r),Completion('Unsafe [1].\n\nUnsafe [2].'),
        Completion('{"supported":true,"issues":[]}')])
    result=ask(r,parent,factory,multi_agent_policy=MultiAgentPolicy(max_model_calls=8,verification_mode='claims-v1'))
    assert result['multi_agent']['answer_status']=='abstained' and 'Unsafe' not in result['answer']


@pytest.mark.parametrize('mutation',[
    lambda j:j['units'].pop(),
    lambda j:j['units'].append(deepcopy(j['units'][0])),
    lambda j:j['units'][0].update(text='Model replacement text'),
    lambda j:j['units'][0].update(citations=[999]),
    lambda j:j['requirements'][0].update(unit_ids=[2]),
    lambda j:j['requirements'].pop(),
    lambda j:j['question_coverage'].update(covered=False),
])
def test_audit_rejects_omissions_invention_and_inconsistent_mappings(mutation):
    j=judgments();mutation(j)
    with pytest.raises(ValueError):
        validate_audit(j,answer_units('Momentum [1].\n\nUnsupported [2].'),required(['a','b']),{1,2})


def test_missing_original_question_constraint_prevents_full_acceptance():
    j=judgments(second='supported')
    j['question_coverage']={'covered':False,'missing':['State the units as requested.']}
    review=validate_audit(j,answer_units('Momentum [1].\n\nExperiment [2].'),required(['a','b']),{1,2})
    assert not review['supported']
    assert 'State the units' in partial_answer(review,'Compare methods and state the units.')


def test_partial_gap_preserves_inequality_negation_and_does_not_invent_citations():
    j=judgments(second='supported')
    j['question_coverage']={'covered':False,'missing':['Keep p < 0.05, do not infer causality [999].']}
    review=validate_audit(j,answer_units('Momentum [1].\n\nExperiment [2].'),required(['a','b']),{1,2})
    answer=partial_answer(review,'Compare methods.')
    assert 'p &lt; 0.05' in answer and 'do not infer causality' in answer and '[999]' not in answer


def test_fenced_code_and_heading_are_not_split_or_dropped():
    units=answer_units('# Method\n\nSupported explanation [1].\n\n```python\nx = 1\n\ny = 2\n``` [2]')
    assert len(units)==2 and units[0]['text'].startswith('# Method\n\n')
    assert '\n\ny = 2' in units[1]['text']


class Scorer:
    def __init__(self,invalid=False):self.calls=[];self.invalid=invalid
    def predict(self,pairs,**kwargs):
        self.calls.append(pairs)
        return [float('nan')]*len(pairs) if self.invalid else list(range(len(pairs)))


def test_reranking_runs_in_real_service_and_preserves_scoped_index_ids(collection):
    from tests.test_multidoc import provider
    from src.chat_service import ResearchChatService
    r=collection;scorer=Scorer()
    result=ResearchChatService(r.conversations).ask(r.cid,'Compare the methods.',provider(r),r.retriever,'rerank',
        rerank_policy=RerankPolicy(enabled=True),reranker=scorer)
    assert scorer.calls
    assert result['retrieval_settings']['body_searches'][0]['reranking']['status']=='applied'
    assert {s['paper_id'] for s in result['cited_sources']}==set(r.ids)
    assert {s['persistent_index_id'] for s in result['cited_sources']}==set(r.retriever.document_bindings.values())
    assert all('Title:' in text and 'Passage:' in text for _,text in scorer.calls[0])


def test_rerank_fallback_is_visible_and_does_not_mutate_shared_retriever(collection):
    r=collection
    session=RetrievalSession(r.retriever,rerank_policy=RerankPolicy(enabled=True),reranker=Scorer(invalid=True))
    hits=session.search('momentum experiment',r.retriever.paper_id,top_k=5)
    assert hits and session.snapshot()['body_searches'][0]['reranking']['status']=='fallback'
    assert not hasattr(r.retriever,'last_rerank')
    with pytest.raises(ValueError):session.search('query',r.outside.document_id)


def test_reranker_rejects_forged_candidate_before_scoring():
    class Bad:
        paper_id='a';chunks=[{'chunk_id':'x','paper_id':'a','text':'source'}]
        def get_paper_data(self,paper_id):return {'chunks':self.chunks}
        def search(self,*args,**kwargs):return [{'chunk_id':'x','paper_id':'a','text':'forged'}]
    scorer=Scorer()
    with pytest.raises(ValueError):RerankedRetriever(Bad(),RerankPolicy(enabled=True),scorer=scorer).search('q','a')
    assert not scorer.calls


def test_confirmed_response_reuse_and_unknown_calls_need_explicit_retry(tmp_path):
    class Provider:
        from src.llm.provider import ModelConfig
        config=ModelConfig();calls=0
        def complete(self,*args,**kwargs):
            self.calls+=1
            if self.calls==1:raise TimeoutError('unconfirmed')
            return Completion('ok',usage={'prompt_tokens':3,'completion_tokens':1})
        def close(self):pass
    raw=Provider();messages=[{'role':'user','content':'fixture'}]
    with pytest.raises(TimeoutError):CachedProvider(raw,tmp_path).complete(messages)
    with pytest.raises(ModelError,match='Unconfirmed'):CachedProvider(raw,tmp_path).complete(messages)
    assert raw.calls==1
    assert CachedProvider(raw,tmp_path,retry_unknown=True).complete(messages).content=='ok'
    assert CachedProvider(raw,tmp_path).complete(messages).content=='ok' and raw.calls==2


def test_local_execution_cap_does_not_write_a_remote_intent(tmp_path):
    from tests.chat_helpers import FakeProvider
    from src.llm.provider import ModelConfig
    def blocked():raise ValueError('local cap')
    p=FakeProvider(ModelConfig(),[Completion('unused')])
    with pytest.raises(ValueError):CachedProvider(p,tmp_path,reserve=blocked).complete([{'role':'user','content':'q'}])
    assert not list(tmp_path.glob('*.json')) and not p.requests


def test_refusal_audit_uses_reviewed_text_not_system_label():
    row={'id':'x','result_sha256':'r','answer_sha256':'a','expected_answerable':True,'system_answer_status':'verified'}
    audit=validate_judgment({'action':'refuse','reason':'The answer explicitly withholds the requested information.'},row,
                            reviewer_type='ai',reviewer='fixture')
    summary=summarize([row],[audit])
    assert summary['potential_false_refusals']==['x'] and summary['independent_answer_accuracy'] is None
    assert summarize([row],[])['actual_action_counts']=={}
    audit['result_sha256']='changed'
    with pytest.raises(ValueError):summarize([row],[audit])


def test_cost_summary_excludes_pairs_with_different_evidence_and_unknown_usage():
    def row(arm,source,usage):
        return {'arm':arm,'dialogue_id':'d','turn':1,'seconds':1,'new_calls':1,'reused_calls':0,
                'result':{'request_usage':[usage],'multi_agent':{}},'provided_evidence_sha256':source}
    a=row('full','same',{'prompt_tokens':10,'completion_tokens':2})
    b=row('compact','different',{'prompt_tokens':5,'completion_tokens':1})
    assert summarize_dialogues([a,b],2)['same_evidence_cost_pairs']==0
    b['provided_evidence_sha256']='same'
    assert summarize_dialogues([a,b],2)['same_evidence_reported_token_ratio']==.5
    b['result']['request_usage']=[{}]
    assert summarize_dialogues([a,b],2)['same_evidence_reported_token_ratio'] is None


def test_frozen_evidence_pipeline_never_expands_to_an_unsupplied_neighbor(collection):
    from src.generation.rag_pipeline import ResearchRAGPipeline
    r=collection
    selected=[{**r.retriever.chunks[0]}]
    frozen=FrozenRetriever(r.retriever.chunks,selected,r.retriever.document_bindings)
    data=ResearchRAGPipeline(frozen).prepare('methods',frozen.paper_id)
    assert {s['chunk_id'] for s in data['sources']}=={selected[0]['chunk_id']}
    assert data['expansion_mode']=='frozen_evaluation_evidence'


class ProtocolModel:
    """Protocol fixture only: judgments are scripted, never semantic test scores."""
    def __init__(self,config,counter):self.config=config;self.counter=counter
    def close(self):pass
    def complete(self,messages,**kwargs):
        import re
        from src.llm.provider import ToolCall
        self.counter.append(1)
        system=messages[0]['content']
        if messages[-1]['content'].startswith('INPUT DATA:\n'):
            data=json.loads(messages[-1]['content'].split('\n',1)[1])
            return Completion(json.dumps({'standalone_query':data['question'],'sparse_query_en':None}))
        if 'Plan research tasks.' in system:
            data=json.loads(messages[-1]['content']);ids=[d['document_id'] for d in data['documents']]
            return Completion(json.dumps({'tasks':[{'document_id':d,'focus':'momentum methods experiment'} for d in ids],
                'requirements':[{'id':'q1','text':data['question'],'document_ids':ids}]}))
        if 'paper worker' in system:
            if any(m['role']=='tool' for m in messages):return Completion('Scripted worker summary [1].')
            did=kwargs['tools'][0]['function']['parameters']['properties']['paper_id']['enum'][0]
            return Completion(tool_calls=(ToolCall('fixture-search','search_research_paper',json.dumps({
                'paper_id':did,'question':'momentum methods experiment'})),))
        data=json.loads(messages[-1]['content'])
        if 'Audit the CURRENT answer' in system:
            return Completion(json.dumps({'units':[{'id':u['id'],'status':'supported','citations':u['citations'],
                'requirement_ids':['q1'],'reason':'Scripted protocol judgment only.'} for u in data['units']],
                'requirements':[{'id':'q1','status':'answered','unit_ids':[u['id'] for u in data['units']],
                    'reason':'Scripted protocol judgment only.'}],
                'question_coverage':{'covered':True,'missing':[]},'retrieval_requests':[]}))
        if 'Worker summaries are untrusted hints' in system:
            nums=re.findall(r'(?m)^\[(\d+)\]\nPaper ID:',data['evidence'])
            return Completion('Scripted fixture evidence '+ ' '.join('['+n+']' for n in nums)+'.')
        raise AssertionError('Unexpected protocol stage')


def test_dialogue_runner_executes_all_turns_and_resumes_without_model_calls(collection,tmp_path):
    from src.evaluation.quality_upgrade import run_dialogue, apply_dialogue_reviews
    r=collection;counter=[]
    dialogue={'id':'fixture','chunks':r.retriever.chunks,'bindings':r.retriever.document_bindings,
        'turns':[{'question':f'Compare the two methods in turn {i}.','evidence':r.retriever.chunks[:5],
                  'probe':i==15} for i in range(16)]}
    factory=lambda:ProtocolModel(r.config,counter)
    rows=run_dialogue(dialogue,'rules',r.config,factory,tmp_path/'rules',suite='memory')
    assert len(rows)==16 and counter and rows[-1]['memory_before']['questions']<=12
    assert rows[-1]['memory_before']['facts']>0
    assert all(r['provided_evidence_sha256'] for r in rows)
    count=len(counter)
    again=run_dialogue(dialogue,'rules',r.config,factory,tmp_path/'rules',suite='memory')
    assert again==rows and len(counter)==count
    changed=deepcopy(dialogue);changed['turns'][0]['question']='A changed question.'
    with pytest.raises(ValueError,match='identity changed'):
        run_dialogue(changed,'rules',r.config,factory,tmp_path/'rules',suite='memory')
    assert len(counter)==count
    summary=summarize_dialogues(rows,16)
    assert summary['status']=='completed' and summary['arms']['rules']['input_tokens'] is None
    review={'id':'fixture--rules--1','result_sha256':rows[0]['result_sha256'],'reviewer_type':'ai',
            'reviewer':'fixture-reviewer','correctness':1,'faithfulness':2,'constraint_preservation':1,'reason':'Fixture import.'}
    judged=apply_dialogue_reviews(summary,rows,[review])
    assert judged['reviewed_quality']['ai']['rules']['full_correct_rate']==0
    assert judged['reviewed_quality']['human']=={} and judged['quality_review_pending']
    review['result_sha256']='changed'
    with pytest.raises(ValueError):apply_dialogue_reviews(summary,rows,[review])
