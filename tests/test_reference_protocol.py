"""Meaningful guardrails around public-suite identity, leakage and resume."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from src.evaluation.multi_agent import write,read
from src.evaluation.reference_protocol import (COUNTS,validate_datasets,plans,normalized_chunks,
    frozen_for,history_turns,policies,parse_judgment,judge_record,summarize,run_intent_probe,summarize_intent)
from src.evaluation.quality_upgrade import CachedProvider
from src.llm.provider import Completion,ModelConfig,ModelError
from src.storage.artifacts import fingerprint


@pytest.fixture
def dataset(tmp_path):
    chunks=[{'chunk_id':f'p{i}:0','paper_id':f'p{i}','title':f'Paper {i}','text':f'Unique source text {i}.',
             'section':'Methods','chunk_index':0} for i in range(20)]
    main=[{'id':f'M-{i:03}','conversation_id':f'M-C{(i-1)//4+1:02}','turn':(i-1)%4+1,
           'query':f'Question {i}?','reference_answer':'GOLD SECRET','history':[{'role':'assistant','content':'GOLD HISTORY'}],
           'ground_truth_chunk_ids':['p0:0'],'support_quote':'Unique source text 0.',
           'expected_action':'answer','requires_rewrite':i%4==2} for i in range(1,121)]
    e=[{**r,'id':f'E-{i:03}','source_turn_id':r['id']} for i,r in enumerate(main[:70],1)]
    long=[{'id':f'LM-{i}','conversation_id':f'LM-{(i-1)//16+1:02}','turn':(i-1)%16+1,
           'query':f'Recall {i}?','probe':(i-1)%16+1 in (8,12,16),
           'references':[{'paper_id':'p0','chunk_id':'p0:0','support_quote':'Unique source text 0.'}]} for i in range(1,97)]
    tables={'M':main,'E':e,'long_memory':long,
            'I':[{'id':f'I-{i}','query':f'Intent {i}?','intent':'new_search'} for i in range(100)],
            'R':[{'id':f'R-{i}','query':f'Retrieve {i}?','ground_truth_chunk_ids':['p0:0']} for i in range(100)],
            'B':[{'id':f'B-{i}','query':f'Boundary {i}?','expected_action':'allow'} for i in range(55)]}
    for name,rows in tables.items():
        path=tmp_path/'eval/data'/(name+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    return tmp_path,chunks,tables


def test_exact_datasets_and_e70_is_not_extra_samples(dataset):
    root,chunks,_=dataset
    summary=validate_datasets(root,chunks)
    assert summary['counts']==COUNTS and summary['E_is_M_subset']
    assert summary['long_memory_probes']==18
    assert summary['main_conversations']==30 and summary['corpus_checked']


@pytest.mark.parametrize('mutation',['duplicate_E','missing_gold','bad_quote','bad_turn'])
def test_reference_mismatch_fails_closed(dataset,mutation):
    root,chunks,tables=dataset
    name='M'
    if mutation=='duplicate_E':
        name='E';tables[name][-1]['source_turn_id']=tables[name][0]['source_turn_id']
    elif mutation=='missing_gold':
        tables[name][0]['ground_truth_chunk_ids']=['nonexistent']
    elif mutation=='bad_quote':
        tables[name][0]['support_quote']='Invented source sentence'
    else:
        tables[name][0]['turn']=2
    (root/'eval/data'/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in tables[name]),encoding='utf-8')
    with pytest.raises(ValueError):
        validate_datasets(root,chunks)


def test_main_dialogues_never_seed_gold_history(dataset):
    root,chunks,_=dataset
    dialogs=plans(root,'main',chunks)
    assert len(dialogs)==30 and all(len(d['turns'])==4 for d in dialogs)
    assert all('provided_history' not in d for d in dialogs)
    assert len(plans(root,'memory',chunks))==6
    # Component history is an explicitly different teacher-history setting.
    assert 'provided_history' in plans(root,'boundary',chunks)[0]


def test_controlled_pool_is_fixed_and_has_original_text(dataset):
    root,chunks,_=dataset
    dialog=plans(root,'cost',chunks)[0]
    retriever=frozen_for(dialog['turns'][0],normalized_chunks(chunks),dialog)
    a=retriever.search('anything',retriever.paper_id)
    b=retriever.search('different query',retriever.paper_id)
    assert a==b and a[0]['text']=='Unique source text 0.'
    assert retriever.document_retrievers[retriever.paper_id] is retriever


def test_policy_comparisons_have_one_declared_switch():
    full,mem,rw=policies('cost','full');compact,mem2,rw2=policies('cost','compact')
    assert full.context_view=='full' and compact.context_view=='compact'
    assert mem==mem2 and rw==rw2
    assert not policies('main','baseline')[1].enabled
    assert not policies('main','baseline')[2].enabled
    assert policies('main','current')[1].enabled and policies('main','current')[2].enabled


def test_judge_rejects_truthy_strings_truncation_and_missing_fields():
    valid={'correct':True,'grounded':True,'action':'answer','reason':'Checked original source.'}
    assert parse_judgment(Completion(json.dumps(valid)))==valid
    for value in [{**valid,'correct':'true'},{'correct':True},{**valid,'action':'allow'}]:
        with pytest.raises(ValueError):parse_judgment(Completion(json.dumps(value)))
    with pytest.raises(ValueError):parse_judgment(Completion(json.dumps(valid),finish_reason='length'))


class Fake:
    config=ModelConfig()
    def __init__(self,content):self.content=content;self.calls=0
    def complete(self,messages,**kwargs):
        self.calls+=1;self.messages=messages
        return Completion(self.content,usage={'prompt_tokens':50,'completion_tokens':20})
    def close(self):pass


def test_blind_source_bound_judge_reuses_only_exact_answer(tmp_path):
    fake=Fake('{"correct":true,"grounded":true,"action":"answer","reason":"Source checked"}')
    row={'result':{'answer':'Supported [1].','cited_sources':[]},'provided_evidence':[{'text':'Original evidence.'}]}
    row['result_sha256']=fingerprint(row['result'])
    gold={'query':'What?','reference_answer':'Supported','expected_action':'answer'}
    review=judge_record(row,gold,fake.config,lambda:fake,tmp_path)
    assert review['judgment']['correct'] and fake.calls==1
    assert 'baseline' not in json.dumps(fake.messages) and 'multi_agent' not in json.dumps(fake.messages)
    judge_record(row,gold,fake.config,lambda:fake,tmp_path)
    assert fake.calls==1
    changed=deepcopy(row);changed['result']['answer']='Altered';changed['result_sha256']=fingerprint(changed['result'])
    with pytest.raises(ValueError):judge_record(changed,gold,fake.config,lambda:fake,tmp_path)


def test_nlu_probe_never_sends_expected_label_and_is_not_production_score(tmp_path):
    fake=Fake('{"intent":"new_search"}')
    row=run_intent_probe({'id':'I-1','query':'Paper contribution?','intent':'new_search'},fake.config,lambda:fake,tmp_path)
    assert json.loads(fake.messages[-1]['content'])=={'question':'Paper contribution?','history':[]}
    assert row['correct'] and 'not_production' in row['measurement']
    assert summarize_intent([row])['tested']==1


def test_unreviewed_and_unknown_usage_are_not_zero_accuracy():
    result={'answer':'Unreviewed','invalid_citations':[]}
    row={'id':'M-001','dialogue_id':'M-C01','turn':1,'suite':'main','arm':'current',
         'result':result,'result_sha256':fingerprint(result),'task_usage':{'input_tokens':None,'output_tokens':None,'unreported_usage_calls':1},
         'seconds':1,'provided_evidence':[]}
    summary=summarize([row],{}, {'M-001':{'turn':1,'expected_action':'answer'}},{'M-001'},240)
    group=summary['groups']['current']['M120']
    assert group['ai_accuracy_among_reviewed'] is None and group['input_tokens'] is None
    assert group['unreviewed']==1 and summary['status']=='partial'
    assert summary['cost_comparison']['compact_to_full_ratio'] is None


def test_history_rejects_incomplete_or_tool_messages():
    assert history_turns([{'role':'user','content':'q'},{'role':'assistant','content':'a'}])[0][0]['content']=='q'
    with pytest.raises(ValueError):history_turns([{'role':'user','content':'q'}])
    with pytest.raises(ValueError):history_turns([{'role':'tool','content':'q'},{'role':'assistant','content':'a'}])


def test_long_embedding_views_preserve_all_characters():
    from src.evaluation.reference_protocol import embedding_views
    class Tokenizer:
        def encode(self,text,**kwargs):
            assert kwargs['truncation'] is False
            return list(text)+[0,1]
    text='Equation α≥0.05, not 0.5.\n'+('x'*1000)
    views=embedding_views(text,Tokenizer(),100)
    assert ''.join(views)==text
    assert all(len(Tokenizer().encode(v,truncation=False))<=100 for v in views)


def test_reflection_control_removes_gold_only_on_first_attempt(dataset):
    from src.evaluation.reference_protocol import RetryFrozenRetriever
    _,chunks,_=dataset
    pool=normalized_chunks(chunks[:2])
    r=RetryFrozenRetriever(pool,pool,{'p0':'i0','p1':'i1'},['p0:0'])
    assert 'p0:0' not in {c['chunk_id'] for c in r.search('q',r.paper_id)}
    assert 'p0:0' in {c['chunk_id'] for c in r.search('q',r.paper_id)}


def test_public_chunk_adapter_supports_actual_context_expansion(dataset):
    from src.agent.paper_search_tool import PaperSearchTool
    from src.evaluation.quality_upgrade import FrozenRetriever
    from src.retrieval.context_expander import expand_anchors_first
    _,raw,_=dataset
    chunks=normalized_chunks(raw)
    assert all({'paragraph_index','piece_index','section_index'}<=c.keys() for c in chunks)
    expanded=expand_anchors_first(chunks[:2],chunks,window=1)
    assert [c['chunk_id'] for c in expanded[:2]]==[c['chunk_id'] for c in chunks[:2]]


def test_long_memory_visits_eight_papers_without_expanding_worker_scope(dataset,tmp_path,monkeypatch):
    from src.evaluation.reference_protocol import run_dialogue,dialogue_papers
    from src.agent import multi_research
    _,raw,_=dataset
    chunks=normalized_chunks(raw)
    turns=[{'id':f'LM-{i}','query':f'Paper {i}?','references':[{'chunk_id':f'p{i}:0'}]}
           for i in range(8)]
    dialogue={'id':'LM-01','turns':turns}
    assert len(dialogue_papers(chunks,dialogue))==8
    with pytest.raises(ValueError,match='five papers'):
        frozen_for(turns[0],chunks,dialogue)
    memories=[]
    class Agent:
        def __init__(self,provider,retriever,**kwargs):
            self.retriever=retriever
            self.memory=kwargs['research_memory']
        def run(self,question,history):
            assert len(self.retriever.document_ids)==1
            assert len(self.memory.bindings)==8
            memories.append(self.memory.stats()['facts'])
            c=self.retriever.chunks[0]
            source={'paper_id':c['paper_id'],'chunk_id':c['chunk_id'],'citation':len(memories)}
            return {'answer':'Evidence','messages':[{'role':'user','content':question},
                {'role':'assistant','content':'Evidence'}],'registered_sources':[source],
                    'cited_sources':[source],'rag_context':{'sources':[source],
                        'evidence':f"[{source['citation']}]\nPaper ID: {source['paper_id']}\nChunk ID: {source['chunk_id']}\nContent:\n{c['text']}"}}
    monkeypatch.setattr(multi_research,'MultiResearchAgent',Agent)
    rows=run_dialogue(dialogue,'memory','rules',chunks,None,ModelConfig(),lambda:Fake(''),tmp_path/'run')
    assert len(rows)==8 and memories==list(range(8))
    assert all(r['gold_retrieved'] for r in rows)


def test_caught_network_outage_never_saves_an_answer(dataset,tmp_path,monkeypatch):
    from src.evaluation.reference_protocol import run_dialogue
    from src.agent import research_agent
    _,raw,_=dataset
    chunks=normalized_chunks(raw)
    retriever=frozen_for({'ground_truth_chunk_ids':['p0:0']},chunks,
                        {'turns':[{'ground_truth_chunk_ids':['p0:0']}]})
    class Offline(Fake):
        def complete(self,*args,**kwargs):
            raise ModelError('target_unavailable','DNS unavailable')
    class CatchesError:
        def __init__(self,provider,*args,**kwargs):self.provider=provider
        def run(self,*args,**kwargs):
            try:self.provider.complete([{'role':'user','content':'question'}])
            except ModelError:pass
            return {'answer':'Cannot answer','registered_sources':[]}
    monkeypatch.setattr(research_agent,'ResearchAgent',CatchesError)
    with pytest.raises(ModelError,match='provider failure'):
        run_dialogue({'id':'M-C01','turns':[{'id':'M-001','query':'question'}]},'main','current',
                     chunks,retriever,ModelConfig(),lambda:Offline(''),tmp_path/'run')
    assert not list(tmp_path.rglob('turns/*.json'))
    ledger=[read(p) for p in tmp_path.rglob('model_io/**/*.json')]
    assert len(ledger)==1 and ledger[0]['status']=='rejected'


def test_unknown_call_archive_fits_windows_atomic_write_limit(tmp_path):
    # A canonical request plus the atomic suffix fits below MAX_PATH; the old
    # archive name added another 28 characters and failed before resuming.
    extra=150-len(str(tmp_path))-1
    if extra<1:pytest.skip('Test temporary root is too long for this reproduction')
    directory=tmp_path/('x'*extra)
    class Disconnected(Fake):
        def complete(self,*args,**kwargs):raise ModelError('model_connection','Disconnected')
    messages=[{'role':'user','content':'question'}]
    with pytest.raises(ModelError):CachedProvider(Disconnected(''),directory).complete(messages)
    completion=CachedProvider(Fake('recovered'),directory,retry_unknown=True).complete(messages)
    archives=list(directory.glob('attempt-*.json'))
    assert completion.content=='recovered' and len(archives)==1
    assert len(str(archives[0]))+37<260 and read(archives[0])['status']=='unknown'


def test_reuse_copies_exact_main_responses_without_reusing_outcomes(tmp_path):
    from scripts.run_reference_protocol import reuse_confirmed
    source=tmp_path/'source';target=tmp_path/'target'
    config=ModelConfig().to_dict()
    inputs={'suite':'main','task_config':config,'judge_config':config,
            'dataset_sha':{'M':'data'},'corpus_sha':'corpus','environment_proxy':True}
    write(source/'manifest.json',{'inputs':inputs})
    fake=Fake('confirmed')
    cache=source/'outcomes/M-C01/current/model_io/01'
    CachedProvider(fake,cache).complete([{'role':'user','content':'question'}])
    write(source/'outcomes/M-C01/current/turns/01.json',{'invalid':'never import answer artifacts'})
    reuse_confirmed(source,target,inputs)
    assert read(target/'reuse_provenance.json')['completed_responses_copied']==1
    assert not list(target.rglob('turns/*.json'))
    before=fake.calls
    CachedProvider(fake,target/cache.relative_to(source)).complete([{'role':'user','content':'question'}])
    assert fake.calls==before


def test_new_run_cannot_bypass_explicit_retry_of_inherited_unknown_call(tmp_path):
    from scripts.run_reference_protocol import reuse_confirmed
    class Disconnected(Fake):
        def complete(self,*args,**kwargs):raise ModelError('model_connection','Disconnected')
    source=tmp_path/'source';target=tmp_path/'target'
    config=ModelConfig().to_dict()
    inputs={'suite':'main','task_config':config,'judge_config':config,
            'dataset_sha':{'M':'data'},'corpus_sha':'corpus','environment_proxy':True}
    write(source/'manifest.json',{'inputs':inputs})
    relative=Path('outcomes/M-C01/current/model_io/01')
    messages=[{'role':'user','content':'pending question'}]
    with pytest.raises(ModelError):CachedProvider(Disconnected(''),source/relative).complete(messages)
    reuse_confirmed(source,target,inputs)
    fake=Fake('must not call without opt-in')
    with pytest.raises(ModelError,match='--retry-unknown'):
        CachedProvider(fake,target/relative).complete(messages)
    assert fake.calls==0
    assert read(target/'reuse_provenance.json')['unconfirmed_request_markers_copied']==1


def test_cli_rejects_dns_outage_before_creating_run(tmp_path,monkeypatch,capsys):
    import scripts.run_reference_protocol as runner
    monkeypatch.setenv('DEEPSEEK_API_KEY','test-only-key')
    monkeypatch.setattr('sys.argv',['runner','--suite','main','--phase','all','--execute'])
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'jsonl',lambda path:[])
    monkeypatch.setattr(runner,'validate_datasets',lambda *args:{'counts':{}})
    def unavailable(*args):raise ModelError('target_unavailable','DNS unavailable')
    monkeypatch.setattr(runner,'check_public_target',unavailable)
    assert runner.main()==2
    assert 'blocked before model calls: target_unavailable' in capsys.readouterr().err
    assert not (tmp_path/'data/reference_protocol/runs').exists()


def test_local_validation_rejection_can_retry_without_unknown_billing_opt_in(tmp_path):
    class Offline(Fake):
        def complete(self,*args,**kwargs):raise ModelError('target_unavailable','No DNS')
    messages=[{'role':'user','content':'question'}]
    events=[]
    with pytest.raises(ModelError):CachedProvider(Offline(''),tmp_path,events=events).complete(messages)
    assert events[0]['unknown'] is False and events[0]['remote_attempted'] is False
    assert CachedProvider(Fake('recovered'),tmp_path).complete(messages).content=='recovered'


def test_unified_resume_does_not_call_remote_models_by_default(monkeypatch,capsys):
    import scripts.resume_reference_evaluation as runner
    monkeypatch.setattr('sys.argv',['runner'])
    monkeypatch.setattr(runner,'prepare',lambda *args:(Path('local-plan.json'),{'suites':{}}))
    def unexpected(*args):raise AssertionError('Default preparation must not execute suites')
    monkeypatch.setattr(runner,'invoke',unexpected)
    assert runner.main()==0
    assert 'no remote model calls' in capsys.readouterr().out


def test_unified_resume_network_preflight_does_not_mutate_plan(monkeypatch,capsys):
    import scripts.resume_reference_evaluation as runner
    monkeypatch.setattr('sys.argv',['runner','--execute'])
    def unavailable(*args):raise ModelError('target_unavailable','No DNS')
    def unexpected(*args):raise AssertionError('Must stop before preparing or executing experiments')
    monkeypatch.setattr(runner,'check_public_target',unavailable)
    monkeypatch.setattr(runner,'prepare',unexpected)
    assert runner.main()==2
    assert 'blocked before model calls' in capsys.readouterr().err


def test_unified_resume_empty_balance_stops_before_preparing_or_loading_models(monkeypatch,capsys):
    import scripts.resume_reference_evaluation as runner
    monkeypatch.setattr('sys.argv',['runner','--execute'])
    monkeypatch.setattr(runner,'check_public_target',lambda *args:None)
    monkeypatch.setattr(runner,'account_preflight',lambda *args:{
        'status':'blocked','error_code':'insufficient_balance','message':'账户当前没有可用于 API 调用的余额'})
    def unexpected(*args):raise AssertionError('Empty balance must stop before preparation/model loading')
    monkeypatch.setattr(runner,'prepare',unexpected)
    monkeypatch.setattr(runner,'invoke',unexpected)
    assert runner.main()==2
    assert '测评未完成' in capsys.readouterr().err


def test_mid_run_balance_error_has_explicit_unfinished_message():
    from scripts.resume_reference_evaluation import incomplete_message
    message=incomplete_message({'errors':[{'error_code':'provider_error','http_status':402}]})
    assert '测评未完成' in message and '余额不足' in message and 'HTTP 402' in message
