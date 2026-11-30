"""Full offline A/B/C/D execution with real storage, and strict recorded replay."""

import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.evaluation.multi_agent import (RecordingProvider, ReplayProvider, read, write, summarize,
                                       verify_manifest, usage_metrics)
from src.llm.provider import Completion, ModelError, ToolCall
from src.storage.artifacts import fingerprint
from tests.chat_helpers import FakeProvider
from tests.test_multidoc import collection


def test_normalized_protocol_replay_rejects_unknown_requests_and_changed_files(tmp_path):
    from src.llm.provider import ModelConfig
    config = ModelConfig()
    raw = FakeProvider(config,[Completion('Known answer.',usage={'prompt_tokens':2,'completion_tokens':3})])
    raw.close = lambda:None
    recorder = RecordingProvider(raw,tmp_path)
    messages = [{'role':'user','content':'Question'}]
    recorder.complete(messages,tools=None,tool_choice=None)
    replay = ReplayProvider(config,tmp_path)
    assert replay.complete(messages,tools=None,tool_choice=None).content=='Known answer.'
    with pytest.raises(ModelError) as error:
        replay.complete([{'role':'user','content':'Changed'}],tools=None,tool_choice=None)
    assert error.value.code=='replay_miss'
    path = next(tmp_path.glob('*.json'))
    record = read(path)
    record['response']['content']='tampered'
    write(path,record)
    with pytest.raises(ValueError,match='changed'):
        ReplayProvider(config,tmp_path)


def test_unreported_usage_is_unknown_and_verifier_is_not_accuracy():
    rows = [{'question_id':'q1','variant':'D','status':'completed','seconds':2.,'model_calls':7,
             'result_sha256':'one','verification':'verified','input_tokens':None,'output_tokens':None}]
    summary = summarize(rows)
    assert summary['variants']['D']['human_quality']['answer_correct'] is None
    assert summary['variants']['D']['verifier_acceptance']==1.
    assert summary['variants']['D']['input_tokens'] is None
    assert usage_metrics([{}])=={'input_tokens':None,'output_tokens':None,'unreported_usage_calls':1}
    review = {'question_id':'q1','variant':'D','result_sha256':'different','human_reviewed':True,'reviewer':'fixture reviewer',
              'answer_correct':True,'citation_supported':True,'ownership_correct':True,'missing_information_correct':True}
    with pytest.raises(ValueError,match='exact'):
        summarize(rows,[review])
    review['result_sha256']='one'
    assert summarize(rows,[review])['variants']['D']['human_quality']['answer_correct']==1.


def test_manifest_refuses_mixed_experiments(tmp_path):
    identity = {'code':'one','model':'fixture','corpus':'fixed'}
    write(tmp_path/'manifest.json',{'identity':fingerprint(identity),'inputs':identity})
    verify_manifest(tmp_path,identity)
    with pytest.raises(ValueError,match='changed'):
        verify_manifest(tmp_path,{**identity,'code':'two'})


def test_batch_runner_executes_all_variants_and_replays_without_network(collection,tmp_path,monkeypatch):
    from scripts.run_multi_agent_benchmark import execute
    from src.storage.backup import create_backup,restore_backup
    from src.storage.document_store import LocalDocumentStore
    from src.storage.conversations import ConversationStore
    from src.chat_service import ResearchChatService
    from src.agent.research_memory import MemoryPolicy
    from src.llm import factory,provider
    from src import embedding
    r = collection
    baseline, run = tmp_path/'baseline', tmp_path/'experiment'
    create_backup(r.store,tmp_path/'backup')
    restore_backup(tmp_path/'backup',baseline/'catalog')
    write(baseline/'summary.json',{'embedding_profile':r.profile.to_dict(),
        'builds':[{'paper_id':p,'document_id':did} for p,did in zip(('a','b'),r.ids)]})
    write(baseline/'alignments.json',[])
    monkeypatch.setenv('DEEPSEEK_API_KEY','fixture-not-a-real-key')
    monkeypatch.setattr(provider,'check_public_target',lambda *a,**k:None)
    monkeypatch.setattr(embedding,'load_embedding_resources',lambda **k:(r.model,r.counter,r.profile))
    config = replace(r.config,max_output_tokens=1200,temperature=0)

    class Model:
        def __init__(self,config):
            self.config=config
        def close(self):
            pass
        def complete(self,messages,tools=None,tool_choice=None):
            system = messages[0]['content']
            if system.startswith('Plan research'):
                data = json.loads(messages[-1]['content'])
                return Completion(json.dumps({'tasks':[{'document_id':d['document_id'],'focus':'Compare methods'} for d in data['documents']]}))
            if 'independent evidence verifier' in system:
                return Completion('{"supported":true,"issues":[]}')
            did = re.search(r'restricted to document ([^. ]+)\.',system)[1]
            if tools and messages[-1]['role']!='tool':
                return Completion(tool_calls=(ToolCall('search','search_research_paper',json.dumps({
                    'paper_id':did,'question':'momentum experiment methods'})),),usage={'prompt_tokens':10,'completion_tokens':5})
            return Completion('Momentum [1]; control group [2].' if did.startswith('scope_') else 'Paper evidence [1].',
                              usage={'prompt_tokens':20,'completion_tokens':5})

    monkeypatch.setattr(factory,'create_provider',lambda config,key:Model(config))
    cases = [{'question_id':'fixture-1','question':'Compare the methods across papers.',
              'targets':[{'paper_id':'a'},{'paper_id':'b'}]}]
    args = SimpleNamespace(retrieval_run=baseline,variants=list('ABCD'),max_calls=16,retry_failed=False,retry_unknown=False)
    identity = {'model':config.to_dict()}
    execute(args,run,cases,identity,lambda sources,*args:{'document_presence':len({s['paper_id'] for s in sources})/2})
    records = [read(run/'records'/('fixture-1-'+variant+'.json')) for variant in 'ABCD']
    assert all(r['status']=='completed' for r in records)
    assert [r['model_calls'] for r in records]==[2,1,6,7]
    workflow=read(run/'answers/fixture-1-B.json')
    coordinated=read(run/'answers/fixture-1-D.json')
    assert workflow['multi_agent']['evidence_selection']['version']=='round_robin'
    assert coordinated['multi_agent']['evidence_selection']['version']=='query-coverage-v1'
    for task in coordinated['multi_agent']['initial_tasks']:
        assert task['search_queries'] and task['evidence_ranking']
        assert {m['chunk_id'] for m in task['evidence_ranking']}=={s['chunk_id'] for s in task['sources']}
    assert not summarize(records)['variants']['D']['human_reviewed_cases']
    # Run D's normalized protocol again with a strictly offline provider factory.
    directory = next((run/'model_io'/'fixture-1-D').iterdir())
    player = ReplayProvider(config,directory)
    store = LocalDocumentStore(run/'catalog')
    try:
        conversations = ConversationStore(store)
        cid = conversations.create(r.ids,config)
        scoped = store.load_scoped_retriever(r.ids,r.model,r.profile)
        result = ResearchChatService(conversations).ask(cid,cases[0]['question'],player,scoped,'replayed',
            agent_mode='multi',provider_factory=player.clone,memory_policy=MemoryPolicy(enabled=False))
        assert result['multi_agent']['answer_status']=='verified'
        assert result['answer']==read(run/'answers/fixture-1-D.json')['answer']
    finally:
        store.close()
