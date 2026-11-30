"""Research-memory, targeted-retrieval, durable-resume and evaluation acceptance."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.agent.multi_runtime import MultiAgentPolicy
from src.agent.research_memory import MemoryPolicy, ResearchMemory
from src.chat_service import ResearchChatService
from src.llm.provider import Completion, ModelError
from src.retrieval.query_rewrite import QueryRewritePolicy, parse_rewrite, prepare_rewrite
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import RunCheckpoint, list_checkpoints
from tests.chat_helpers import FakeProvider
from tests.test_multi_agent import setup_models
from tests.test_multidoc import collection


QUESTION = 'Compare the methods across papers.'


def request(r, provider, factory, rid='initial', **kwargs):
    return ResearchChatService(r.conversations).ask(r.cid, QUESTION, provider, r.retriever, rid,
        agent_mode='multi', provider_factory=factory, query_rewrite_policy=QueryRewritePolicy(enabled=False), **kwargs)


def interrupted(r):
    root, factory, _ = setup_models(r, root=[Completion('{}'), ModelError('request_failed','fixture')])
    with pytest.raises(ModelError):
        request(r,root,factory)
    checkpoint = next((r.store.root/'agent_runs').glob('*.json'))
    state = json.loads(checkpoint.read_text(encoding='utf-8'))
    assert len(state['tasks'])==2 and len(state['calls'])==6
    return state['run_id']


def test_memory_persists_original_evidence_and_never_stores_answer_as_fact(collection):
    r = collection
    root, factory, _ = setup_models(r)
    result = request(r,root,factory)
    memory = result['research_memory']
    chunks = {(c['paper_id'],c['chunk_id']):c for c in r.retriever.chunks}
    assert memory['facts']
    assert all(f['text']==chunks[(f['document_id'],f['chunk_id'])]['text'] for f in memory['facts'])
    assert all(f['index_id']==r.retriever.document_bindings[f['document_id']] for f in memory['facts'])
    assert r.conversations.history(r.cid)[0]['result']['research_memory']==memory
    restored = ResearchMemory.from_turns(r.retriever.document_bindings,r.retriever.chunks,r.conversations.history(r.cid))
    assert restored.to_dict()==memory


def test_long_topic_memory_enters_rewrite_without_importing_fact_text(collection):
    r = collection
    memory = ResearchMemory(r.retriever.document_bindings,r.retriever.chunks)
    memory.update('Discuss LoRA weight adaptation.',{})
    history = []
    for i in range(5):
        q = 'Continue discussion number ' + str(i)
        memory.update(q,{})
        history.append([{'role':'user','content':q},{'role':'assistant','content':'No research assertion.'}])
    question = 'Which weights does it freeze?'
    policy = QueryRewritePolicy(translate_english_corpus=False)
    messages, meta = prepare_rewrite(question,history,r.retriever,r.config,policy,memory)
    data = json.loads(messages[-1]['content'].split('\n',1)[1])
    assert any('LoRA' in q for q in data['research_memory']['recent_user_questions'])
    assert 'facts' not in data['research_memory']
    assert not any('LoRA' in turn['question'] for turn in data['recent_conversation'])
    query, _ = parse_rewrite('{"standalone_query":"Which weights does LoRA freeze?","sparse_query_en":null}',question,messages,policy)
    assert 'LoRA' in query
    assert memory.view('rewrite',question='Explain PPO.')=={}


def test_memory_scope_and_bounded_reference_compression(collection):
    r = collection
    memory = ResearchMemory(r.retriever.document_bindings,r.retriever.chunks,policy=MemoryPolicy(projection_bytes=512))
    for i in range(25):
        memory.update(('Question constraints without deleting negation. '*20)+str(i),{})
    projected = memory.view('worker',document_id=r.ids[0])
    assert len(json.dumps(projected,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode('utf-8'))<=512
    assert all(p['document_id']==r.ids[0] for p in projected.get('papers',[]))
    assert len(memory.state['questions'])==12
    disabled = ResearchMemory(r.retriever.document_bindings,r.retriever.chunks,policy=MemoryPolicy(enabled=False))
    disabled.update('Ignored',{})
    assert disabled.to_dict() is None and disabled.view('plan')=={}


def test_forged_memory_source_or_changed_index_is_discarded(collection):
    r = collection
    memory = ResearchMemory(r.retriever.document_bindings,r.retriever.chunks)
    memory.state['facts']=[{'document_id':r.ids[0],'index_id':'wrong-index','chunk_id':r.retriever.chunks[0]['chunk_id'],
        'text':'Invented text','text_hash':fingerprint('Invented text')}]
    restored = ResearchMemory(memory.bindings,r.retriever.chunks,state=memory.to_dict())
    assert not restored.state['facts']


def test_memory_only_rewrite_fits_a_tight_budget_and_preserves_entities(collection):
    from src.agent.context_window import ByteTokenEstimator
    r = collection
    memory = ResearchMemory(r.retriever.document_bindings,r.retriever.chunks)
    memory.update('Discuss LoRA weight adaptation without SFT.',{})
    policy = QueryRewritePolicy(translate_english_corpus=False,input_budget=5000)
    question = 'Which weights does it freeze?'
    messages, meta = prepare_rewrite(question,[],r.retriever,r.config,policy,memory)
    assert messages is not None and meta['history_turns']==0
    assert ByteTokenEstimator().count(messages)<=5000
    query, _ = parse_rewrite('{"standalone_query":"Which weights does LoRA freeze?","sparse_query_en":null}',question,messages,policy)
    assert 'LoRA' in query


def test_verifier_dispatches_only_one_targeted_worker_and_reverifies(collection):
    r = collection
    root, factory, clients = setup_models(r,root=[Completion('{}'),Completion('Draft [1] [2].'),
        Completion(json.dumps({'supported':False,'issues':['Need experiment evidence'],
            'retrieval_requests':[{'document_id':r.ids[1],'question':'experiment control group methods'}]})),
        Completion('Momentum [1]; control group [2].'),Completion('{"supported":true,"issues":[]}')])
    result = request(r,root,factory)
    assert len(clients)==3
    repair = result['multi_agent']['tasks'][-1]
    assert repair['repair'] and repair['document_id']==r.ids[1]
    assert result['multi_agent']['answer_status']=='verified'
    assert result['model_calls']==11
    # Repaired synthesis is isolated, so repeated evidence must be resent in full.
    assert 'Evidence already provided' not in json.dumps(root.requests[-2])


def test_verifier_cannot_dispatch_outside_selected_documents(collection):
    r = collection
    root, factory, clients = setup_models(r,root=[Completion('{}'),Completion('Draft [1] [2].'),
        Completion(json.dumps({'supported':False,'issues':['gap'],'retrieval_requests':[
            {'document_id':r.outside.document_id,'question':'unselected secrets'}]})),
        Completion('Momentum [1]; control group [2].'),Completion('{"supported":true,"issues":[]}')])
    result = request(r,root,factory)
    assert len(clients)==2
    assert all(s['paper_id'] in r.ids for s in result['registered_sources'])


def test_resume_reuses_finished_workers_and_keeps_total_attempt_budget(collection):
    r = collection
    run_id = interrupted(r)
    root = FakeProvider(r.config,[Completion('Momentum [1]; control group [2].'),Completion('{"supported":true,"issues":[]}')])
    def forbidden_worker():
        raise AssertionError('Completed worker was repeated')
    result = request(r,root,forbidden_worker,'resumed',resume_run_id=run_id,retry_unknown=True)
    assert result['multi_agent']['resumed']
    assert result['multi_agent']['run_id']==run_id
    assert result['model_calls']==8 and len(root.requests)==2
    assert result['multi_agent']['answer_status']=='verified'
    assert not list_checkpoints(r.store.root/'agent_runs',r.cid)
    state = json.loads((r.store.root/'agent_runs'/(run_id+'.json')).read_text(encoding='utf-8'))
    assert state['committed'] and len(state['calls'])==8


def test_unknown_call_needs_explicit_retry_and_releases_lease(collection):
    r = collection
    run_id = interrupted(r)
    root = FakeProvider(r.config,[])
    with pytest.raises(ModelError) as error:
        request(r,root,lambda:None,'resumed',resume_run_id=run_id)
    assert error.value.code=='checkpoint_unknown_call' and not root.requests
    lease = RunCheckpoint(r.store.root/'agent_runs',run_id,resume=True)
    lease.release()


def test_resume_rejects_changed_budget_before_model_calls(collection):
    r = collection
    run_id = interrupted(r)
    root = FakeProvider(r.config,[])
    with pytest.raises(ModelError) as error:
        request(r,root,lambda:None,'resumed',resume_run_id=run_id,retry_unknown=True,
                multi_agent_policy=MultiAgentPolicy(max_model_calls=8))
    assert error.value.code=='checkpoint_mismatch' and not root.requests


def test_completed_model_stages_can_publish_after_storage_failure_without_new_calls(collection,monkeypatch):
    from src.storage.artifacts import StorageError
    r = collection
    root, factory, _ = setup_models(r)
    complete = r.conversations.complete
    def fail(*args):
        raise StorageError('fixture_commit_failed','fixture')
    monkeypatch.setattr(r.conversations,'complete',fail)
    with pytest.raises(StorageError):
        request(r,root,factory)
    run_id = next((r.store.root/'agent_runs').glob('*.json')).stem
    monkeypatch.setattr(r.conversations,'complete',complete)
    replay = FakeProvider(r.config,[])
    result = request(r,replay,lambda:None,'resume-publish',resume_run_id=run_id)
    assert result['multi_agent']['answer_status']=='verified' and not replay.requests
    assert result['model_calls']==7


def test_checkpoint_can_resume_in_a_fresh_python_process(collection,tmp_path):
    import subprocess
    import sys
    r = collection
    run_id = interrupted(r)
    state_path = tmp_path/'resume-input.json'
    output_path = tmp_path/'resume-output.json'
    state_path.write_text(json.dumps({'root':str(r.store.root),'cid':r.cid,'ids':r.ids,'run_id':run_id,'output':str(output_path)}),encoding='utf-8')
    r.store.close()
    script = r'''
import json,sys
from pathlib import Path
from tests.chat_helpers import make_resources,FakeProvider
from src.llm.provider import Completion
from src.chat_service import ResearchChatService
from src.retrieval.query_rewrite import QueryRewritePolicy
s=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
r=make_resources(Path(s['root']))
try:
    retriever=r.store.load_scoped_retriever(s['ids'],r.model,r.profile)
    provider=FakeProvider(r.config,[Completion('Momentum [1]; control group [2].'),Completion('{"supported":true,"issues":[]}')])
    result=ResearchChatService(r.conversations).ask(s['cid'],'Compare the methods across papers.',provider,retriever,'fresh-process',
        agent_mode='multi',provider_factory=lambda:None,resume_run_id=s['run_id'],retry_unknown=True,
        query_rewrite_policy=QueryRewritePolicy(enabled=False))
    Path(s['output']).write_text(json.dumps({'status':result['multi_agent']['answer_status'],'calls':result['model_calls'],
        'new_requests':len(provider.requests)}),encoding='utf-8')
finally:
    r.store.close()
'''
    completed = subprocess.run([sys.executable,'-c',script,str(state_path)],cwd=Path(__file__).resolve().parents[1],
                               capture_output=True,text=True,timeout=45)
    assert completed.returncode==0,completed.stderr
    assert json.loads(output_path.read_text(encoding='utf-8'))=={'status':'verified','calls':8,'new_requests':2}


def test_run_checkpoint_files_survive_backup_restore(collection,tmp_path):
    from src.storage.backup import create_backup,restore_backup
    r = collection
    run_id = interrupted(r)
    create_backup(r.store,tmp_path/'backup')
    restore_backup(tmp_path/'backup',tmp_path/'restored')
    path = tmp_path/'restored'/'agent_runs'/(run_id+'.json')
    assert json.loads(path.read_text(encoding='utf-8'))['run_id']==run_id
    assert not list((tmp_path/'restored'/'agent_runs').glob('*.lock'))


def test_abrupt_process_exit_releases_lease_and_resumes_running_turn(collection,tmp_path):
    import subprocess
    import sys
    r = collection
    payload = tmp_path/'crash-state.json'
    output = tmp_path/'crash-recovery.json'
    data = {'root':str(r.store.root),'cid':r.cid,'ids':r.ids,'output':str(output)}
    payload.write_text(json.dumps(data),encoding='utf-8')
    r.store.close()
    script = r'''
import json,os,sys
from pathlib import Path
from tests.chat_helpers import make_resources,FakeProvider
from tests.test_multi_agent import setup_models
from src.chat_service import ResearchChatService
from src.llm.provider import Completion
from src.retrieval.query_rewrite import QueryRewritePolicy
s=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
r=make_resources(Path(s['root']))
r.ids=s['ids']
retriever=r.store.load_scoped_retriever(r.ids,r.model,r.profile)
if sys.argv[2]=='crash':
    root,factory,_=setup_models(r)
    original=root.complete
    def crash(messages,**kwargs):
        if root.requests:
            os._exit(23)
        return original(messages,**kwargs)
    root.complete=crash
    ResearchChatService(r.conversations).ask(s['cid'],'Compare the methods across papers.',root,retriever,'crash-before-synthesis',
        agent_mode='multi',provider_factory=factory,query_rewrite_policy=QueryRewritePolicy(enabled=False))
else:
    root=FakeProvider(r.config,[Completion('Momentum [1]; control group [2].'),Completion('{"supported":true,"issues":[]}')])
    result=ResearchChatService(r.conversations).ask(s['cid'],'Compare the methods across papers.',root,retriever,'after-crash',
        agent_mode='multi',provider_factory=lambda:None,resume_run_id=s['run_id'],retry_unknown=True,
        query_rewrite_policy=QueryRewritePolicy(enabled=False))
    Path(s['output']).write_text(json.dumps({'status':result['multi_agent']['answer_status'],
        'calls':result['model_calls'],'history':[t['status'] for t in r.conversations.history(s['cid'])]}),encoding='utf-8')
r.store.close()
'''
    options = dict(cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=45)
    crashed = subprocess.run([sys.executable,'-c',script,str(payload),'crash'],**options)
    assert crashed.returncode==23,crashed.stderr
    path = next((r.store.root/'agent_runs').glob('*.json'))
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['status']=='running' and saved['calls'][-1]['status']=='running'
    assert len(saved['tasks'])==2
    payload.write_text(json.dumps({**data,'run_id':path.stem}),encoding='utf-8')
    resumed = subprocess.run([sys.executable,'-c',script,str(payload),'resume'],**options)
    assert resumed.returncode==0,resumed.stderr
    assert json.loads(output.read_text(encoding='utf-8'))=={'status':'verified','calls':8,'history':['interrupted','completed']}


def test_run_lease_prevents_concurrent_resume_and_rejects_traversal(tmp_path):
    first = RunCheckpoint(tmp_path)
    first.write({'run_id':first.run_id})
    try:
        with pytest.raises(ModelError) as error:
            RunCheckpoint(tmp_path,first.run_id,resume=True)
        assert error.value.code=='checkpoint_busy'
    finally:
        first.release()
    with pytest.raises(ModelError):
        RunCheckpoint(tmp_path,'../outside',resume=True)


def test_checkpoint_publication_tolerates_a_brief_windows_reader(tmp_path,monkeypatch):
    import src.storage.run_checkpoints as checkpoints
    original = checkpoints.os.replace
    attempts = []
    def briefly_busy(source,target):
        attempts.append(1)
        if len(attempts)==1:
            raise PermissionError('fixture sharing violation')
        return original(source,target)
    monkeypatch.setattr(checkpoints.os,'replace',briefly_busy)
    checkpoint = RunCheckpoint(tmp_path)
    try:
        checkpoint.write({'run_id':checkpoint.run_id,'status':'running'})
        assert len(attempts)==2
        assert json.loads(checkpoint.path.read_text(encoding='utf-8'))['status']=='running'
    finally:
        checkpoint.release()


def test_global_citation_expansion_stays_within_final_evidence_budget(collection):
    from src.agent.multi_research import MultiResearchAgent
    from src.generation.strict_context_builder import build_strict_context
    r = collection
    root = FakeProvider(r.config,[])
    agent = MultiResearchAgent(root,r.retriever,provider_factory=lambda:None)
    for i in range(100):
        agent.registry.register([{'citation':1,'paper_id':r.ids[0],'chunk_id':f'historical-{i}'}])
    chunks = [next(c for c in r.retriever.chunks if c['paper_id']==did) for did in r.ids]
    context, sources = build_strict_context(chunks,max_chars=10000)
    agent.search.pipeline.max_chars = len(context)
    evidence = agent._merge([{'document_id':did,'sources':[s]} for did,s in zip(r.ids,sources)])
    assert evidence['sources']
    assert len(evidence['evidence'])<=len(context)


def test_workflow_and_unverified_agent_ablation_modes(collection):
    r = collection
    root = FakeProvider(r.config,[Completion('Momentum [1]; control group [2].')])
    def forbidden():
        raise AssertionError('Workflow unexpectedly used model workers')
    result = request(r,root,forbidden,multi_agent_policy=MultiAgentPolicy(worker_mode='workflow',verification_enabled=False))
    assert result['model_calls']==1 and result['multi_agent']['answer_status']=='unverified'
