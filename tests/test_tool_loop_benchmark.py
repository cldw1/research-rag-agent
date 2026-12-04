"""Offline checks for the benchmark protocol and paid-request journal."""
import json
from pathlib import Path

import pytest

from scripts.run_tool_loop_benchmark import RecordedProvider,Interrupted,read
from src.evaluation.tool_loop_benchmark import ARMS,ScriptedProvider,prepare_corpus,run_case,summarize
from src.ingestion.structured_chunker import ByteBudgetCounter
from src.llm.provider import Completion,ModelConfig,ModelError
from src.storage.embedding_profile import EmbeddingProfile
from tests.chat_helpers import FakeProvider,FixtureEmbedding


DATASET=Path(__file__).resolve().parents[1]/'benchmarks/tool_loop/cases.json'


def test_frozen_spec_covers_all_eleven_tools():
    from src.agent.tool_schema import TOOLS,DOCUMENT_TOOLS
    dataset=read(DATASET)
    cases=dataset['cases']
    assert len(cases)==24 and len({c['id'] for c in cases})==24
    assert {step[0] for c in cases for step in c['plan']}=={s['function']['name'] for s in TOOLS+DOCUMENT_TOOLS}
    assert any(len(c['plan'])==4 for c in cases) and any(c.get('expected_failed_steps') for c in cases)
    for c in cases:
        assert all(doc in dataset['documents'] for doc in c['scope'])
        assert all(doc in c['scope'] for doc,_ in c['gold'])


def test_real_parser_index_and_scripted_multi_step_ablation(tmp_path):
    dataset=read(DATASET)
    model,counter=FixtureEmbedding(),ByteBudgetCounter()
    profile=EmbeddingProfile('fixture','v1',3,counter.identity,512)
    store,ids=prepare_corpus(dataset,tmp_path,model,counter,profile)
    records=[]
    try:
        for case in [c for c in dataset['cases'] if c['id'] in ('T05','T06','T08','T17','T23')]:
            for arm in ARMS:
                r=store.load_scoped_retriever([ids[k] for k in case['scope']],model,profile)
                provider=ScriptedProvider(ModelConfig(max_output_tokens=600),case,arm,ids,r.paper_id)
                rows=run_case(case,arm,provider,r,ids,live=False)
                records.append(rows)
        lookup={(r['case_id'],r['arm']):r for r in records}
        for cid in ('T06','T17','T23'):
            adaptive=lookup[cid,'expanded11_adaptive']
            assert adaptive['preferred_path_completed'] and adaptive['all_gold_retrieved']
            assert not lookup[cid,'expanded11_fixed']['preferred_path_completed']
        assert lookup['T23','expanded11_adaptive']['budget']['extensions']==['no_usable_result']
        assert lookup['T05','expanded11_adaptive']['trace'][0]['matched_turns']==1
        assert lookup['T08','expanded11_adaptive']['status']=='completed'
        summary=summarize(records,len(records),live=False)
        assert summary['status']=='complete'
        assert summary['arms']['expanded11_adaptive']['answer_literal_match_rate'] is None
        assert summary['arms']['expanded11_adaptive']['token_totals']['total_tokens'] is None
    finally:
        store.close()


def test_journal_replays_confirmed_response_without_new_requests(tmp_path):
    config=ModelConfig()
    underlying=FakeProvider(config,[Completion('answer',usage={'total_tokens':19})])
    counter={'new_calls':0}
    request=[{'role':'user','content':'question'}]
    first=RecordedProvider(underlying,tmp_path,counter,1,False)
    assert first.complete(request).content=='answer'
    assert counter['new_calls']==1 and len(underlying.requests)==1
    second_model=FakeProvider(config,[])
    second=RecordedProvider(second_model,tmp_path,counter,1,False)
    assert second.complete(request).usage['total_tokens']==19
    assert not second_model.requests and counter['new_calls']==1
    with pytest.raises(Interrupted,match='limit'):
        second.complete(request)
    changed=RecordedProvider(second_model,tmp_path,counter,5,False)
    with pytest.raises(Interrupted,match='differs'):
        changed.complete([{'role':'user','content':'different'}])


def test_unconfirmed_call_requires_explicit_retry(tmp_path):
    config=ModelConfig()
    request=[{'role':'user','content':'question'}]
    counter={'new_calls':0}
    provider=FakeProvider(config,[ModelError('model_timeout','private exception detail')])
    first=RecordedProvider(provider,tmp_path,counter,1,False)
    with pytest.raises(Interrupted,match='model_timeout'):
        first.complete(request)
    record=read(tmp_path/'01.json')
    assert record['status']=='pending' and record['attempts']==1 and 'private exception' not in json.dumps(record)
    next_model=FakeProvider(config,[Completion('confirmed')])
    with pytest.raises(Interrupted,match='Unconfirmed'):
        RecordedProvider(next_model,tmp_path,counter,2,False).complete(request)
    assert not next_model.requests
    assert RecordedProvider(next_model,tmp_path,counter,2,True).complete(request).content=='confirmed'
    assert read(tmp_path/'01.json')['attempts']==2 and counter['new_calls']==2
