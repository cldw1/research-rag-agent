"""Paid-response recovery, applicability and review-only resume regressions."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import review_multi_agent_answers as runner
from src.evaluation.multi_agent import read,write
from src.evaluation.multi_agent_review import normalize_applicability,normalize_review_text,recorded_reviews
from src.llm.provider import ModelConfig
from src.storage.artifacts import fingerprint
from tests.test_multi_agent_review import material


def test_applicability_is_reference_driven_and_never_changes_correctness():
    pack,review,_=material();raw=review['records'][0];raw['missing_information']=0
    normalized,changes=normalize_applicability(raw,pack[0])
    assert normalized['missing_information'] is None
    assert normalized['correctness']==raw['correctness']==1
    assert raw['missing_information']==0 and changes[0]['raw_value']==0
    applicable={**pack[0],'has_missing_target':True}
    assert normalize_applicability(raw,applicable)==(raw,[])


@pytest.mark.parametrize('value',[True,'2',3,-1,1.5])
def test_invalid_scores_are_not_hidden_by_applicability_normalization(value):
    with pytest.raises(ValueError):normalize_applicability({'missing_information':value},{'has_missing_target':False})


def test_rationale_alias_and_shared_overall_reason_copy_exact_text_without_changing_scores():
    raw={'correctness':1,'detailed_reason':'Actual model rationale.','paper_attribution':2}
    result,changes=normalize_review_text(raw)
    assert result['reason']==result['paper_attribution_reason']==raw['detailed_reason']
    assert result['correctness']==1 and result['paper_attribution']==2
    assert 'reason' not in raw and len(changes)==2
    assert result['paper_attribution_reason_source']=='shared_overall_reason'


def test_existing_canonical_rationales_take_precedence_over_aliases():
    raw={'reason':'Original canonical explanation.','detailed_reason':'Other text.',
         'paper_attribution_reason':'Original attribution.'}
    assert normalize_review_text(raw)==(raw,[])


def setup_reviews(tmp_path,monkeypatch):
    pack,review,_=material()
    first={**pack[0],'comparison_question_id':'q','answer':'Evidence [1].','question':'Question',
           'references':{'p':{'answerable':True,'points':['Evidence']}},'gold_evidence':[],
           'provided_sources':[{'citation':1,'text':'Evidence'}],'answerable':True}
    second={**first,'question_id':'q--D','variant':'D','answer_sha256':'b','result_sha256':'s','answer':'Second evidence [1].'}
    pack=[first,second]
    run=tmp_path/'run';write(run/'manifest.json',{'identity':'generation-fixture'})
    monkeypatch.setattr(runner,'make_pack',lambda *args:(deepcopy(pack),{'pending_outputs':[],'source_identity':'generation-fixture'}))
    monkeypatch.setattr('src.llm.factory.create_provider',lambda *args:pytest.fail('Cached recovery must not request a model'))
    monkeypatch.setattr('sys.argv',['review','--run',str(run)])
    runner.main()
    manifest=read(run/'answer_quality/manifest.json')
    records=[]
    for i,row in enumerate(pack):
        judged={**review['records'][0],'question_id':row['question_id'],'answer_sha256':row['answer_sha256'],
                'result_sha256':row['result_sha256'],'missing_information':2 if i==0 else None}
        request={'config':manifest['judge'],'messages':runner.judge_messages(row,manifest['rubric']),'options':{}}
        response={'content':json.dumps(judged),'tool_calls':[],'finish_reason':'stop','usage':{'prompt_tokens':10,'completion_tokens':5}}
        entry={'request':request,'request_sha256':fingerprint(request),'response':response,
               'response_sha256':fingerprint(response),'status':'completed','started_ns':i}
        path=run/'answer_quality/model_io'/f'{i}.json';write(path,entry);records.append(path)
    write(run/'answer_quality/intents/q--A.json',{'identity':manifest['identity'],'answer_sha256':'a'})
    return run,records


def test_completed_response_with_inapplicable_score_is_recovered_without_paid_retry(tmp_path,monkeypatch):
    run,records=setup_reviews(tmp_path,monkeypatch)
    original={p:p.read_bytes() for p in records}
    monkeypatch.setattr('sys.argv',['review','--run',str(run),'--execute'])
    runner.main()
    result=read(run/'answer_quality/summary.json')
    assert result['review_status']=='complete_ai_human_pending'
    assert result['recovered_reviews']==2 and result['new_api_calls']==0
    assert result['judge_calls']==2
    assert len(result['normalizations'])==1
    assert result['variants']['A']['correctness']['fully_correct_rate']==0
    assert result['variants']['A']['missing_information']['applicable']==0
    assert all(path.read_bytes()==content for path,content in original.items())


@pytest.mark.parametrize('malformation',['json','null_reason'])
def test_one_invalid_review_does_not_crash_the_batch_or_invent_a_score(tmp_path,monkeypatch,malformation):
    run,records=setup_reviews(tmp_path,monkeypatch)
    record=read(records[0])
    if malformation=='json':record['response']['content']='invalid JSON'
    else:
        response=json.loads(record['response']['content']);response['reason']=None
        record['response']['content']=json.dumps(response)
    record['response_sha256']=fingerprint(record['response']);write(records[0],record)
    monkeypatch.setattr('sys.argv',['review','--run',str(run),'--execute'])
    runner.main()
    result=read(run/'answer_quality/summary.json')
    assert result['review_status']=='partial' and result['new_api_calls']==0
    assert result['variants']['A']['correctness']['fully_correct_rate'] is None
    assert result['variants']['D']['reviewed_answers']==1
    assert result['errors'][0]['error_code']=='invalid_judge_response'


def test_corrupted_judge_response_is_not_replayed(tmp_path,monkeypatch):
    run,records=setup_reviews(tmp_path,monkeypatch)
    row=read(records[0]);row['response']['content']='tampered';write(records[0],row)
    with pytest.raises(ValueError,match='response changed'):recorded_reviews(run/'answer_quality/model_io')


def test_one_truncated_review_can_be_separately_source_audited_without_relabeling_as_api(tmp_path,monkeypatch):
    run,records=setup_reviews(tmp_path,monkeypatch)
    raw=read(records[0]);raw['response'].update(content='{',finish_reason='length')
    raw['response_sha256']=fingerprint(raw['response']);write(records[0],raw)
    _,review,_=material()
    rubric=read(run/'answer_quality/manifest.json')['rubric']
    review.update(rubric_version=rubric['rubric_version'],source_identity='generation-fixture',reviewer='Assistant source audit')
    write(run/'answer_quality/supplementary_source_reviews.json',review)
    monkeypatch.setattr('sys.argv',['review','--run',str(run),'--execute'])
    runner.main()
    result=read(run/'answer_quality/summary.json')
    assert result['review_status']=='complete_ai_human_pending' and result['new_api_calls']==0
    assert result['review_origins']=={'assistant_source_audit':1,'api_judge':1}
    assert result['paired_api_judge_only']['questions']==0
    assert result['independent_human_metrics'] is None
    assert read(records[0])['response']['content']=='{'


def test_supplement_cannot_replace_an_available_valid_model_review(tmp_path,monkeypatch):
    run,records=setup_reviews(tmp_path,monkeypatch)
    _,review,_=material();rubric=read(run/'answer_quality/manifest.json')['rubric']
    review.update(rubric_version=rubric['rubric_version'],source_identity='generation-fixture')
    write(run/'answer_quality/supplementary_source_reviews.json',review)
    monkeypatch.setattr('sys.argv',['review','--run',str(run),'--execute'])
    with pytest.raises(ValueError,match='only replace a recorded truncated'):
        runner.main()


def test_legacy_identity_requires_original_script_and_exact_inputs(tmp_path):
    run=tmp_path/'run';directory=run/'answer_quality'
    snapshot=run/'source_snapshot/scripts/review_multi_agent_answers.py'
    snapshot.parent.mkdir(parents=True);snapshot.write_text('# Original frozen implementation\n')
    digest=hashlib.sha256(snapshot.read_bytes()).hexdigest()
    write(run/'source_snapshot_hashes.json',{str(Path('scripts/review_multi_agent_answers.py')):digest})
    pack,_,rubric=material();config=ModelConfig()
    identity=fingerprint({'pack':pack,'rubric':rubric,'judge':config.to_dict(),'script':digest})
    # Avoid constructing a prompt for this isolated legacy binding fixture.
    pack[0].update(question='Question',answer='Answer',references={},gold_evidence=[],provided_sources=[])
    identity=fingerprint({'pack':pack,'rubric':rubric,'judge':config.to_dict(),'script':digest})
    write(directory/'manifest.json',{'identity':identity})
    assert runner.bind_manifest(directory,run,pack,rubric,config)==identity
    assert read(directory/'manifest.json')=={'identity':identity}
    assert read(directory/'processing_policy.json')['legacy_identity_verified']
    changed=deepcopy(pack);changed[0]['answer']='Changed'
    with pytest.raises(ValueError,match='Legacy review inputs differ'):
        runner.bind_manifest(directory,run,changed,rubric,config)


@pytest.mark.parametrize('review_exit',[0,1])
def test_completed_generation_resume_never_launches_generation_after_review_fix(tmp_path,monkeypatch,review_exit):
    from scripts import run_multi_agent_accuracy as workflow
    import src.evaluation.multi_agent_review as module
    run=tmp_path/'run';write(run/'manifest.json',{'identity':'frozen','inputs':{'variants':['A','D']}})
    write(run/'cases.json',[{'question_id':'q'}])
    for variant in ('A','D'):
        write(run/'records'/('q-'+variant+'.json'),{'question_id':'q','variant':variant,'status':'completed','seconds':1,'model_calls':2})
    source=run/'source_snapshot/old.py';source.parent.mkdir(parents=True);source.write_text('ORIGINAL = True\n')
    write(run/'source_snapshot_hashes.json',{'old.py':hashlib.sha256(source.read_bytes()).hexdigest()})
    monkeypatch.setattr(workflow,'ROOT',tmp_path)
    monkeypatch.setattr(module,'make_pack',lambda *args:([{},{}],{'pending_outputs':[]}))
    called=[]
    def execute(arguments,**kwargs):
        assert arguments[1].endswith('review_multi_agent_answers.py')
        called.append(arguments)
        if not review_exit:
            write(arguments[arguments.index('--output')+1],{'variants':{'A':{'reviewed_answers':1,'completed_answers':1},'D':{'reviewed_answers':1,'completed_answers':1}}})
        return SimpleNamespace(returncode=review_exit)
    monkeypatch.setattr(workflow.subprocess,'run',execute)
    prefix=tmp_path/'result'
    monkeypatch.setattr('sys.argv',['run','--resume',str(run),'--execute','--prefix',str(prefix)])
    assert workflow.main()==review_exit
    assert len(called)==1 and source.read_text()=='ORIGINAL = True\n'
    result=read(str(prefix)+'_workflow.json')
    assert result['generation_status']=='completed'
    assert result['answer_quality_status']==('failed' if review_exit else 'complete_ai_human_pending')
