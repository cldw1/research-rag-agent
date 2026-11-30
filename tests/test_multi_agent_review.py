from copy import deepcopy

import pytest

from src.evaluation.multi_agent_review import validate_review, summarize_quality


def material():
    pack=[{'question_id':'q--A','variant':'A','answer_sha256':'a','result_sha256':'r',
           'has_missing_target':False,'cited_numbers':[1]}]
    rubric={'rubric_version':'test-v1','failure_categories':['incomplete_context']}
    review={'rubric_version':'test-v1','reviewer_type':'ai_source_audit','reviewer':'fixture',
            'reviewed_at':'2026-11-24','independent_human_review':False,'records':[
                {'question_id':'q--A','answer_sha256':'a','result_sha256':'r','correctness':1,
                 'faithfulness':2,'citation_support':2,'citation_coverage':2,'paper_attribution':2,
                 'missing_information':None,'checked_citations':[1],'reason':'One reference point is missing.',
                 'paper_attribution_reason':'Claims assigned to the correct paper.','failure_categories':['incomplete_context']} ]}
    return pack,review,rubric


def test_faithful_partial_answer_is_not_fully_correct_and_ai_is_not_human():
    pack,review,rubric=material()
    report=summarize_quality(pack,review,rubric,{})
    assert report['variants']['A']['correctness']['fully_correct_rate']==0
    assert report['variants']['A']['faithfulness']['fully_correct_rate']==1
    assert report['variants']['A']['grounded_complete_rate']==0
    assert report['independent_human_metrics'] is None


@pytest.mark.parametrize('mutation',[
    lambda r:r.update(independent_human_review=True),
    lambda r:r['records'][0].update(result_sha256='changed'),
    lambda r:r['records'][0].update(correctness=True),
    lambda r:r['records'][0].update(checked_citations=[]),
    lambda r:r['records'][0].update(missing_information=2),
    lambda r:r['records'].append(deepcopy(r['records'][0])),
])
def test_review_provenance_population_and_applicability_are_guarded(mutation):
    pack,review,rubric=material();mutation(review)
    with pytest.raises(ValueError):validate_review(pack,review,rubric)


def test_unreviewed_answers_remain_unknown():
    pack,review,rubric=material();review['records']=[]
    metric=summarize_quality(pack,review,rubric,{})['variants']['A']
    assert metric['review_coverage']==0
    assert metric['correctness']['fully_correct_rate'] is None


@pytest.mark.parametrize('field',['paper_attribution','missing_information'])
def test_inapplicable_scores_must_be_explicit_null_not_absent(field):
    pack,review,rubric=material();review['records'][0].pop(field)
    with pytest.raises(ValueError,match='explicit'):
        validate_review(pack,review,rubric)


def test_expanded_questions_are_unique_and_do_not_consume_reserved_test_papers():
    from pathlib import Path
    from scripts.prepare_multi_agent_accuracy import expanded_spec
    from src.evaluation.multi_agent import read
    from src.evaluation.multidoc_qa import resolve_cases
    root=Path(__file__).resolve().parents[1]
    old=read(root/'benchmarks/multidoc_qa/questions.json')
    dataset=read(root/'benchmarks/pdf_qa/development.json')
    spec=expanded_spec(old,dataset)
    assert len(spec['questions'])==60
    assert len({tuple(sorted(q['source_question_ids'])) for q in spec['questions']})==60
    assert len({q['question_id'] for q in spec['questions']})==60
    assert len({q['question'] for q in spec['questions']})==60
    assert {t['paper_id'] for q in resolve_cases(spec,dataset) for t in q['targets']}=={'attention','rag','lora'}
    assert {qid for q in spec['questions'] for qid in q['source_question_ids']}=={q['question_id'] for q in dataset['questions']}
    assert not spec['reserved_test_papers_used']


def test_empty_refusal_has_no_semantic_citation_or_attribution_population():
    pack,review,rubric=material()
    review['records'][0].update(correctness=0,citation_support=None,citation_coverage=None,paper_attribution=None)
    metric=summarize_quality(pack,review,rubric,{})['variants']['A']
    assert metric['correctness']['fully_correct_rate']==0
    assert metric['citation_support']['applicable']==0
    assert metric['paper_attribution']['applicable']==0


@pytest.mark.parametrize('complete',[False,True])
def test_workflow_snapshots_before_paid_generation_and_only_judges_completed_runs(tmp_path,monkeypatch,complete):
    import json
    import sys
    from scripts import run_multi_agent_accuracy as workflow
    from src.evaluation.multi_agent import write,read
    monkeypatch.setattr(workflow,'ROOT',tmp_path)
    (tmp_path/'src').mkdir()
    (tmp_path/'src/example.py').write_text('VALUE = 1\n')
    (tmp_path/'scripts').mkdir()
    for name in ('run_multi_agent_accuracy.py','run_multi_agent_benchmark.py','review_multi_agent_answers.py','prepare_multi_agent_accuracy.py'):
        (tmp_path/'scripts'/name).write_text('# fixture\n')
    run=tmp_path/'data/frozen-run';calls=[]
    def execute(arguments,**kwargs):
        calls.append(arguments)
        if arguments[1].endswith('run_multi_agent_benchmark.py'):
            if '--execute' in arguments:
                assert (run/'source_snapshot/src/example.py').read_text()=='VALUE = 1\n'
                assert (run/'source_snapshot_hashes.json').exists()
            write(arguments[arguments.index('--output')+1],{'run':'data/frozen-run',
                'status':'completed' if complete and '--execute' in arguments else 'prepared'})
        if arguments[1].endswith('review_multi_agent_answers.py'):
            write(arguments[arguments.index('--output')+1],{'variants':{
                'A':{'reviewed_answers':60,'completed_answers':60},'D':{'reviewed_answers':60,'completed_answers':60}}})
    monkeypatch.setattr(workflow.subprocess,'run',execute)
    prefix=tmp_path/'results/test'
    monkeypatch.setattr(sys,'argv',['run','--execute','--prefix',str(prefix)])
    workflow.main()
    judged=[c for c in calls if c[1].endswith('review_multi_agent_answers.py')]
    assert len(judged)==int(complete)
    result=read(str(prefix)+'_workflow.json')
    assert result['human_accuracy'] is None
    assert result['answer_quality_status']==('complete_ai_human_pending' if complete else 'pending')
