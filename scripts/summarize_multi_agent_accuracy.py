"""Verify raw scoring provenance and summarize the frozen 60-question run offline."""

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read,write
from src.evaluation.multi_agent_review import make_pack,validate_review,recorded_reviews
from src.storage.artifacts import fingerprint
from scripts.review_multi_agent_answers import judge_messages,parse_review


def analyze(run,quality):
    pack,audit=make_pack(run,ROOT/'data/pdf_benchmark/sources')
    directory=run/'answer_quality';manifest=read(directory/'manifest.json')
    review={'records':quality['review_records'],'rubric_version':manifest['rubric']['rubric_version'],
            'reviewer_type':'ai_source_audit','independent_human_review':False,
            'reviewer':quality['review_provenance']['reviewer'],'reviewed_at':quality['review_provenance']['reviewed_at']}
    validate_review(pack,review,manifest['rubric'])
    rows={row['question_id']:row for row in review['records']}
    if set(rows)!={row['question_id'] for row in pack} or len(rows)!=audit['expected_outputs']:
        raise ValueError('A complete answer-review population is required')
    cached=recorded_reviews(directory/'model_io')
    fields=('correctness','faithfulness','citation_support','citation_coverage','paper_attribution','missing_information','checked_citations')
    provenance=Counter()
    for original in pack:
        row=rows[original['question_id']]
        key=fingerprint({'config':manifest['judge'],'messages':judge_messages(original,manifest['rubric']),'options':{}})
        saved=read(directory/'reviews'/(original['question_id']+'.json'))
        if row.get('review_origin','api_judge')=='api_judge':
            raw=read(saved['recorded_model_io'])
            if (raw['request_sha256']!=key or fingerprint(raw['request'])!=key
                    or fingerprint(raw['response'])!=raw['response_sha256']):
                raise ValueError('Raw judge request/response differs from this exact answer')
            scored,_=parse_review(raw['response'],original,manifest['rubric'],manifest['judge']['model'])
            provenance['api_judge']+=1
        elif row['review_origin']=='assistant_source_audit':
            supplement=read(directory/'supplementary_source_reviews.json')
            validate_review(pack,supplement,manifest['rubric'])
            if supplement['source_identity']!=audit['source_identity'] or cached[key]['response']['finish_reason']!='length':
                raise ValueError('Supplement is not tied to a truncated response from this run')
            scored=next(r for r in supplement['records'] if r['question_id']==row['question_id'])
            provenance['assistant_source_audit']+=1
        else:
            raise ValueError('Unknown reviewer origin')
        if any(row[field]!=scored[field] or saved['review'][field]!=scored[field] for field in fields):
            raise ValueError('Published substantive scores differ from their recorded reviewer output')
    for name,digest in read(run/'source_snapshot_hashes.json').items():
        if hashlib.sha256((run/'source_snapshot'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen generation code changed')
    cases=read(run/'cases.json');groups={};per_question=[];paired=Counter();full=Counter()
    for case in cases:
        qid=case['question_id'];a=rows[qid+'--A'];d=rows[qid+'--D']
        group=case['evaluation_group']
        group_rows=groups.setdefault(group,{'questions':0,'A_fully_correct':0,'D_fully_correct':0})
        group_rows['questions']+=1
        for variant,row in [('A',a),('D',d)]:group_rows[variant+'_fully_correct']+=int(row['correctness']==2)
        paired['D_higher' if d['correctness']>a['correctness'] else 'A_higher' if d['correctness']<a['correctness'] else 'tie']+=1
        full['both_full' if a['correctness']==d['correctness']==2 else 'D_only_full' if d['correctness']==2 else 'A_only_full' if a['correctness']==2 else 'neither_full']+=1
        per_question.append({'question_id':qid,'group':group,'A_correctness_0_2':a['correctness'],
            'D_correctness_0_2':d['correctness'],'A_review_origin':a.get('review_origin','api_judge'),
            'D_review_origin':d.get('review_origin','api_judge'),
            'A_result_sha256':a['result_sha256'],'D_result_sha256':d['result_sha256']})
    for group in groups.values():
        for variant in ('A','D'):group[variant+'_fully_correct_rate']=group[variant+'_fully_correct']/group['questions']
    generation=read(run/'summary.json')['variants']
    zero=[]
    for case in cases:
        if rows[case['question_id']+'--D']['correctness']==0:
            record=read(run/'records'/(case['question_id']+'-D.json'));result=read(run/record['result_file'])
            zero.append({'question_id':case['question_id'],'answer_status':result['multi_agent']['answer_status']})
    tokens=lambda variant:generation[variant]['input_tokens']+generation[variant]['output_tokens']
    historical_invalid={read(path)['question_id'] for path in (directory/'invalid_reviews').glob('*.json')}
    return {'run':str(run),'questions':len(cases),'reviewed_answers':len(rows),'review_origins':dict(provenance),
        'scope':'Development-only AI source review; no independently human-verified accuracy',
        'raw_generation_and_review_provenance_verified':True,'human_metrics':None,
        'review_failure_resolution':{'historical_invalid_reviews':len(historical_invalid),
            'resolved':len(historical_invalid & set(rows)),'unresolved':sorted(historical_invalid-set(rows))},
        'full_60_case_correctness':{variant:quality['variants'][variant]['correctness'] for variant in ('A','D')},
        'paired_api_judge_only':quality['paired_api_judge_only'],'groups':groups,'ordinal_paired_comparison':dict(paired),
        'fully_correct_paired_comparison':dict(full),'D_zero_score_cases':zero,
        'D_vs_A':{'full_correct_difference_pp':100*(quality['variants']['D']['correctness']['fully_correct_rate']-quality['variants']['A']['correctness']['fully_correct_rate']),
            'reported_generation_token_ratio':tokens('D')/tokens('A'),
            'generation_p50_latency_ratio':generation['D']['p50_seconds']/generation['A']['p50_seconds']},
        'generation':generation,'judge_calls':quality['judge_calls'],'judge_usage':quality['judge_usage'],
        'reported_generation_usage':audit['generation_usage'],'source_audit':audit,'per_question':per_question}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'data/multi_agent_benchmark/20261124T074447Z-c1ae5040')
    parser.add_argument('--quality',type=Path,default=ROOT/'results/multi_agent_accuracy_60_quality.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/multi_agent_accuracy_60_analysis.json')
    args=parser.parse_args()
    report=analyze(args.run,read(args.quality));write(args.output,report)
    csv_path=args.output.with_name(args.output.stem+'_per_question.csv')
    with csv_path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(report['per_question'][0]))
        writer.writeheader();writer.writerows(report['per_question'])
    print({key:report[key] for key in ('questions','reviewed_answers','review_origins','groups','ordinal_paired_comparison','D_vs_A')})


if __name__=='__main__':
    main()
