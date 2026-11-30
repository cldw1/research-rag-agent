"""Read-only cross-run audit: corrected A versus original B/C/D, no model I/O."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read,write,summarize,output_diagnostics
from src.evaluation.multidoc_qa import score_context
from src.storage.artifacts import fingerprint


def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path


def compare(original,corrected):
    old,new=read(original/'manifest.json'),read(corrected/'manifest.json')
    for key in ('model','baseline','source_artifacts','questions','max_model_calls'):
        if old['inputs'][key]!=new['inputs'][key]:
            raise ValueError('Comparison input differs: '+key)
    cases=read(original/'cases.json')
    if cases!=read(corrected/'cases.json'):
        raise ValueError('Question sets differ')
    baseline=resolve(old['retrieval_run'])
    for name,digest in old['inputs']['baseline'].items():
        if hashlib.sha256((baseline/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Original retrieval artifact changed')
    chunks=[c for values in read(baseline/'chunks.json').values() for c in values]
    bindings={b['paper_id']:b['document_id'] for b in read(baseline/'summary.json')['builds']}
    alignments={}
    for anchor in read(baseline/'alignments.json'):
        alignments.setdefault(anchor['question_id'],[]).append(anchor)
    rows,paired,deviations,worker_pool,clipped_scores=[],[],[],[],[]
    for case in cases:
        per_case={}
        for variant in 'ABCD':
            directory=corrected if variant=='A' else original
            record=read(directory/'records'/(case['question_id']+'-'+variant+'.json'))
            if record['status']!='completed':
                raise ValueError('A selected outcome did not complete')
            result=read(directory/record['result_file'])
            if fingerprint(result)!=record['result_sha256']:
                raise ValueError('Result hash mismatch')
            diagnostics=output_diagnostics(result)
            if not diagnostics['structurally_usable']:
                raise ValueError('Selected outcome is structurally unusable')
            rows.append({**record,**diagnostics})
            per_case[variant]=record['retrieval']['mean_full_evidence_recall']
            if variant=='A':
                if [t['tool_name'] for t in result['tool_calls']]!=['search_research_paper']:
                    raise ValueError('A must execute exactly one body search')
                sources=result['registered_sources']
                clipped=score_context(sources[:5],chunks,case['targets'],bindings,alignments)
                if clipped['mean_full_evidence_recall'] is not None:
                    clipped_scores.append(clipped['mean_full_evidence_recall'])
                if len(sources)>5:
                    deviations.append({'question_id':case['question_id'],'observed_chunks':len(sources),
                        'observed_recall':record['retrieval']['mean_full_evidence_recall'],
                        'offline_first5_recall':clipped['mean_full_evidence_recall'],
                        'original_generation_preserved':True})
            elif variant=='D':
                sources={(s['paper_id'],s['chunk_id']):s for task in result['multi_agent']['initial_tasks'] for s in task['sources']}
                pool=score_context(list(sources.values()),chunks,case['targets'],bindings,alignments)
                worker_pool.append({'question_id':case['question_id'],'candidate_chunks':len(sources),
                    'worker_union_recall':pool['mean_full_evidence_recall'],
                    'selected_recall':record['retrieval']['mean_full_evidence_recall'],
                    'diagnostic_only':'Candidate union exceeds the final evidence budget; not an equal-budget answer.'})
        paired.append({'question_id':case['question_id'],'recall':per_case})
    report=summarize(rows)
    for variant in 'ABCD':
        directory=corrected if variant=='A' else original
        count,tokens=0,0
        for path in (directory/'model_io').glob('*-'+variant+'/*/*.json'):
            item=read(path)
            if (item['status']!='completed' or fingerprint(item['request'])!=item['request_sha256']
                    or fingerprint(item['response'])!=item['response_sha256']):
                raise ValueError('Recorded model I/O mismatch')
            usage=item['response']['usage']
            count+=1
            tokens+=usage.get('prompt_tokens',usage.get('input_tokens',0))+usage.get('completion_tokens',usage.get('output_tokens',0))
        metrics=report['variants'][variant]
        if count!=metrics['model_calls'] or tokens!=metrics['input_tokens']+metrics['output_tokens']:
            raise ValueError('Recorded model I/O totals differ from the report')
    snapshots={}
    for name,manifest in [('A',new),('BCD',old)]:
        folder=ROOT/'data/multi_agent_benchmark_audits'/manifest['identity'][:16]/'source_snapshot'
        for filename,digest in read(folder.parent/'source_hashes.json').items():
            if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=digest:
                raise ValueError('Original source snapshot changed')
        snapshots[name]=str(folder.relative_to(ROOT)).replace('\\','/')
    a,d=report['variants']['A'],report['variants']['D']
    eligible=[p for p in paired if p['recall']['A'] is not None and p['recall']['D'] is not None]
    report.update(version='validated-cross-run-comparison-v1',valid_result_count=len(rows),
        source_runs={'A':str(corrected),'BCD':str(original)},source_identities={'A':new['identity'],'BCD':old['identity']},
        code_revisions={'A':new['inputs']['code'],'BCD':old['inputs']['code']},source_snapshots=snapshots,
        matched_inputs=['model','dataset','questions','index_artifacts','logical_call_cap'],
        original_invalid_A_excluded=12,human_review_status='pending',paired_recall=paired,
        D_vs_A={'recall_difference_pp':100*(d['mean_full_evidence_recall']-a['mean_full_evidence_recall']),
            'token_ratio':(d['input_tokens']+d['output_tokens'])/(a['input_tokens']+a['output_tokens']),
            'p50_latency_ratio':d['p50_seconds']/a['p50_seconds'],
            'D_wins':sum(p['recall']['D']>p['recall']['A'] for p in eligible),
            'A_wins':sum(p['recall']['A']>p['recall']['D'] for p in eligible),
            'ties':sum(p['recall']['A']==p['recall']['D'] for p in eligible)},
        A_evidence_cap_deviations=deviations,
        A_offline_first5_recall=sum(clipped_scores)/len(clipped_scores),
        worker_selection_diagnostics=worker_pool,
        limitations=['Different chronological code cohorts and independent model generations.',
            'A neighbor expansion exceeded the five-chunk cap in four cases, within the character budget.',
            'Offline first-five scores preserve recall; answers and Token counts still use their original generation inputs.',
            'Ten gold-eligible questions across three papers; gold labels are AI-authored and human review is pending.',
            'Evidence recall is not answer correctness; candidate-union scores are only diagnostics.'])
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,default=ROOT/'data/multi_agent_benchmark/20261123T141641Z-ef205f72')
    parser.add_argument('--corrected-report',type=Path,default=ROOT/'results/multi_agent_baseline_fixed.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/multi_agent_validated_comparison.json')
    args=parser.parse_args()
    report=compare(args.original,resolve(read(args.corrected_report)['run']))
    write(args.output,report)
    print(json.dumps({k:report[k] for k in ('valid_result_count','D_vs_A','A_offline_first5_recall','A_evidence_cap_deviations')},indent=2))


if __name__=='__main__':
    main()
