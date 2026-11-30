"""Audit immutable live outcomes; never equate a returned response with quality.

Read-only for the source experiment. Export metrics and an optional source-code
snapshot separately before modifying the faulty baseline implementation.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read, write, summarize
from src.evaluation.multidoc_qa import score_context
from src.generation.strict_context_builder import build_strict_context
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import implementation_fingerprint


def audit(run):
    manifest, cases = read(run/'manifest.json'), read(run/'cases.json')
    baseline = Path(manifest['retrieval_run'])
    if not baseline.is_absolute():
        baseline = ROOT / baseline
    for name,digest in manifest['inputs']['baseline'].items():
        if hashlib.sha256((baseline/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Original retrieval artifact changed')
    chunks = [c for values in read(baseline/'chunks.json').values() for c in values]
    by_chunk = {(c['paper_id'],c['chunk_id']):c for c in chunks}
    builds = {b['paper_id']:b['document_id'] for b in read(baseline/'summary.json')['builds']}
    alignments = {}
    for anchor in read(baseline/'alignments.json'):
        alignments.setdefault(anchor['question_id'],[]).append(anchor)
    records, diagnostics, refinements = [], [], []
    model = manifest['inputs']['model']
    evidence_budget = min(7400,max(512,(model['context_window']-model['max_output_tokens']-model['safety_margin']-2048)//4))
    for case in cases:
        for variant in manifest['inputs']['variants']:
            record = read(run/'records'/(case['question_id']+'-'+variant+'.json'))
            if record['status']!='completed':
                records.append(record)
                continue
            result = read(run/record['result_file'])
            if fingerprint(result)!=record['result_sha256']:
                raise ValueError('Original answer/result changed')
            calls = result.get('tool_calls',[])
            body = bool(result.get('evidence_document_ids'))
            protocol = bool(re.search(r'^\s*<[|\uff5c]*DSML[|\uff5c]*\s+(?:calls|invoke|parameter)\b',result['answer'],re.I))
            truncated = bool(result.get('truncated'))
            diagnostics.append({'question_id':case['question_id'],'variant':variant,
                'body_evidence':body,'unexecuted_protocol':protocol,'truncated':truncated,
                'tool_budget_errors':sum(c.get('error_code')=='tool_budget_exceeded' for c in calls),
                'structurally_usable':body and not protocol and not truncated and not result.get('invalid_citations'),
                'answer_status':result.get('multi_agent',{}).get('answer_status')})
            records.append(record)
            if variant=='D':
                tasks = result['multi_agent'].get('initial_tasks',[])
                buckets = [[by_chunk[(s['paper_id'],s['chunk_id'])] for s in task['sources']] for task in tasks]
                ordered = [bucket[i] for i in range(5) for bucket in buckets if i<len(bucket)][:5]
                _, sources = build_strict_context(ordered,max_chars=evidence_budget)
                before = score_context(sources,chunks,case['targets'],builds,alignments)
                refinements.append({'question_id':case['question_id'],'initial_retrieval':before,
                    'final_retrieval':record['retrieval'],
                    'targeted_worker_ids':[t['task_id'] for t in result['multi_agent']['tasks'] if t.get('repair')],
                    'verification':result['multi_agent']['verification']})
    report = summarize(records)
    io_statuses, io_count, io_tokens = {}, 0, 0
    for path in (run/'model_io').rglob('*.json'):
        item = read(path)
        if fingerprint(item['request']) != item['request_sha256']:
            raise ValueError('Recorded model request changed')
        io_statuses[item['status']] = io_statuses.get(item['status'],0)+1
        io_count += 1
        if item['status']=='completed':
            if fingerprint(item['response']) != item['response_sha256']:
                raise ValueError('Recorded model response changed')
            usage = item['response']['usage']
            io_tokens += usage.get('prompt_tokens',usage.get('input_tokens',0))+usage.get('completion_tokens',usage.get('output_tokens',0))
    by_variant = {}
    for variant in manifest['inputs']['variants']:
        rows = [d for d in diagnostics if d['variant']==variant]
        by_variant[variant] = {'returned_results':len(rows),'structurally_usable':sum(r['structurally_usable'] for r in rows),
            'without_body_evidence':sum(not r['body_evidence'] for r in rows),
            'unexecuted_protocol_outputs':sum(r['unexecuted_protocol'] for r in rows),
            'tool_budget_errors':sum(r['tool_budget_errors'] for r in rows)}
    stats = report['variants']
    b, d = stats.get('B',{}), stats.get('D',{})
    token_total = lambda row: row.get('input_tokens',0)+row.get('output_tokens',0)
    report.update(source_run=str(run),source_identity=manifest['identity'],
        source_code_matches_current=manifest['inputs']['code']==implementation_fingerprint(),
        original_result_hashes_verified=True, structural_audit=by_variant,
        comparison_exclusions={'A':'Outline consumed the sole tool slot; all 12 body searches were prevented. Not a valid normal single-agent quality baseline.'},
        observed_D_vs_B={'full_evidence_recall_difference_pp':100*(d['mean_full_evidence_recall']-b['mean_full_evidence_recall']),
            'reported_token_ratio':token_total(d)/token_total(b),'p50_latency_ratio':d['p50_seconds']/b['p50_seconds']},
        attribution_limit='B/C/D generated independent worker searches. Cross-variant differences do not isolate the verifier effect.',
        semantic_accuracy='not_measured; verifier acceptance is not correctness',
        diagnostics=diagnostics,within_D_refinement=refinements)
    report['recorded_model_io'] = {'records':io_count,'status_counts':io_statuses,
        'reported_tokens':io_tokens,'request_and_response_hashes_verified':True}
    before = [r['initial_retrieval']['mean_full_evidence_recall'] for r in refinements if r['initial_retrieval']['mean_full_evidence_recall'] is not None]
    after = [r['final_retrieval']['mean_full_evidence_recall'] for r in refinements if r['final_retrieval']['mean_full_evidence_recall'] is not None]
    report['within_D_summary'] = {'gold_eligible_questions':len(before),
        'derived_evidence_char_budget':evidence_budget,
        'initial_full_evidence_recall':sum(before)/len(before) if before else None,
        'final_full_evidence_recall':sum(after)/len(after) if after else None,
        'targeted_retrieval_cases':[r['question_id'] for r in refinements if r['targeted_worker_ids']]}
    snapshot = ROOT/'data/multi_agent_benchmark_audits'/manifest['identity'][:16]/'source_snapshot'
    hash_path = snapshot.parent/'source_hashes.json'
    if hash_path.exists():
        for name,digest in read(hash_path).items():
            if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Saved original source snapshot changed')
        report['source_snapshot'] = str(snapshot.relative_to(ROOT))
        report['source_snapshot_files_verified'] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'data/multi_agent_benchmark/20261123T141641Z-ef205f72')
    parser.add_argument('--output',type=Path,default=ROOT/'results/multi_agent_live_audit.json')
    parser.add_argument('--snapshot',action='store_true')
    args = parser.parse_args()
    report = audit(args.run)
    if args.snapshot:
        if not report['source_code_matches_current']:
            raise ValueError('Cannot label changed code as the original implementation')
        folder = ROOT/'data/multi_agent_benchmark_audits'/read(args.run/'manifest.json')['identity'][:16]/'source_snapshot'
        source_files = sorted((ROOT/'src').rglob('*.py'))+sorted(ROOT.glob('requirements*.txt'))+[ROOT/'scripts/run_multi_agent_benchmark.py']
        hashes = {}
        for path in source_files:
            destination = folder/path.relative_to(ROOT)
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists() and destination.read_bytes()!=path.read_bytes():
                raise ValueError('Existing source snapshot differs')
            shutil.copyfile(path,destination)
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(folder.parent/'source_hashes.json',hashes)
        report['source_snapshot'] = str(folder.relative_to(ROOT))
    write(args.output,report)
    print(json.dumps({k:report[k] for k in ('structural_audit','observed_D_vs_B','semantic_accuracy')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
