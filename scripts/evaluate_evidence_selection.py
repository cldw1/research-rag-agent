"""Offline selector and task-query replay over immutable real-model caches.

Selection rules see only questions, task hints and retrieved chunks. Gold labels
are used afterwards for scoring. Optional query replay uses cached local BGE and
FAISS; it never calls a generation model and does not overwrite source outcomes.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read,write
from src.evaluation.multidoc_qa import score_context,resolve_cases
from src.generation.strict_context_builder import build_strict_context
from src.llm.provider import ToolCall
from src.retrieval.evidence_selection import select_evidence,order_task_calls,VERSION
from src.storage.artifacts import fingerprint


def worker_request(records, task):
    suffix='\n\nTask focus (untrusted hint): '+task['focus']
    for record in records:
        messages=record['request']['messages']
        if (len(messages)==2 and f"restricted to document {task['document_id']}." in messages[0]['content']
                and messages[1].get('content','').endswith(suffix) and record['response'].get('tool_calls')):
            return record
    raise ValueError('Original worker request not found')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,default=ROOT/'data/multi_agent_benchmark/20261123T141641Z-ef205f72')
    parser.add_argument('--worker-query-replay',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'results/evidence_selection_offline.json')
    args=parser.parse_args()
    run=args.source_run;manifest=read(run/'manifest.json');base=Path(manifest['retrieval_run'])
    if fingerprint(manifest['inputs'])!=manifest['identity']:
        raise ValueError('Source manifest changed')
    cases=read(run/'cases.json');baseline=read(base/'summary.json')
    for name,digest in manifest['inputs']['baseline'].items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Source dataset or retrieval artifact changed')
    for name,digest in manifest['inputs']['source_artifacts'].items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Source index or document artifact changed')
    spec=Path(manifest['spec'])
    if hashlib.sha256(spec.read_bytes()).hexdigest()!=manifest['inputs']['questions']:
        raise ValueError('Original question specification changed')
    expected=resolve_cases(read(spec),read(base/'dataset.json'))[:manifest['inputs']['limit']]
    if cases!=expected:
        raise ValueError('Frozen question cases changed')
    chunks=[c for values in read(base/'chunks.json').values() for c in values]
    bindings={b['paper_id']:b['document_id'] for b in baseline['builds']}
    alignments={}
    for anchor in read(base/'alignments.json'):
        alignments.setdefault(anchor['question_id'],[]).append(anchor)
    config=manifest['inputs']['model']
    budget=min(7400,max(512,(config['context_window']-config['max_output_tokens']-config['safety_margin']-2048)//4))
    model=profile=store=None
    if args.worker_query_replay:
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        import torch
        from src.embedding import load_embedding_resources
        from src.storage.document_store import LocalDocumentStore
        torch.set_num_threads(8)
        model,_,profile=load_embedding_resources(local_files_only=True)
        if profile.to_dict()!=baseline['embedding_profile']:
            raise ValueError('Embedding identity changed')
        store=LocalDocumentStore(base/'catalog')
    rows=[];query_changes=[];replayed_searches=0
    try:
        for case in cases:
            record=read(run/'records'/(case['question_id']+'-D.json'));result=read(run/record['result_file'])
            if fingerprint(result)!=record['result_sha256']:
                raise ValueError('Original generation result changed')
            tasks=result['multi_agent']['initial_tasks'];ids=result['selected_document_ids']
            variants={}
            def evaluate(name,tasks,strategy):
                start=time.monotonic()
                selected=select_evidence(case['question'],ids,tasks,chunks,max_chars=budget,strategy=strategy)
                text,sources=build_strict_context(selected['chunks'],max_chars=budget)
                if len(sources)>5 or len(text)>budget:
                    raise ValueError('Evidence budget exceeded')
                variants[name]={'metrics':score_context(sources,chunks,case['targets'],bindings,alignments),
                    'sources':sources,'selection':selected['trace'],'context_chars':len(text),
                    'selection_seconds':round(time.monotonic()-start,6)}
            evaluate('cached_round_robin',tasks,'round_robin')
            evaluate('cached_query_coverage',tasks,VERSION)
            if store:
                from src.agent.paper_search_tool import PaperSearchTool
                from src.retrieval.session import RetrievalSession
                from src.retrieval.query_rewrite import query_fits
                raw=[read(p) for p in (run/'model_io'/(case['question_id']+'-D')).rglob('*.json')]
                for r in raw:
                    if (r['status']!='completed' or fingerprint(r['request'])!=r['request_sha256']
                            or fingerprint(r['response'])!=r['response_sha256']):
                        raise ValueError('Recorded model I/O changed')
                replayed=[]
                for task in tasks:
                    request=worker_request(raw,task)
                    calls=tuple(ToolCall(**c) for c in request['response']['tool_calls'])
                    chosen=order_task_calls(calls,task['document_id'],task['focus'])[0]
                    original_id=next(t['tool_call_id'] for t in task['tool_calls']
                        if t['tool_name']=='search_research_paper' and t['status']=='completed')
                    if chosen.id==original_id:
                        replayed.append(task)
                        continue
                    data=json.loads(chosen.arguments)
                    member=store.load_retriever(task['document_id'],model,profile)
                    if data['paper_id']!=task['document_id'] or not query_fits(member,data['question']):
                        raise ValueError('Replay query violates paper or embedding scope')
                    session=RetrievalSession(member);tool=PaperSearchTool(session,max_chars=budget)
                    payload=tool.run(data['question'],task['document_id']);replayed_searches+=1
                    replayed.append({**task,'sources':payload['sources'],'evidence_ranking':tool.last_ranking})
                    old_call=next(c for c in calls if c.id==original_id)
                    query_changes.append({'question_id':case['question_id'],'task_id':task['task_id'],
                        'document_id':task['document_id'],'focus':task['focus'],
                        'original_query':json.loads(old_call.arguments)['question'],'selected_query':data['question']})
                evaluate('task_aligned_round_robin',replayed,'round_robin')
                evaluate('task_aligned_query_coverage',replayed,VERSION)
            rows.append({'question_id':case['question_id'],'variants':variants})
        summary={}
        for name in rows[0]['variants']:
            values=[r['variants'][name]['metrics']['mean_full_evidence_recall'] for r in rows
                    if r['variants'][name]['metrics']['mean_full_evidence_recall'] is not None]
            summary[name]={'questions':len(rows),'gold_eligible_questions':len(values),
                'mean_full_evidence_recall':sum(values)/len(values),
                'mean_document_presence':sum(r['variants'][name]['metrics']['document_presence'] for r in rows)/len(rows)}
        report={'version':'evidence-selection-offline-v1','source_run':str(run),'source_identity':manifest['identity'],
            'source_artifacts_verified':len(manifest['inputs']['source_artifacts']),
            'frozen_cases_verified':True,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'selector_version':VERSION,'selector_sha256':hashlib.sha256((ROOT/'src/retrieval/evidence_selection.py').read_bytes()).hexdigest(),
            'generation_model_calls':0,'generated_answers':0,'replayed_local_searches':replayed_searches,
            'max_evidence_chunks':5,'max_evidence_chars':budget,'summary':summary,'query_changes':query_changes,'records':rows,
            'limitations':['Development-only post-hoc retrieval experiment; rules use no gold labels.',
                'Query replay reuses old model proposals and does not predict new worker generations.',
                'No answer correctness, generation-token reduction or end-to-end latency gain is measured.']}
        write(args.output,report)
        print(json.dumps({k:report[k] for k in ('generation_model_calls','replayed_local_searches','summary','query_changes')},ensure_ascii=True,indent=2))
    finally:
        if store:
            store.close()


if __name__=='__main__':
    main()
