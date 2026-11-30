"""Prepare/run/replay pinned real-paper A/B/C/D development experiments.

Preparation and --replay do not call a model. --execute enables paid requests.
Human review is required for correctness/faithfulness; verifier acceptance is
reported separately. Completed case outcomes are reused only with matching inputs.
"""

import argparse
import os
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.evaluation.multi_agent import read, write, summarize, usage_metrics, RecordingProvider, verify_manifest, output_diagnostics
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import implementation_fingerprint
from src.agent.multi_runtime import MultiAgentPolicy, AgentRuntime, BudgetProvider, safe_code
from src.llm.provider import ModelConfig
from src.retrieval.cross_encoder import RerankPolicy


def inputs(args):
    from src.evaluation.pdf_benchmark import sha256
    names = ('dataset.json','summary.json','chunks.json','alignments.json')
    baseline = {n:sha256((args.retrieval_run/n).read_bytes()) for n in names}
    artifacts = {str(p.relative_to(args.retrieval_run)).replace('\\','/'):sha256(p.read_bytes())
                 for directory in ('indexes','objects') for p in sorted((args.retrieval_run/'catalog'/directory).rglob('*')) if p.is_file()}
    verification_mode=getattr(args,'verification_mode','legacy')
    config = ModelConfig(model=args.model, temperature=0,
        max_output_tokens=getattr(args,'max_output_tokens',None) or (2500 if verification_mode=='claims-v1' else 1200))
    return {'version':'multi-agent-benchmark-v5-claim-coverage-rerank', 'code':implementation_fingerprint(),
            'runner':sha256(Path(__file__).read_bytes()), 'baseline':baseline, 'source_artifacts':artifacts,
            'questions':sha256(args.spec.read_bytes()), 'model':config.to_dict(),
            'variants':args.variants, 'limit':args.limit, 'question_ids':args.question_id, 'max_model_calls':args.max_calls,
            'verification_mode':verification_mode, 'rerank':getattr(args,'rerank',False),
            'evidence':{'max_chunks':5,'max_chars':7400,'single_tool_calls':1,'single_body_search_only':True,
                        'single_search_scope':'all_selected','single_cap_after_neighbor_expansion':True,
                        'B_selection':'round_robin','CD_selection':'query-coverage-v1',
                        'worker_search':'assigned_body_only_task_aligned_first'},
            'memory':'off_for_isolated_first_turn_comparison', 'gold_review_status':'independent_human_review_pending'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval-run',type=Path,default=ROOT/'data/pdf_benchmark/runs/20261115T165227Z-1bd0349b')
    parser.add_argument('--spec',type=Path,default=ROOT/'benchmarks/multidoc_qa/questions.json')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--replay',action='store_true',help='Rebuild metrics from saved outcomes; no model calls')
    parser.add_argument('--retry-unknown',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--reviews',type=Path)
    parser.add_argument('--model',default='deepseek-flash')
    parser.add_argument('--variants',nargs='+',choices=list('ABCD'),default=list('ABCD'))
    parser.add_argument('--limit',type=int,default=12)
    parser.add_argument('--question-id',nargs='+',help='Select known case IDs in dataset order before applying --limit')
    parser.add_argument('--max-calls',type=int,default=16)
    parser.add_argument('--verification-mode',choices=['legacy','claims-v1'],default='legacy')
    parser.add_argument('--rerank',action='store_true',help='Enable cached local Cross-Encoder in every arm')
    parser.add_argument('--max-output-tokens',type=int)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.execute and args.replay:
        parser.error('--replay cannot execute models')
    if not 1 <= args.limit <= 200 or len(set(args.variants)) != len(args.variants) or not 8 <= args.max_calls <= 32:
        parser.error('Invalid case/variant/call limits')
    identity = inputs(args)
    from src.evaluation.multidoc_qa import resolve_cases, score_context
    cases = resolve_cases(read(args.spec),read(args.retrieval_run/'dataset.json'))
    if args.question_id:
        if len(set(args.question_id))!=len(args.question_id) or set(args.question_id)-{c['question_id'] for c in cases}:
            parser.error('Question IDs must be unique and exist in the frozen dataset')
        cases=[c for c in cases if c['question_id'] in args.question_id]
    cases=cases[:args.limit]
    run = args.resume or ROOT/'data/multi_agent_benchmark'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    if args.resume:
        verify_manifest(run,identity)
        if read(run/'cases.json') != cases:
            raise ValueError('Frozen case snapshot changed')
    else:
        run.mkdir(parents=True,exist_ok=False)
        write(run/'manifest.json',{'identity':fingerprint(identity),'inputs':identity,'retrieval_run':str(args.retrieval_run),'spec':str(args.spec)})
        write(run/'cases.json',cases)
    print('Run: '+str(run),flush=True)
    if args.execute:
        execute(args,run,cases,identity,score_context)
    records, pack = [], []
    for case in cases:
        for variant in args.variants:
            path = run/'records'/(case['question_id']+'-'+variant+'.json')
            if not path.exists():
                continue
            record = read(path)
            if record.get('status')=='completed':
                result = read(run/record['result_file'])
                if fingerprint(result) != record['result_sha256']:
                    raise ValueError('Saved result changed')
                pack.append({'question_id':case['question_id'],'variant':variant,'result_sha256':record['result_sha256'],
                    'question':case['question'],'answer':result['answer'], 'sources':record['source_texts'],
                    'reference_targets':case['targets'],'human_reviewed':False,'reviewer':'',
                    'answer_correct':None,'citation_supported':None,'ownership_correct':None,'missing_information_correct':None})
            records.append(record)
    reviews = read(args.reviews) if args.reviews else []
    summary = summarize(records,reviews)
    preflight = read(run/'preflight.json') if (run/'preflight.json').exists() else None
    summary.update(run=str(run.relative_to(ROOT)).replace('\\','/') if run.is_relative_to(ROOT) else str(run),
        expected_cases=len(cases)*len(args.variants), completed_cases=sum(r['status']=='completed' for r in records),
        status='completed' if len(records)==len(cases)*len(args.variants) and all(r['status']=='completed' for r in records)
               else 'partial' if records else 'prepared', gold_annotation_policy='AI-authored; independent human review pending')
    if preflight:
        summary['preflight'] = preflight
        if preflight['status']=='blocked' and not records:
            summary['status'] = 'blocked'
    write(run/'summary.json',summary)
    write(run/'review_pack.json',pack)
    if args.output:
        write(args.output,summary)
    print(__import__('json').dumps(summary,ensure_ascii=False,indent=2))
    return 0


def execute(args, run, cases, identity, score_context):
    from dotenv import load_dotenv
    from src.llm.factory import create_provider
    from src.llm.provider import check_public_target
    from src.embedding import load_embedding_resources
    from src.storage.document_store import LocalDocumentStore
    from src.storage.backup import create_backup, restore_backup
    from src.storage.conversations import ConversationStore
    from src.chat_service import ResearchChatService
    from src.agent.research_memory import MemoryPolicy
    load_dotenv(ROOT/'.env',override=False)
    config = ModelConfig(**identity['model'])
    key = os.getenv('DEEPSEEK_API_KEY','').strip()
    if not key or key=='your_deepseek_api_key_here':
        raise ValueError('Configure DEEPSEEK_API_KEY')
    try:
        check_public_target(config.base_url)
        write(run/'preflight.json',{'status':'passed'})
    except Exception as exc:
        write(run/'preflight.json',{'status':'blocked','error_code':safe_code(exc),'completed_model_evaluations':0})
        print('Model preflight blocked: '+safe_code(exc),flush=True)
        return
    if not (run/'catalog').exists():
        source = LocalDocumentStore(args.retrieval_run/'catalog')
        try:
            backup = run/'source_backup'
            if not backup.exists():
                create_backup(source,backup)
            restore_backup(backup,run/'catalog')
        finally:
            source.close()
    os.environ['HF_HUB_OFFLINE']='1'
    model, counter, profile = load_embedding_resources(local_files_only=True)
    baseline = read(args.retrieval_run/'summary.json')
    if profile.to_dict() != baseline['embedding_profile']:
        raise ValueError('Embedding profile changed')
    builds = {b['paper_id']:b for b in baseline['builds']}
    alignments = {}
    for anchor in read(args.retrieval_run/'alignments.json'):
        alignments.setdefault(anchor['question_id'],[]).append(anchor)
    store = LocalDocumentStore(run/'catalog')
    try:
        service = ResearchChatService(ConversationStore(store))
        for case in cases:
            pids = [t['paper_id'] for t in case['targets']]
            ids = [builds[p]['document_id'] for p in pids]
            retriever = store.load_scoped_retriever(ids,model,profile)
            for variant in args.variants:
                name = case['question_id']+'-'+variant
                record_path = run/'records'/(name+'.json')
                intent_path = run/'intents'/(name+'.json')
                if record_path.exists():
                    old = read(record_path)
                    if old['status']=='completed' or not args.retry_failed:
                        continue
                elif intent_path.exists() and not args.retry_unknown:
                    print('Skipping unconfirmed intent: '+name,flush=True)
                    continue
                directory = run/'model_io'/name/uuid.uuid4().hex
                factory = lambda:RecordingProvider(create_provider(config,key),directory)
                raw, runtime = factory(), None
                started = time.monotonic()
                write(intent_path,{'question_id':case['question_id'],'variant':variant,'identity':fingerprint(identity)})
                record = {'question_id':case['question_id'],'variant':variant,'status':'failed'}
                try:
                    cid = service.conversations.create(ids,config,'A/B/C/D '+name)
                    provider = raw
                    if variant=='A':
                        runtime = AgentRuntime(MultiAgentPolicy(max_model_calls=args.max_calls))
                        provider = BudgetProvider(raw,runtime,'single')
                    result = service.ask(cid,case['question'],provider,retriever,uuid.uuid4().hex,
                        agent_mode='single' if variant=='A' else 'multi', provider_factory=factory,
                        memory_policy=MemoryPolicy(enabled=False), single_agent_limits={'max_tool_calls':1,'max_rounds':2},
                        single_agent_body_only=variant=='A',
                        rerank_policy=RerankPolicy(enabled=getattr(args,'rerank',False)),
                        multi_agent_policy=MultiAgentPolicy(max_model_calls=args.max_calls,
                            worker_mode='workflow' if variant=='B' else 'agent', verification_enabled=variant=='D',targeted_repair=variant=='D',
                            verification_mode=getattr(args,'verification_mode','legacy'),
                            evidence_selection='round_robin' if variant=='B' else 'query-coverage-v1'))
                    sources = (result.get('rag_context') or {}).get('sources') or result['registered_sources']
                    metrics = score_context(sources,retriever.chunks,case['targets'],dict(zip(pids,ids)),alignments)
                    result_file = 'answers/'+name+'.json'
                    write(run/result_file,result)
                    chunk_map = {c['chunk_id']:c for c in retriever.chunks}
                    record.update(status='completed',result_file=result_file,result_sha256=fingerprint(result),
                        retrieval=metrics, model_calls=result['model_calls'], invalid_citations=len(result['invalid_citations']),
                        verification=result.get('multi_agent',{}).get('answer_status'),
                        source_texts=[{**s,'text':chunk_map[s['chunk_id']]['text']} for s in sources],
                        **output_diagnostics(result),
                        **usage_metrics(result['request_usage']))
                except Exception as exc:
                    record['error_code'] = safe_code(exc)
                    if runtime:
                        record.update(model_calls=len(runtime.state['calls']),**usage_metrics([c['usage'] for c in runtime.state['calls']]))
                    else:
                        io_records = [read(p) for p in directory.glob('*.json')]
                        record.update(model_calls=len(io_records),**usage_metrics([r.get('response',{}).get('usage',{}) for r in io_records]))
                finally:
                    raw.close()
                    if runtime:
                        runtime.close(record['status'])
                record['seconds'] = round(time.monotonic()-started,3)
                write(record_path,record)
                print(name+': '+record['status'],flush=True)
                if record.get('error_code') in ('target_unavailable','request_failed','authentication_failed','model_connection','model_timeout','rate_limited','provider_error'):
                    return
    finally:
        store.close()


if __name__=='__main__':
    raise SystemExit(main())
