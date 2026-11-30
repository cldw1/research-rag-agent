"""Run pinned M120/E70, R100/I100/B55 and cost/memory/repair comparisons.

An explicit --execute starts real model calls. Phases resume confirmed responses.
The I100 NLU probe is experimental, separately labeled from the production agent.
"""

import argparse
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Event

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read, write, usage_metrics
from src.evaluation.reference_protocol import (ARMS,SYSTEMIC_ERRORS,jsonl,validate_datasets,normalized_chunks,
    build_retriever,plans,policies,run_dialogue,judge_record,summarize,run_intent_probe,summarize_intent,run_retrieval,run_rewrite_probe)
from src.llm.provider import ModelConfig,ModelError,check_public_target
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import implementation_fingerprint


def model_factory(config, key, environment_proxy):
    if not environment_proxy:
        from src.llm.factory import create_provider
        return lambda:create_provider(config,key)
    # Explicit experiment-only opt-in; production provider remains unchanged.
    from src.llm.provider import OpenAICompatibleProvider
    class ProxyProvider(OpenAICompatibleProvider):
        def __init__(self):
            from openai import OpenAI,DefaultHttpxClient
            client=OpenAI(api_key=key,base_url=config.base_url,timeout=60,max_retries=0,
                http_client=DefaultHttpxClient(trust_env=True,follow_redirects=False))
            super().__init__(config,key,client=client)
        def close(self):
            self.client.close()
    return ProxyProvider


def collect(run):
    records=[]
    for path in (run/'outcomes').glob('*/*/turns/*.json'):
        row=read(path)
        if fingerprint(row['result'])!=row['result_sha256']:
            raise ValueError('Answer checkpoint changed')
        records.append(row)
    return records


def reuse_confirmed(source,run,inputs):
    """Reuse exact completed API responses; keep unconfirmed source attempts visible."""
    source=Path(source)
    old=read(source/'manifest.json')['inputs']
    if any(old[k]!=inputs[k] for k in
            ('suite','task_config','dataset_sha','corpus_sha','environment_proxy')):
        raise ValueError('Confirmed reuse requires identical suite/data/model/network settings')
    copied=unknown=rejected=pending=0
    for path in source.rglob('*.json'):
        relative=path.relative_to(source)
        if 'model_io' not in relative.parts:
            continue
        record=read(path)
        if record['status']=='rejected':
            rejected+=1;continue
        if record['status']!='completed':
            unknown+=1
            if len(path.stem)==64:
                if fingerprint(record['request'])!=record['request_sha256'] or record['request_sha256']!=path.stem:
                    raise ValueError('Reusable pending request hash mismatch')
                # Import only the pending intent, never an unconfirmed response.
                # A new run must not silently bypass --retry-unknown.
                write(run/relative,{**record,'inherited_from_run':str(source)})
                pending+=1
            continue
        if len(path.stem)!=64:
            continue
        if (fingerprint(record['request'])!=record['request_sha256']
                or record['request_sha256']!=path.stem
                or fingerprint(record['response'])!=record['response_sha256']):
            raise ValueError('Reusable response hash mismatch')
        expected_config=inputs['judge_config'] if relative.parts[0]=='judgments' else inputs['task_config']
        if record['request']['config']!=expected_config:
            # Different judge settings do not invalidate usable task responses.
            continue
        write(run/relative,record)
        copied+=1
    write(run/'reuse_provenance.json',{'source_run':str(source),'source_manifest_sha256':fingerprint(read(source/'manifest.json')),
        'completed_responses_copied':copied,'unconfirmed_source_attempts_not_copied':unknown-pending,
        'unconfirmed_request_markers_copied':pending,
        'local_rejections_not_copied':rejected,
        'policy':'Current exact request/config hashes decide response reuse. Pending intents require explicit retry; prior unknown billing remains unknown.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=[*ARMS,'retrieval'],default='main')
    parser.add_argument('--root',type=Path,default=ROOT/'data/reference_protocol/upstream')
    parser.add_argument('--run',type=Path,help='Existing run to resume; never overwrite another run')
    parser.add_argument('--reuse-confirmed',type=Path,help='Import exact confirmed API responses into a new run')
    parser.add_argument('--phase',choices=['prepare','run','judge','summarize','all'],default='prepare')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--environment-proxy',action='store_true',help='Use configured system proxy for this experiment only')
    parser.add_argument('--retry-unknown',action='store_true')
    parser.add_argument('--model',default='deepseek-flash')
    parser.add_argument('--judge-model',default='deepseek-flash')
    parser.add_argument('--embedding',choices=['small','m3'],default='small')
    parser.add_argument('--reranker',choices=['none','base','minilm'],default='none')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--max-new-calls',type=int,default=2048)
    parser.add_argument('--limit-dialogues',type=int)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 1<=args.workers<=4 or not 1<=args.max_new_calls<=10000 or args.limit_dialogues is not None and args.limit_dialogues<1:
        parser.error('Invalid workers, call budget or dialogue limit')
    if args.phase in ('run','judge','all') and not args.execute:
        parser.error('Real evaluation phases require --execute')
    raw_chunks=jsonl(args.root/'corpus/chunks.jsonl')
    validation=validate_datasets(args.root,raw_chunks)
    chunks=normalized_chunks(raw_chunks)
    config=ModelConfig(model=args.model,temperature=0,max_output_tokens=2500,stream=False)
    judge_config=ModelConfig(model=args.judge_model,temperature=0,max_output_tokens=900,stream=False)
    key=None
    if args.execute and args.phase in ('run','judge','all') and args.suite!='retrieval':
        from dotenv import load_dotenv
        load_dotenv(ROOT/'.env',override=False)
        key=os.getenv('DEEPSEEK_API_KEY','').strip()
        try:
            if not key or key=='your_deepseek_api_key_here':
                raise ModelError('missing_key','Configure DEEPSEEK_API_KEY before evaluation')
            # Check before creating any run, ledger or answer records. This is
            # address validation only; actual API errors still stop the run.
            check_public_target(config.base_url)
        except ModelError as exc:
            print('Evaluation blocked before model calls: '+exc.code+'; '+str(exc),file=sys.stderr,flush=True)
            return 2
    dataset_sha={name:fingerprint(jsonl(args.root/'eval/data'/(name+'.jsonl'))) for name in validation['counts']}
    code={'implementation':implementation_fingerprint(),
          'runner':fingerprint(Path(__file__).read_text(encoding='utf-8'))}
    inputs={'version':'paperagent-reference-local-v1','suite':args.suite,'task_config':config.to_dict(),
            'judge_config':judge_config.to_dict(),'environment_proxy':args.environment_proxy,
            'dataset_sha':dataset_sha,'corpus_sha':fingerprint(chunks),'limit_dialogues':args.limit_dialogues,'code':code,
            'retrieval_profile':{'embedding':args.embedding,'reranker':args.reranker}}
    run=args.run or ROOT/'data/reference_protocol/runs'/(args.suite+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])
    if args.run:
        manifest=read(run/'manifest.json')
        if args.phase!='summarize' and manifest['inputs']!=inputs:
            raise ValueError('Code, corpus, dataset or config changed; prepare a new run')
        dialogues=read(run/'dialogues.json')
        if fingerprint(dialogues)!=manifest['dialogues_sha256']:
            raise ValueError('Frozen dialogue plan changed')
    else:
        dialogues=plans(args.root,args.suite,chunks) if args.suite!='retrieval' else []
        if args.limit_dialogues:
            dialogues=dialogues[:args.limit_dialogues]
        run.mkdir(parents=True,exist_ok=False)
        write(run/'dialogues.json',dialogues)
        manifest={'inputs':inputs,'dialogues_sha256':fingerprint(dialogues),'validation':validation,
                  'reference':read(ROOT/'benchmarks/reference_protocol/upstream_manifest.json'),
                  'arms':list(ARMS.get(args.suite,('dense','hybrid','hybrid_rerank'))),
                  'policies':{arm:[__import__('dataclasses').asdict(p) for p in policies(args.suite,arm)]
                              for arm in ARMS.get(args.suite,())}}
        write(run/'manifest.json',manifest)
        for path in (ROOT/'src').rglob('*.py'):
            target=run/'source_snapshot'/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
        target=run/'source_snapshot/scripts/run_reference_protocol.py'
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(Path(__file__).read_bytes())
    arms=manifest['arms'];expected=sum(len(d['turns']) for d in dialogues)*len(arms)
    print('Run: '+str(run),flush=True)
    print(f'{args.suite}: {len(dialogues)} dialogues, {expected} arm-turns; maximum {args.max_new_calls} new calls.',flush=True)
    if args.reuse_confirmed:
        reuse_confirmed(args.reuse_confirmed,run,inputs)
    errors=[];new_calls=0;lock=Lock();stopped=Event()
    def reserve():
        nonlocal new_calls
        with lock:
            if stopped.is_set() or new_calls>=args.max_new_calls:
                raise ModelError('evaluation_call_budget','New-call budget reached or systemic failure')
            new_calls+=1
    def failed(label,exc):
        code=getattr(exc,'code',type(exc).__name__)
        http_status=getattr(exc,'http_status',None)
        with lock:
            errors.append({'case':label,'error_code':code,'http_status':http_status})
            if code in SYSTEMIC_ERRORS:
                stopped.set()
        detail=f' (HTTP {http_status})' if http_status else ''
        print(label+': '+code+detail,flush=True)
    factory=judge_factory=None
    if key is not None:
        factory=model_factory(config,key,args.environment_proxy)
        judge_factory=model_factory(judge_config,key,args.environment_proxy)
    retriever=None
    if args.execute and args.phase in ('run','all'):
        if args.suite in ('retrieval','main','boundary','e2e'):
            from src.embedding import MODEL_NAME, MULTILINGUAL_MODEL
            cache='embedding_cache' if args.embedding=='small' else 'embedding_cache_m3'
            retriever=build_retriever(chunks,ROOT/'data/reference_protocol'/cache,
                model_name=MODEL_NAME if args.embedding=='small' else MULTILINGUAL_MODEL)
            if args.reranker!='none' and args.suite!='retrieval':
                from src.retrieval.cross_encoder import RerankPolicy,RerankedRetriever
                name='BAAI/bge-reranker-base' if args.reranker=='base' else 'cross-encoder/ms-marco-MiniLM-L6-v2'
                retriever=RerankedRetriever(retriever,RerankPolicy(enabled=True,model_name=name,candidate_k=40,fallback=False))
        if args.suite=='retrieval':
            try:
                from src.retrieval.cross_encoder import RerankPolicy
                name='BAAI/bge-reranker-base' if args.reranker=='base' else 'cross-encoder/ms-marco-MiniLM-L6-v2'
                result=run_retrieval(jsonl(args.root/'eval/data/R.jsonl'),retriever,run/'retrieval',
                    modes=('dense','hybrid') if args.reranker=='none' else ('dense','hybrid','hybrid_rerank'),
                    rerank_policy=RerankPolicy(enabled=True,model_name=name,candidate_k=40,fallback=False))
                write(run/'retrieval_summary.json',result)
            except Exception as exc:
                failed('retrieval',exc)
        else:
            def task(dialogue,arm):
                if stopped.is_set():
                    return
                try:
                    if args.suite=='intent':
                        run_intent_probe(dialogue['turns'][0],config,factory,run/'intent'/dialogue['id'],
                                         reserve=reserve,retry_unknown=args.retry_unknown)
                    elif args.suite=='rewrite':
                        run_rewrite_probe(dialogue['turns'][0],chunks,config,factory,run/'rewrite'/dialogue['id'],
                                          reserve=reserve,retry_unknown=args.retry_unknown)
                    else:
                        run_dialogue(dialogue,args.suite,arm,chunks,retriever,config,factory,
                                     run/'outcomes'/dialogue['id']/arm,reserve=reserve,retry_unknown=args.retry_unknown)
                    print(dialogue['id']+'/'+arm+': completed',flush=True)
                except Exception as exc:
                    failed(dialogue['id']+'/'+arm,exc)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures=[pool.submit(task,d,a) for d in dialogues for a in arms]
                for f in as_completed(futures):
                    f.result()
    records=collect(run)
    gold_by_id={r['id']:r for d in dialogues for r in d['turns']}
    canonical={c['chunk_id']:c for c in chunks}
    for gold in gold_by_id.values():
        ids=gold.get('ground_truth_chunk_ids',[r['chunk_id'] for r in gold.get('references',[])])
        gold['gold_source_passages']=[canonical[cid] for cid in ids]
    if args.execute and args.phase in ('judge','all') and not stopped.is_set() and args.suite not in ('retrieval','intent','rewrite'):
        def judge(row):
            if stopped.is_set():
                return
            try:
                judge_record(row,gold_by_id[row['id']],judge_config,judge_factory,run/'judgments'/row['arm']/row['id'],
                             reserve=reserve,retry_unknown=args.retry_unknown)
            except Exception as exc:
                failed(row['id']+'/judge',exc)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(judge,r) for r in records]):
                f.result()
    judgments={}
    by_key={(r['arm'],r['id']):r for r in records}
    for path in (run/'judgments').glob('*/*/judgment.json'):
        row=read(path);key=(path.parent.parent.name,path.parent.name)
        if (key not in by_key or row['result_sha256']!=by_key[key]['result_sha256']
                or fingerprint(row['judgment'])!=row['judgment_sha256']):
            raise ValueError('Stale independent judgment')
        judgments[key]=row
    e_ids={r['source_turn_id'] for r in jsonl(args.root/'eval/data/E.jsonl')}
    summary=summarize(records,judgments,gold_by_id,e_ids,expected)
    if args.suite=='intent':
        probes=[read(p) for p in (run/'intent').glob('*/probe.json')]
        summary['intent_diagnostic']=summarize_intent(probes)
        summary['status']='completed' if len(probes)==len(dialogues) else 'partial' if probes else 'prepared'
    if args.suite=='retrieval':
        summary['retrieval']=read(run/'retrieval_summary.json') if (run/'retrieval_summary.json').exists() else None
        summary['status']='completed' if summary['retrieval'] else 'prepared'
    if args.suite=='rewrite':
        probes=[read(p) for p in (run/'rewrite').glob('*/probe.json')]
        summary['rewrite']={'expected':len(dialogues),'tested':len(probes),
            'rewritten_or_unchanged':sum(r['meta']['status'] in ('rewritten','unchanged') for r in probes),
            'surface_all_preserved_rate':sum(r['surface_all_preserved'] for r in probes)/len(probes) if probes else None,
            'semantic_accuracy':None,'semantic_review_pending':True}
        summary['status']='completed' if len(probes)==len(dialogues) else 'partial' if probes else 'prepared'
    ledger=[read(p) for p in run.rglob('model_io/**/*.json')]
    remote_ledger=[r for r in ledger if r['status']!='rejected']
    summary.update(run=str(run),suite=args.suite,new_calls_this_command=new_calls,errors=errors,
        raw_api_ledger={'attempts':len(ledger),'unknown_attempts':sum(r['status'] not in ('completed','rejected') for r in ledger),
                        'local_rejections':len(ledger)-len(remote_ledger),
                        **usage_metrics([r.get('response',{}).get('usage',{}) for r in remote_ledger])},
        judge_usage=usage_metrics([r.get('response',{}).get('usage',{}) for p in (run/'judgments').rglob('model_io/**/*.json') for r in [read(p)] if r['status']!='rejected']),
        task_usage_all_attempts=usage_metrics([r.get('response',{}).get('usage',{}) for p in (run/'outcomes').rglob('model_io/**/*.json') for r in [read(p)] if r['status']!='rejected']),
        reference_datasets=validation)
    if (run/'reuse_provenance.json').exists():
        summary['reused_prior_run']=read(run/'reuse_provenance.json')
    if errors and not records and args.suite not in ('intent','retrieval'):
        summary['status']='blocked'
    write(run/'summary.json',summary)
    if args.output:
        write(args.output,summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return 2 if errors else 0


if __name__=='__main__':
    raise SystemExit(main())
