"""Offline replay by default; paid paired tool-loop evaluation only with --execute."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUNS=ROOT/'data'/'tool_loop_benchmark'/'runs'
DATASET=ROOT/'benchmarks'/'tool_loop'/'cases.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Interrupted(Exception):
    pass


class RecordedProvider:
    """Persist request identity and response before allowing the next call.

    Confirmed responses are replayed, never billed again. A call interrupted
    between request and durable response is explicitly unconfirmed.
    """
    def __init__(self,provider,directory,counter,limit,retry_unknown):
        self.provider,self.config=provider,provider.config
        self.directory,self.counter,self.limit=directory,counter,limit
        self.retry_unknown=retry_unknown
        self.responses=[]

    def __getattr__(self,name):
        return getattr(self.provider,name)

    def complete(self,messages,*,tools=None,tool_choice=None):
        from src.llm.provider import Completion,ModelError,ToolCall
        path=self.directory/f'{len(self.responses)+1:02d}.json'
        request={'messages':messages,'tools':tools,'tool_choice':tool_choice}
        identity=digest(request)
        previous=read(path) if path.exists() else None
        if previous:
            if previous['request_sha256']!=identity:
                raise Interrupted('Recorded request differs; do not mix evaluation implementations.')
            if previous['status']=='confirmed':
                data=dict(previous['response'])
                data['tool_calls']=tuple(ToolCall(**c) for c in data['tool_calls'])
                response=Completion(**data)
                self.responses.append(response)
                return response
            if not self.retry_unknown:
                raise Interrupted('Unconfirmed request; inspect journal and use --retry-unknown only if approved.')
        if self.counter['new_calls']>=self.limit:
            raise Interrupted('New API request limit reached; resume with another authorized budget.')
        record={'status':'pending','request_sha256':identity,'request':request,
                'attempts':(previous or {}).get('attempts',0)+1}
        write(path,record)
        self.counter['new_calls']+=1
        try:
            response=self.provider.complete(messages,tools=tools,tool_choice=tool_choice)
        except ModelError as exc:
            write(path,{**record,'error_code':exc.code,'http_status':exc.http_status})
            raise Interrupted(f'API request interrupted: {exc.code}, HTTP {exc.http_status}') from None
        write(path,{**record,'status':'confirmed','response':asdict(response)})
        self.responses.append(response)
        return response


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Use actual DeepSeek API calls; costs apply')
    parser.add_argument('--run',type=Path,help='Resume an existing run of the same mode')
    parser.add_argument('--limit',type=int,help='Number of cases (24 total; live default 8; offline default all)')
    parser.add_argument('--optimized',action='store_true',help='Evaluate only the new evidence-first candidate; retain earlier arms as historical controls')
    parser.add_argument('--case-ids',nargs='+',help='Explicit case IDs for a targeted candidate run')
    parser.add_argument('--max-new-calls',type=int,help='Hard limit of new paid requests per invocation, required with --execute')
    parser.add_argument('--environment-proxy',action='store_true')
    parser.add_argument('--retry-unknown',action='store_true',help='Explicitly retry unconfirmed paid requests; may double-charge')
    args=parser.parse_args()
    if args.execute and (args.max_new_calls is None or not 1<=args.max_new_calls<=1000):
        parser.error('--execute requires --max-new-calls between 1 and 1000')
    if not args.execute and (args.retry_unknown or args.max_new_calls is not None):
        parser.error('Paid-call options require --execute')
    if args.case_ids and (not args.optimized or args.limit is not None):
        parser.error('--case-ids requires --optimized and cannot be combined with --limit')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from src.embedding import load_embedding_resources, MODEL_NAME
    from src.evaluation.tool_loop_benchmark import ARMS,OPTIMIZED_ARM,ScriptedProvider,prepare_corpus,run_case,summarize
    from src.llm.provider import ModelConfig,OpenAICompatibleProvider
    from src.storage.run_checkpoints import implementation_fingerprint
    mode='live_model' if args.execute else 'scripted_replay'
    config=ModelConfig(temperature=0.,max_output_tokens=600)
    dataset=read(DATASET)
    arm_names=[OPTIMIZED_ARM] if args.optimized else list(ARMS)
    chosen_ids=set(args.case_ids or [])
    if chosen_ids and (len(chosen_ids)!=len(args.case_ids) or chosen_ids-{c['id'] for c in dataset['cases']}):
        parser.error('Unknown or duplicate case IDs')
    identity={'dataset_sha256':file_digest(DATASET),'implementation':implementation_fingerprint(),
              'runner_sha256':file_digest(Path(__file__)),'mode':mode,'config':config.to_dict(),'arms':arm_names}
    if args.run:
        run=args.run.resolve()
        if not run.is_relative_to(RUNS.resolve()) or not (run/'manifest.json').is_file():
            parser.error('Run must be an existing tool-loop benchmark run directory')
        manifest=read(run/'manifest.json')
        if manifest['identity']!=identity:
            parser.error('Run identity differs (mode, dataset, implementation or model config)')
        cases=manifest['cases']
        if manifest.get('explicit_case_selection'):
            ids_in_run={c['id'] for c in cases}
            if cases!=[c for c in dataset['cases'] if c['id'] in ids_in_run] or (chosen_ids and chosen_ids!=ids_in_run) or args.limit is not None:
                parser.error('Frozen targeted case selection differs')
        elif cases!=dataset['cases'][:len(cases)] or chosen_ids:
            parser.error('Frozen case sequence differs')
        if args.limit is not None:
            if not len(cases)<=args.limit<=len(dataset['cases']):
                parser.error('Resume may only keep or expand the frozen case prefix')
            cases=dataset['cases'][:args.limit]
        if digest(read(run/'dataset.json'))!=digest(dataset):
            parser.error('Frozen dataset changed')
        for name,expected in manifest['source_sha256'].items():
            if not (run/'sources'/name).is_file() or file_digest(run/'sources'/name)!=expected:
                parser.error('Frozen source changed or missing')
    else:
        limit=args.limit if args.limit is not None else (8 if args.execute else len(dataset['cases']))
        if not 1<=limit<=len(dataset['cases']):
            parser.error('Invalid case limit')
        cases=[c for c in dataset['cases'] if c['id'] in chosen_ids] if chosen_ids else dataset['cases'][:limit]
        run=RUNS/(('live-' if args.execute else 'offline-')+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
        run.mkdir(parents=True)
        write(run/'dataset.json',dataset)
        manifest=None
    lock=run/'running.lock'
    try:
        with lock.open('x',encoding='utf-8') as handle:
            handle.write(str(os.getpid()))
    except FileExistsError:
        parser.error('Run is locked by another invocation or an interrupted process; inspect before resuming')
    store=client=None
    records=[]
    counter={'new_calls':0}
    expected=len(cases)*len(arm_names)
    blocked=None
    print(f'Run: {run}\nMode: {mode}; {len(cases)} cases x {len(arm_names)} arms = {expected} episodes',flush=True)
    try:
        model,token_counter,profile=load_embedding_resources(local_files_only=True,model_name=MODEL_NAME)
        if manifest and manifest['embedding_profile']!=profile.to_dict():
            raise Interrupted('Embedding profile changed; cannot resume')
        store,ids=prepare_corpus(dataset,run,model,token_counter,profile)
        indexes={key:store.active_index_info(did) for key,did in ids.items()}
        if manifest is None:
            manifest={'identity':identity,'cases':cases,'explicit_case_selection':bool(chosen_ids),'embedding_profile':profile.to_dict(),
                      'source_sha256':{p.name:file_digest(p) for p in (run/'sources').iterdir() if p.is_file()},
                      'document_ids':ids,'index_bindings':indexes,'answer_policy':'literal gold proxy; independent human review pending',
                      'protocol':'evidence-first candidate only; compare matched historical arms; no query rewrite or deterministic overview' if args.optimized else 'same source/index/model; two-tool fixed vs eleven-tool fixed vs eleven-tool adaptive; no query rewrite or deterministic overview'}
            write(run/'manifest.json',manifest)
        elif manifest['document_ids']!=ids or manifest['index_bindings']!=indexes:
            raise Interrupted('Document or index identity changed')
        elif manifest['cases']!=cases:
            manifest['cases']=cases
            write(run/'manifest.json',manifest)
        if args.execute:
            from dotenv import load_dotenv
            from openai import OpenAI,DefaultHttpxClient
            load_dotenv(ROOT/'.env',override=False)
            key=os.getenv('DEEPSEEK_API_KEY','').strip()
            if not key:
                raise Interrupted('Missing DEEPSEEK_API_KEY')
            client=OpenAI(api_key=key,base_url=config.base_url,timeout=60.,max_retries=0,
                http_client=DefaultHttpxClient(trust_env=args.environment_proxy,follow_redirects=False))
            actual=OpenAICompatibleProvider(config,key,client=client)
        for case in cases:
            for arm in arm_names:
                path=run/'records'/f"{case['id']}-{arm}.json"
                if path.exists():
                    continue
                scoped=[ids[k] for k in case['scope']]
                retriever=store.load_scoped_retriever(scoped,model,profile)
                provider=(RecordedProvider(actual,run/'journal'/path.stem,counter,args.max_new_calls,args.retry_unknown)
                          if args.execute else ScriptedProvider(config,case,arm,ids,retriever.paper_id))
                row=run_case(case,arm,provider,retriever,ids,live=args.execute)
                write(path,row)
                print(f"{case['id']} {arm}: {row['status']}, evidence={row['retrieved_gold_anchors']}/{row['gold_anchor_count']}",flush=True)
    except Interrupted as exc:
        blocked=str(exc)
        print(f'Paused: {blocked}',flush=True)
    finally:
        if client is not None: client.close()
        if store is not None: store.close()
        for case in cases:
            for arm in arm_names:
                path=run/'records'/f"{case['id']}-{arm}.json"
                if path.exists(): records.append(read(path))
        summary=summarize(records,expected,live=args.execute,arm_names=arm_names)
        summary.update(run=str(run),new_api_requests_this_invocation=counter['new_calls'],blocker=blocked)
        write(run/'summary.json',summary)
        lock.unlink()
        print(f"Summary: {run/'summary.json'}",flush=True)
    return 0 if summary['status']=='complete' else 2


if __name__=='__main__':
    raise SystemExit(main())
