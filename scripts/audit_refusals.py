"""Export/audit existing real answers; never regenerate the historical answers."""

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.evaluation.multi_agent import read, write, usage_metrics
from src.evaluation.quality_upgrade import CachedProvider
from src.evaluation.refusal_audit import INSTRUCTION, make_pack, validate_judgment, summarize
from src.storage.artifacts import fingerprint
from src.llm.provider import ModelConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,default=ROOT/'data/multi_agent_benchmark/20261124T074447Z-c1ae5040')
    p.add_argument('--resume',type=Path)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--retry-unknown',action='store_true')
    p.add_argument('--only-abstained',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--max-new-calls',type=int,default=16)
    p.add_argument('--model',default='deepseek-flash')
    p.add_argument('--human-reviews',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.limit<0 or not 1<=args.max_new_calls<=512:
        p.error('Invalid limits')
    pack=make_pack(args.source_run)
    if args.only_abstained:
        pack=[r for r in pack if r['system_answer_status']=='abstained']
    if args.limit:
        pack=pack[:args.limit]
    if not pack:
        raise ValueError('No matching completed answers')
    config=ModelConfig(model=args.model,temperature=0,max_output_tokens=500,stream=False)
    identity={'pack':fingerprint(pack),'model':config.to_dict(),'instruction':fingerprint(INSTRUCTION)}
    run=args.resume or ROOT/'data/quality_upgrade'/('refusals-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])
    if args.resume:
        if read(run/'manifest.json')['inputs']!=identity or read(run/'pack.json')!=pack:
            raise ValueError('Refusal review inputs changed')
    else:
        run.mkdir(parents=True,exist_ok=False)
        write(run/'manifest.json',{'inputs':identity,'source_run':str(args.source_run)})
        write(run/'pack.json',pack)
    print('Run: '+str(run),flush=True)
    events, errors = [], []
    if args.execute:
        from dotenv import load_dotenv
        from src.llm.factory import create_provider
        from src.llm.provider import check_public_target
        load_dotenv(ROOT/'.env',override=False)
        key=os.getenv('DEEPSEEK_API_KEY','').strip()
        if not key or key=='your_deepseek_api_key_here':
            raise ValueError('Configure DEEPSEEK_API_KEY')
        check_public_target(config.base_url)
        new_calls=0
        def reserve():
            nonlocal new_calls
            if new_calls>=args.max_new_calls:
                raise ValueError('Per-command new-call limit reached')
            new_calls+=1
        for row in pack:
            output=run/'reviews'/(row['id']+'.json')
            if output.exists():
                continue
            provider=CachedProvider(create_provider(config,key),run/'model_io'/row['id'],
                retry_unknown=args.retry_unknown,events=events,reserve=reserve)
            try:
                response=provider.complete([{'role':'system','content':INSTRUCTION},
                    {'role':'user','content':json.dumps({k:row[k] for k in ('question','answer')},ensure_ascii=False)}])
                if response.tool_calls or response.finish_reason=='length':
                    raise ValueError('Incomplete behavior judgment')
                from src.agent.multi_research import _json
                value=validate_judgment(_json(response),row,reviewer_type='ai',reviewer=config.model)
                write(output,value)
                print(row['id']+': '+value['action'],flush=True)
            except Exception as exc:
                errors.append({'id':row['id'],'error_type':type(exc).__name__,'error_code':getattr(exc,'code','review_failed')})
            finally:
                provider.close()
            if new_calls>=args.max_new_calls or errors and errors[-1]['error_code']=='model_connection':
                break
    reviews={r['id']:r for r in [read(path) for path in (run/'reviews').glob('*.json')]}
    if args.human_reviews:
        human=read(args.human_reviews)
        if len({r['id'] for r in human})!=len(human):
            raise ValueError('Duplicate human reviews')
        for row in human:
            if row['reviewer_type']!='human':
                raise ValueError('Human import must explicitly identify a human reviewer')
            reviews[row['id']]=row
    result=summarize(pack,list(reviews.values()))
    if args.execute and errors and not reviews:
        result['status']='blocked'
    ledger=[read(path) for path in (run/'model_io').rglob('*.json')]
    if not reviews and ledger and all(r['status']!='completed' for r in ledger):
        result['status']='blocked'
    if not args.execute and (run/'summary.json').exists():
        errors=read(run/'summary.json').get('errors',[])
    result.update(run=str(run),errors=errors,new_calls_this_command=sum(not e['cached'] for e in events),
        call_ledger={'attempts':len(ledger),**usage_metrics([r.get('response',{}).get('usage',{}) for r in ledger])},
        reviews=list(reviews.values()))
    write(run/'summary.json',result)
    if args.output:
        write(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 2 if result['status']=='blocked' else 0


if __name__=='__main__':
    raise SystemExit(main())
