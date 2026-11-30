"""Prepare/resume/replay frozen-evidence cost and long-dialogue experiments.

No model calls without --execute. New live calls are globally bounded per command.
Frozen historical model results are only read; outputs use a separate directory.
"""

import argparse
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.multi_agent import read, write, usage_metrics
from src.evaluation.quality_upgrade import prepare_dialogues, run_dialogue, summarize_dialogues, source_texts, apply_dialogue_reviews
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import implementation_fingerprint
from src.llm.provider import ModelConfig, ModelError


def main(default_suite='cost'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['cost', 'memory'], default=default_suite)
    parser.add_argument('--spec', type=Path, default=ROOT/'benchmarks/quality_upgrade/dialogues.json')
    parser.add_argument('--source-run', type=Path, default=ROOT/'data/multi_agent_benchmark/20261124T074447Z-c1ae5040')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--retry-unknown', action='store_true')
    parser.add_argument('--limit-dialogues', type=int, default=2)
    parser.add_argument('--limit-turns', type=int, default=16)
    parser.add_argument('--max-new-calls', type=int, default=64)
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reviews', type=Path, help='Source-bound independent reviews; AI and human scores are separate')
    args = parser.parse_args()
    if (args.execute and args.replay or args.replay and not args.resume
            or not 1 <= args.limit_dialogues <= 10 or not 2 <= args.limit_turns <= 40
            or not 1 <= args.max_new_calls <= 2048):
        parser.error('Invalid execution, dialogue, turn or new-call limits')
    config = ModelConfig(model=args.model, temperature=0, max_output_tokens=2500, stream=False)
    run = args.resume or ROOT/'data/quality_upgrade'/(args.suite+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])
    arms = ['full', 'compact'] if args.suite == 'cost' else ['off', 'rules', 'wide']
    inputs = {'version':'quality-upgrade-dialogues-v1', 'code': implementation_fingerprint(),
        'runner': fingerprint(Path(__file__).read_text(encoding='utf-8')), 'spec': fingerprint(read(args.spec)),
        'suite':args.suite, 'arms':arms, 'model':config.to_dict(), 'limit_dialogues':args.limit_dialogues,
        'limit_turns':args.limit_turns, 'source_manifest': fingerprint(read(args.source_run/'manifest.json'))}
    if args.resume:
        manifest, dialogues = read(run/'manifest.json'), read(run/'dialogues.json')
        if fingerprint(dialogues) != manifest['snapshot_sha256']:
            raise ValueError('Frozen dialogue snapshot changed')
        if not args.replay and manifest['inputs'] != inputs:
            raise ValueError('Source/config/code changed; prepare a new run instead of resuming')
        arms = manifest['inputs']['arms']
    else:
        spec = read(args.spec)
        spec['dialogues'] = spec['dialogues'][:args.limit_dialogues]
        for d in spec['dialogues']:
            d['turns'] = d['turns'][:args.limit_turns]
        dialogues = prepare_dialogues(args.source_run, spec)
        run.mkdir(parents=True, exist_ok=False)
        write(run/'dialogues.json', dialogues)
        write(run/'manifest.json', {'inputs':inputs,'snapshot_sha256':fingerprint(dialogues),
            'source_run':str(args.source_run), 'label_policy':'AI-authored dialogue probes; independent review pending'})
        for path in (ROOT/'src').rglob('*.py'):
            target=run/'source_snapshot'/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(path.read_bytes())
        write(run/'source_snapshot'/'runner.json',{'path':str(Path(__file__).relative_to(ROOT)),
            'source':Path(__file__).read_text(encoding='utf-8')})
    print('Run: '+str(run), flush=True)
    expected = sum(len(d['turns']) for d in dialogues)*len(arms)
    print(f'Plan: {len(dialogues)} dialogues, {expected} arm-turns; at most {args.max_new_calls} NEW model calls per execution.', flush=True)
    errors, new_calls = [], 0
    if args.execute:
        from dotenv import load_dotenv
        from src.llm.factory import create_provider
        from src.llm.provider import check_public_target
        load_dotenv(ROOT/'.env', override=False)
        key = os.getenv('DEEPSEEK_API_KEY', '').strip()
        if not key or key == 'your_deepseek_api_key_here':
            raise ValueError('Configure DEEPSEEK_API_KEY before --execute')
        check_public_target(config.base_url)
        lock = Lock()
        def reserve():
            nonlocal new_calls
            with lock:
                if new_calls >= args.max_new_calls:
                    raise ModelError('evaluation_call_budget', 'Per-command new model-call limit reached')
                new_calls += 1
        for dialogue in dialogues:
            for arm in arms:
                try:
                    run_dialogue(dialogue, arm, config, lambda:create_provider(config,key), run/'outcomes'/dialogue['id']/arm,
                                 suite=args.suite, retry_unknown=args.retry_unknown, reserve=reserve)
                    print(dialogue['id']+' / '+arm+': completed', flush=True)
                except Exception as exc:
                    errors.append({'dialogue_id':dialogue['id'],'arm':arm,'error_type':type(exc).__name__,
                                   'error_code':getattr(exc,'code','evaluation_failed')})
                    print(dialogue['id']+' / '+arm+': '+errors[-1]['error_code'], flush=True)
                    if new_calls >= args.max_new_calls or errors[-1]['error_code']=='model_connection':
                        break
            if new_calls >= args.max_new_calls or errors and errors[-1]['error_code']=='model_connection':
                break
    rows, review = [], []
    for dialogue in dialogues:
        for arm in arms:
            for path in sorted((run/'outcomes'/dialogue['id']/arm/'turns').glob('*.json')):
                row = read(path)
                if fingerprint(row['result']) != row['result_sha256']:
                    raise ValueError('Saved result hash mismatch')
                rows.append(row)
                review.append({'id':dialogue['id']+'--'+arm+'--'+str(row['turn']), 'question':row['question'],
                    'answer':row['result']['answer'], 'sources':source_texts(row['result'],dialogue['chunks']),
                    'result_sha256':row['result_sha256'], 'probe':row['probe'], 'reviewer_type':None,
                    'correctness':None,'faithfulness':None,'constraint_preservation':None,'reason':None})
    summary = apply_dialogue_reviews(summarize_dialogues(rows, expected),rows,read(args.reviews) if args.reviews else [])
    if args.execute and errors and not rows:
        summary['status']='blocked'
    ledger = [read(p) for p in (run/'outcomes').rglob('model_io/**/*.json')]
    summary.update(run=str(run),new_calls_this_command=new_calls,errors=errors,
        actual_call_ledger={'attempts':len(ledger),'unknown':sum(r['status']!='completed' for r in ledger),
            **usage_metrics([r.get('response',{}).get('usage',{}) for r in ledger])})
    write(run/'summary.json', summary); write(run/'review_pack.json', review)
    if args.output:
        write(args.output, summary)
    print(__import__('json').dumps(summary,ensure_ascii=False,indent=2))
    return 2 if summary['status']=='blocked' else 0


if __name__ == '__main__':
    raise SystemExit(main())
