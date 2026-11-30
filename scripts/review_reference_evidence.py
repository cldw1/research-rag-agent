"""Rejudge frozen answers after recovering the evidence actually sent by tools.

Original generation runs and judgments remain immutable. No answers are
regenerated, and neither gold passages nor assistant text become task evidence.
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event, Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.multi_agent import read, write, usage_metrics
from src.evaluation.reference_protocol import jsonl, judge_record, summarize, SYSTEMIC_ERRORS
from src.llm.provider import ModelConfig, ModelError, check_public_target
from src.storage.artifacts import fingerprint
from scripts.run_reference_protocol import model_factory


def actual_evidence(result, chunks):
    """Read complete original bodies from this turn's trusted evidence channels."""
    canonical = {c['chunk_id']: c for c in chunks}
    registered = {(s['citation'], s['paper_id'], s['chunk_id']) for s in result.get('registered_sources', [])}
    rag = result.get('rag_context')
    if rag and rag.get('sources'):
        payloads = [rag]  # The multi-agent final merge is the strict evidence budget.
    else:
        payloads = []
        for message in result.get('messages', []):
            if message.get('role') != 'tool':
                continue
            try:
                value = json.loads(message.get('content', ''))
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and value.get('evidence') and value.get('sources'):
                payloads.append(value)
    evidence = {}
    for payload in payloads:
        text = payload.get('evidence', '')
        blocks = list(re.finditer(r'(?m)^\[(\d+)\]\r?\nPaper ID:', text))
        sources = payload['sources']
        if len(blocks) != len(sources):
            raise ValueError('Recorded evidence/source counts differ')
        for index, (block, source) in enumerate(zip(blocks, sources)):
            stop = blocks[index + 1].start() if index + 1 < len(blocks) else len(text)
            body = text[block.start():stop].strip()
            paper = re.search(r'(?m)^Paper ID: ([^\r\n]+)$', body)
            chunk = re.search(r'(?m)^Chunk ID: ([^\r\n]+)$', body)
            key = (source['citation'], source['paper_id'], source['chunk_id'])
            if (key not in registered or int(block[1]) != key[0] or not paper or not chunk
                    or paper[1] != key[1] or chunk[1] != key[2]):
                raise ValueError('Evidence identity differs from recorded registered source')
            if '\nContent:\n' not in body:
                if body.endswith('Evidence already provided in this turn.'):
                    continue
                raise ValueError('Recorded evidence has no source body')
            supplied = body.split('\nContent:\n', 1)[1].strip()
            original = canonical.get(key[2])
            if not original or original['paper_id'] != key[1] or supplied != original['text'].strip():
                raise ValueError('Provided source body is not the complete original chunk')
            evidence[key] = {**source, 'text': original['text']}
    return list(evidence.values())


def prepare(suites, environment_proxy):
    chunks = jsonl(ROOT / 'data/reference_protocol/upstream/corpus/chunks.jsonl')
    canonical = {c['chunk_id']: c for c in chunks}
    sources, cases, configs = {}, [], {}
    for suite in suites:
        report = read(ROOT / 'results' / ('reference_' + suite + '.json'))
        if report['status'] != 'completed':
            raise ValueError('Complete the generation suite before evidence review: ' + suite)
        source = Path(report['run'])
        manifest = read(source / 'manifest.json')
        sources[suite] = {'run': str(source), 'manifest_sha256': fingerprint(manifest)}
        configs[suite] = manifest['inputs']['judge_config']
        gold = {t['id']: t for d in read(source / 'dialogues.json') for t in d['turns']}
        for row in gold.values():
            ids = row.get('ground_truth_chunk_ids', [r['chunk_id'] for r in row.get('references', [])])
            row['gold_source_passages'] = [canonical[cid] for cid in ids]
        for path in sorted(source.glob('outcomes/*/*/turns/*.json')):
            original = read(path)
            if fingerprint(original['result']) != original['result_sha256']:
                raise ValueError('Frozen answer changed')
            recovered = actual_evidence(original['result'], chunks)
            corrected = {**original, 'provided_evidence': recovered}
            cases.append({'suite': suite, 'record': corrected, 'gold': gold[original['id']],
                          'changed': recovered != original['provided_evidence'],
                          'source_record_sha256': fingerprint(original),
                          'relative': str(path.relative_to(source)),
                          'source_judgment': str(source / 'judgments' / original['arm'] / original['id'] / 'judgment.json')})
    identity = {'version': 'actual-tool-evidence-v1', 'sources': sources, 'configs': configs,
                'cases_sha256': fingerprint(cases), 'environment_proxy': environment_proxy,
                'reviewer_code_sha256': fingerprint(Path(__file__).read_text(encoding='utf-8'))}
    run = ROOT / 'data/reference_protocol/evidence_reviews' / fingerprint(identity)[:16]
    manifest_path = run / 'manifest.json'
    if manifest_path.exists() and read(manifest_path) != identity:
        raise ValueError('Evidence review identity mismatch')
    write(manifest_path, identity)
    for case in cases:
        row, suite = case['record'], case['suite']
        write(run / suite / case['relative'], row)
        if not case['changed']:
            prior = read(case['source_judgment'])
            if (prior['result_sha256'] != row['result_sha256']
                    or fingerprint(prior['judgment']) != prior['judgment_sha256']):
                raise ValueError('Original judgment changed')
            write(run / suite / 'judgments' / row['arm'] / row['id'] / 'judgment.json', prior)
    return run, identity, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suites', nargs='+', default=['main', 'e2e', 'boundary'])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--environment-proxy', action='store_true')
    parser.add_argument('--retry-unknown', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-new-calls', type=int, default=512)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or not 1 <= args.max_new_calls <= 10000:
        parser.error('Invalid workers or call budget')
    if args.execute:
        check_public_target('https://api.deepseek.com')
    run, identity, cases = prepare(args.suites, args.environment_proxy)
    print('Evidence review: ' + str(run), flush=True)
    print(f'{len(cases)} frozen answers; {sum(c["changed"] for c in cases)} evidence corrections.', flush=True)
    calls = 0
    errors, lock, stopped = [], Lock(), Event()
    def reserve():
        nonlocal calls
        with lock:
            if stopped.is_set() or calls >= args.max_new_calls:
                raise ModelError('evaluation_call_budget', 'Evidence-review call limit reached')
            calls += 1
    if args.execute:
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env', override=False)
        key = os.getenv('DEEPSEEK_API_KEY', '').strip()
        if not key:
            raise ValueError('Configure DEEPSEEK_API_KEY')
        def review(case):
            if stopped.is_set():
                return
            suite, row = case['suite'], case['record']
            config = ModelConfig(**identity['configs'][suite])
            try:
                judge_record(row, case['gold'], config, model_factory(config, key, args.environment_proxy),
                             run / suite / 'judgments' / row['arm'] / row['id'],
                             reserve=reserve, retry_unknown=args.retry_unknown)
            except Exception as exc:
                code = getattr(exc, 'code', type(exc).__name__)
                with lock:
                    errors.append({'suite': suite, 'id': row['id'], 'arm': row['arm'],
                                   'error_code': code, 'http_status': getattr(exc, 'http_status', None)})
                if code in SYSTEMIC_ERRORS:
                    stopped.set()
                print(f'{suite}/{row["arm"]}/{row["id"]}: {code}', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(review, case) for case in cases]):
                future.result()
    e_ids = {r['source_turn_id'] for r in jsonl(ROOT / 'data/reference_protocol/upstream/eval/data/E.jsonl')}
    summaries = {}
    for suite in args.suites:
        active = [c for c in cases if c['suite'] == suite]
        records = [c['record'] for c in active]
        judges = {(p.parent.parent.name, p.parent.name): read(p)
                  for p in (run / suite / 'judgments').glob('*/*/judgment.json')}
        summary = summarize(records, judges, {c['record']['id']: c['gold'] for c in active}, e_ids, len(active))
        write(run / suite / 'summary.json', summary)
        summaries[suite] = {**identity['sources'][suite], 'review_run': str(run / suite),
                            'corrected_records': sum(c['changed'] for c in active), 'summary': summary,
                            'status': summary['status']}
    ledger = [read(p) for p in run.rglob('model_io/**/*.json')]
    report = {'status': 'completed' if all(s['status'] == 'completed' for s in summaries.values()) else 'partial',
              'run': str(run), 'suites': summaries, 'new_calls_this_command': calls, 'errors': errors,
              'answers_regenerated': 0, 'human_review_pending': True,
              'judge_usage': usage_metrics([r.get('response', {}).get('usage', {}) for r in ledger]),
              'unknown_attempts': sum(r['status'] not in ('completed', 'rejected') for r in ledger)}
    write(run / 'summary.json', report)
    write(ROOT / 'results/reference_evidence_review.json', report)
    print(json.dumps({'status': report['status'], 'new_calls': calls,
                      'suites': {s: {'status': v['status'], 'corrected_records': v['corrected_records']} for s, v in summaries.items()}},
                     ensure_ascii=False, indent=2), flush=True)
    return 2 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
