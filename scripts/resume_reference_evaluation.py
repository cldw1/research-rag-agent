"""Prepare or sequentially resume the incomplete PaperAgent comparison suites.

Without --execute, only frozen plans and exact confirmed-response caches are
prepared. Network outages stop execution before changing the active reports.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.multi_agent import read, write
from src.llm.provider import ModelConfig, ModelError, check_public_target
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import implementation_fingerprint


SUITES = ('main', 'e2e', 'cost', 'memory', 'reflect')


def invoke(script, arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'scripts' / script), *arguments],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    return result.returncode


def prepare(environment_proxy, workers):
    identity = {'implementation': implementation_fingerprint(),
                'runner': fingerprint((ROOT / 'scripts/run_reference_protocol.py').read_text(encoding='utf-8')),
                'environment_proxy': environment_proxy}
    location = ROOT / 'data/reference_protocol/resume' / (fingerprint(identity)[:16] + '.json')
    if location.exists():
        state = read(location)
        if state['identity'] != identity:
            raise ValueError('Resume plan identity mismatch')
    else:
        state = {'identity': identity, 'suites': {}}
    logs = location.parent / (location.stem + '_logs')
    for suite in SUITES:
        if suite in state['suites']:
            continue
        alias = ROOT / 'results' / ('reference_' + suite + '.json')
        previous = read(alias) if alias.exists() else {}
        if previous.get('status') == 'completed':
            state['suites'][suite] = {'status': 'completed', 'run': previous['run']}
            continue
        arguments = ['--suite', suite, '--phase', 'prepare', '--workers', str(workers)]
        if environment_proxy:
            arguments.append('--environment-proxy')
        if previous.get('run'):
            arguments += ['--reuse-confirmed', previous['run']]
        log = logs / (suite + '_prepare.log')
        if invoke('run_reference_protocol.py', arguments, log):
            raise RuntimeError('Could not prepare ' + suite + '; see ' + str(log))
        run = next((line.removeprefix('Run: ') for line in log.read_text(encoding='utf-8').splitlines()
                    if line.startswith('Run: ')), None)
        if not run:
            raise ValueError('Runner did not report a frozen run directory')
        state['suites'][suite] = {'status': 'prepared', 'run': str(Path(run).resolve()),
                                  'source_run': previous.get('run')}
        # Checkpoint preparation too, so a later interruption does not lose work.
        write(location, state)
    write(location, state)
    return location, state


def print_plan(state):
    for suite, item in state['suites'].items():
        run = Path(item['run'])
        if not run.is_absolute():
            run = ROOT / run
        provenance = read(run / 'reuse_provenance.json') if (run / 'reuse_provenance.json').exists() else {}
        print(f"{suite}: {item['status']}; {provenance.get('completed_responses_copied', 0)} confirmed responses available", flush=True)


def account_preflight(environment_proxy):
    from dotenv import load_dotenv
    from scripts.diagnose_reference_api import diagnose
    load_dotenv(ROOT / '.env', override=False)
    report = diagnose(ModelConfig(), os.getenv('DEEPSEEK_API_KEY', '').strip(),
                      ROOT / 'data/reference_protocol/diagnostics', environment_proxy=environment_proxy)
    write(ROOT / 'results/reference_account_preflight.json', report)
    return report


def incomplete_message(summary):
    if any(error.get('http_status') == 402 for error in summary.get('errors', [])):
        return '测评未完成：DeepSeek API 账户余额不足（HTTP 402）。断点已保存。'
    return '测评未完成：仍有中断或待评项目，已有进度已保存。'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--environment-proxy', action='store_true')
    parser.add_argument('--retry-unknown', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-new-calls', type=int, default=2048, help='Maximum new calls per suite')
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or not 1 <= args.max_new_calls <= 10000:
        parser.error('Invalid workers or per-suite call budget')
    if args.execute:
        try:
            check_public_target('https://api.deepseek.com')
        except ModelError as exc:
            print('Evaluation blocked before model calls: ' + exc.code + '; ' + str(exc), file=sys.stderr)
            return 2
        access = account_preflight(args.environment_proxy)
        if access['status'] != 'ready':
            print('测评未完成：API 预检查未通过；' + access.get('message', '请检查模型服务') + '。已有断点保留。',
                  file=sys.stderr, flush=True)
            return 2
    location, state = prepare(args.environment_proxy, args.workers)
    print('Resume plan: ' + str(location), flush=True)
    print_plan(state)
    if not args.execute:
        print('Prepared only; no remote model calls were made.', flush=True)
        return 0
    logs = location.parent / (location.stem + '_logs')
    execution_options = ['--execute', '--workers', str(args.workers)]
    if args.environment_proxy:
        execution_options.append('--environment-proxy')
    if args.retry_unknown:
        execution_options.append('--retry-unknown')
    status = 0
    try:
        for suite, item in state['suites'].items():
            if item['status'] == 'completed':
                continue
            print('Running ' + suite + ' ...', flush=True)
            log = logs / (suite + '_execute.log')
            code = invoke('run_reference_protocol.py', [
                '--suite', suite, '--run', item['run'], '--phase', 'all',
                '--max-new-calls', str(args.max_new_calls),
                '--output', str(ROOT / 'results' / ('reference_' + suite + '.json')),
                *execution_options], log)
            summary = read(Path(item['run']) / 'summary.json')
            item['status'] = summary['status']
            write(location, state)
            if code or summary['status'] != 'completed':
                print(incomplete_message(summary), flush=True)
                print('中断实验：' + suite + '；详细日志：' + str(log), flush=True)
                status = code or 2
                break
        if not status:
            semantic = ROOT / 'results/reference_rewrite_semantic.json'
            review = read(semantic) if semantic.exists() else {}
            if review.get('status') != 'completed':
                source = read(ROOT / 'results/reference_rewrite.json')['run']
                arguments = ['--source-run', source, *execution_options]
                if review.get('run'):
                    arguments += ['--run', review['run']]
                log = logs / 'rewrite_review.log'
                print('Completing rewrite semantic review ...', flush=True)
                status = invoke('review_reference_rewrites.py', arguments, log)
                if not status and read(semantic).get('status') != 'completed':
                    status = 2
                if status:
                    print('Rewrite review interrupted. Log: ' + str(log), flush=True)
    finally:
        summary_code = invoke('summarize_reference_benchmark.py', [], logs / 'summary.log')
    report = ROOT / 'results/reference_benchmark.json'
    if not status and (summary_code or not report.exists() or read(report)['status'] != 'completed'):
        status = summary_code or 2
    print('本次测评未完成，报告为阶段结果。' if status else '全部实验及 AI 评分已完成，人工复核仍待完成。', flush=True)
    print('Report: ' + str(ROOT / 'reports/reference_benchmark_20261129.md'), flush=True)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
