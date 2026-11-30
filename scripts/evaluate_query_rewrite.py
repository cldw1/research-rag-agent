"""Paired real-PDF rewrite diagnostic; reference queries are not LLM results.

Use --live for bounded real model calls when the configured service is reachable.
The default is fully local and never charges a model API.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_for_paper(retriever, hits, document_id, alignment):
    from src.evaluation.pdf_benchmark import retrieval_metrics
    # Parsed block IDs repeat across papers. Foreign hits must remain in their
    # rank slots as misses; never match them to the target's same-numbered block.
    sanitized = {c['chunk_id']: c if c['paper_id'] == document_id else
                 {**c, 'source_metadata': {'spans': []}} for c in retriever.chunks}
    return retrieval_metrics(list(sanitized.values()), [sanitized[c['chunk_id']] for c in hits], alignment, 5)


def live_summary(results, case_count, *, requested):
    received = sum(r.get('received_response', False) for r in results)
    completed = sum(r['status'] == 'completed' for r in results)
    attempts = sum(r.get('metadata', {}).get('model_attempts', 0) for r in results)
    all_completed = len(results) == case_count and completed == case_count
    usages = [u for r in results for u in r.get('usage', [])]
    totals = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        values = [u[key] for u in usages if type(u.get(key)) is int]
        totals[key] = sum(values) if values else None
    return {'status': 'not_requested' if not requested else 'completed' if all_completed else
            'partial' if received else 'blocked', 'requested': requested,
            'attempted_model_requests': attempts, 'received_model_responses': received,
            'request_failures': sum(r['status'] == 'request_failed' for r in results),
            'completed_cases': completed, 'all_cases_completed': all_completed,
            'effectiveness_measured': any(r.get('received_response') and
                r.get('metadata', {}).get('status') == 'rewritten' for r in results),
            'error_codes': sorted({r['metadata']['error_code'] for r in results
                                   if r.get('metadata', {}).get('error_code')}),
            'reported_usage_calls': sum(bool(u) for u in usages), 'known_token_totals': totals}


def live_rewrite(case, retriever, config, folder, *, proxy=False):
    from dotenv import load_dotenv
    from openai import OpenAI, DefaultHttpxClient
    from src.agent.research_agent import ResearchAgent
    from src.llm.provider import OpenAICompatibleProvider
    load_dotenv(ROOT / '.env', override=False)
    key = os.getenv('DEEPSEEK_API_KEY', '').strip()
    if not key:
        return {'status': 'unavailable', 'error_code': 'missing_key'}
    client = OpenAI(api_key=key, base_url=config.base_url, timeout=20., max_retries=0,
                    http_client=DefaultHttpxClient(trust_env=proxy, follow_redirects=False))
    provider = OpenAICompatibleProvider(config, key, client=client)
    original = provider.complete
    def complete(messages, **kwargs):
        write(folder / (case['case_id'] + '-request.json'), {'messages': messages, **kwargs})
        response = original(messages, **kwargs)
        write(folder / (case['case_id'] + '-response.json'), asdict(response))
        return response
    provider.complete = complete
    started = time.perf_counter()
    try:
        agent = ResearchAgent(provider, retriever)
        agent.cancellation, agent.on_event = None, None
        usage = []
        agent._rewrite(case['question'], case['history'], usage)
        failed = agent.query_rewrite['reason'] == 'rewrite_request_failed'
        return {'status': 'request_failed' if failed else 'completed', 'metadata': agent.query_rewrite,
                'usage': usage, 'seconds': time.perf_counter() - started,
                'received_response': (folder / (case['case_id'] + '-response.json')).is_file()}
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='At most one paid rewrite attempt per case; stop on first request failure')
    parser.add_argument('--proxy', action='store_true', help='Use existing HTTP(S) proxy variables; public DNS validation remains required')
    parser.add_argument('--probe-result', type=Path)
    parser.add_argument('--public-output', type=Path)
    args = parser.parse_args()
    if args.public_output and args.public_output.exists():
        raise FileExistsError('Choose a new report filename')
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from src.evaluation.query_rewrite import aggregate, constraint_diagnostics, development_cases
    from src.evaluation.pdf_benchmark import verify_sources
    from src.llm.provider import ModelConfig
    from src.retrieval.query_rewrite import QueryRewritePolicy, parse_rewrite, prepare_rewrite, query_fits

    dataset_path = ROOT / 'benchmarks/pdf_qa/development.json'
    dataset = read(dataset_path)
    baseline_path = ROOT / 'results/pdf_qa_development_summary.json'
    baseline = read(baseline_path)
    original = ROOT / 'data/pdf_benchmark/runs' / baseline['run_id']
    if digest(dataset_path) != baseline['dataset_sha256'] or read(original / 'dataset.json') != dataset:
        raise ValueError('Development data no longer match the frozen baseline')
    for name in ('alignments.json', 'chunks.json'):
        expected = baseline['artifacts_sha256'].get(name)
        if expected and digest(original / name) != expected:
            raise ValueError('Baseline artifact changed: ' + name)
    _, source_check = verify_sources(dataset, ROOT / 'data/pdf_benchmark/sources')
    cases = development_cases(dataset)
    run = ROOT / 'data/query_rewrite_evaluation/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    write(run / 'cases.json', cases)
    config = ModelConfig(temperature=0., max_output_tokens=600)
    protocol = {'version': 'query-rewrite-dev-v2', 'cases': len(cases), 'papers': 3,
                'top_k': 5, 'candidate_k': 50, 'method': 'hybrid',
                'scopes': ['single_paper', 'three_selected_papers'],
                'variants': ['raw', 'reference_context_only', 'reference_bilingual', 'reference_english_dense'],
                'reference_policy': 'AI-authored questions from topic-only histories; counterfactual retrieval diagnostic, not model outputs',
                'live_model_config': config.to_dict(), 'max_live_attempts': len(cases),
                'use_environment_proxy': args.proxy,
                'answer_generation': False, 'independent_human_label_review': 'pending',
                'statistics': 'Paired descriptive means only; 36 cases reuse 12 gold questions in three development papers',
                'gold_isolation': 'Gold evidence and reference queries never enter a live rewrite prompt'}
    write(run / 'protocol.json', protocol)
    inputs = {'dataset': digest(dataset_path), 'baseline_summary': digest(baseline_path),
              'alignments': digest(original / 'alignments.json'), 'cases': digest(run / 'cases.json')}
    source_hashes = {}
    for name in ['scripts/evaluate_query_rewrite.py', 'src/evaluation/query_rewrite.py',
                 'src/retrieval/query_rewrite.py', 'src/retrieval/lexical_query.py',
                 'src/retrieval/query_constraints.py',
                 'src/retrieval/structured_retriever.py', 'src/retrieval/multi_document_retriever.py',
                 'src/retrieval/session.py', 'src/agent/research_agent.py', 'src/embedding.py']:
        source_hashes[name] = digest(ROOT / name)
        target = run / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write(run / 'manifest.json', {'inputs_sha256': inputs, 'sources_sha256': source_hashes,
                                 'baseline_run': baseline['run_id'], 'protocol_sha256': digest(run / 'protocol.json')})
    print('Frozen 36 development cases; loading local BGE and saved indexes.', flush=True)
    import torch
    from src.embedding import load_embedding_resources
    from src.storage.document_store import LocalDocumentStore
    from src.retrieval.multi_document_retriever import MultiDocumentRetriever
    torch.set_num_threads(8)
    model, _, profile = load_embedding_resources(local_files_only=True)
    if profile.to_dict() != baseline['embedding_profile']:
        raise ValueError('Embedding profile differs from baseline')
    shutil.copytree(original / 'catalog', run / 'catalog')
    store = LocalDocumentStore(run / 'catalog')
    started = time.perf_counter()
    records, routing, reference_validation, live_records = [], [], [], []
    probe = read(args.probe_result) if args.probe_result else None
    live_available = args.live
    try:
        members = {b['paper_id']: store.load_retriever(b['document_id'], model, profile) for b in baseline['builds']}
        combined = MultiDocumentRetriever(list(members.values()))
        alignments = {}
        for item in read(original / 'alignments.json'):
            alignments.setdefault(item['question_id'], []).append(item)
        diagnostics = constraint_diagnostics(combined, config)
        # Warm up the encoder; model import/load is excluded from search timings.
        combined.search('research methods', combined.paper_id, top_k=5)
        for index, case in enumerate(cases):
            messages, meta = prepare_rewrite(case['question'], case['history'], combined, config, QueryRewritePolicy())
            history_sent = meta['history_turns'] > 0
            routing.append({'case_id': case['case_id'], 'group': case['group'],
                            'requires_history': case['requires_history'], 'history_sent': history_sent,
                            'model_request_planned': messages is not None, 'reason': meta['reason'],
                            'input_estimate': meta.get('input_estimate')})
            if messages is not None:
                # Prepared requests are reusable when service connectivity returns.
                write(run / 'prepared_requests' / (case['case_id'] + '.json'), {'messages': messages})
                try:
                    parse_rewrite(json.dumps({'standalone_query': case['reference_query'],
                                              'sparse_query_en': case['reference_sparse_en']}, ensure_ascii=False),
                                  case['question'], messages, QueryRewritePolicy(),
                                  english_required=meta['english_lexical_required'])
                    valid, reason = True, None
                except ValueError as exc:
                    valid, reason = False, str(exc)
                reference_validation.append({'case_id': case['case_id'], 'accepted': valid, 'reason': reason})
            live = None
            if live_available:
                live = live_rewrite(case, combined, config, run / 'live', proxy=args.proxy)
                live_records.append({'case_id': case['case_id'], **live})
                write(run / 'live_results' / (case['case_id'] + '.json'), live)
                if live['status'] != 'completed':
                    live_available = False  # No repeated paid attempts after transport/auth failure.
            for scope, retriever in [('single_paper', members[case['paper_id']]), ('three_selected_papers', combined)]:
                variants = {'raw': (case['question'], None),
                            'reference_context_only': (case['reference_query'], None),
                            'reference_bilingual': (case['reference_query'], case['reference_sparse_en']),
                            'reference_english_dense': (case['reference_sparse_en'] or case['reference_query'], None)}
                if live and live['status'] == 'completed':
                    variants['live'] = (live['metadata']['retrieval_query'], live['metadata']['sparse_query_en'])
                result = {}
                for name, (query, sparse) in variants.items():
                    if not query_fits(retriever, query):
                        raise ValueError('Evaluation query exceeds embedding budget')
                    before = time.perf_counter()
                    hits = retriever.search(query, retriever.paper_id, top_k=5, candidate_k=50,
                                            **({'lexical_query': sparse} if sparse else {}))
                    seconds = time.perf_counter() - before
                    result[name] = {'query': query, 'lexical_query': sparse, 'seconds': seconds,
                                    'metrics': score_for_paper(retriever, hits, members[case['paper_id']].paper_id,
                                                               alignments[case['gold_question_id']]),
                                    'hits': [{'chunk_id': c['chunk_id'], 'paper_id': c['paper_id']} for c in hits]}
                record = {'case_id': case['case_id'], 'group': case['group'], 'scope': scope,
                          'gold_question_id': case['gold_question_id'], 'variants': result}
                records.append(record)
                write(run / 'records' / (case['case_id'] + '-' + scope + '.json'), record)
            if (index + 1) % 6 == 0:
                print(f'Completed {index + 1}/{len(cases)} cases.', flush=True)
        required = [r for r in routing if r['requires_history']]
        report = {'scope': 'Real-PDF development diagnostic; authored reference rewrites, not LLM effectiveness results',
                  'run_id': run.name, 'protocol': protocol, 'source_check': source_check,
                  'embedding_profile': profile.to_dict(), 'cases': len(cases), 'paired_retrieval_records': len(records),
                  'routing': {'required_history_cases': len(required),
                              'history_sent': sum(r['history_sent'] for r in required),
                              'history_trigger_recall': sum(r['history_sent'] for r in required) / len(required),
                              'missed_cases': [r['case_id'] for r in required if not r['history_sent']], 'records': routing},
                  'constraints': diagnostics, 'reference_validation': reference_validation,
                  'aggregate': aggregate([{**r, 'variants': {k: v for k, v in r['variants'].items() if k != 'live'}}
                                          for r in records]), 'records': records,
                  'live': {**live_summary(live_records, len(cases), requested=args.live), 'connectivity_probe': probe,
                           'planned_model_requests': sum(r['model_request_planned'] for r in routing),
                           'results': live_records,
                           'paired_aggregate': aggregate([{**r, 'variants': {k: r['variants'][k] for k in ('raw', 'live')}}
                                                          for r in records if 'live' in r['variants']])},
                  'answer_metrics': None, 'human_review': 'pending', 'seconds_excluding_model_load': time.perf_counter() - started,
                  'inputs_sha256': inputs, 'sources_sha256': source_hashes}
        write(run / 'report.json', report)
        if args.public_output:
            write(args.public_output, report)
        print(json.dumps({'run': str(run), 'cases': len(cases),
                          'history_trigger_recall': report['routing']['history_trigger_recall'],
                          'constraint_passed': diagnostics['passed'], 'constraint_count': diagnostics['case_count'],
                          'unsafe_accepts': diagnostics['unsafe_accepts'], 'live_effectiveness': report['live']['effectiveness_measured']}), flush=True)
        if args.live and not report['live']['all_cases_completed']:
            print('Live evaluation incomplete: ' + json.dumps({key: report['live'][key] for key in
                  ('status', 'received_model_responses', 'completed_cases', 'error_codes')}) +
                  '. Saved the failure; no further model requests were sent.', file=sys.stderr, flush=True)
            return 2
        return 0
    finally:
        store.close()


if __name__ == '__main__':
    raise SystemExit(main())
