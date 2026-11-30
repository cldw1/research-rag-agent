"""Paired single/multi-agent live smoke evaluation; never a fabricated benchmark.

Default --demo uses two synthetic documents with known statements. For real
papers pass --data-root and at least two --document IDs from the existing store.
Raw answers remain in the private data directory; the public summary contains
structural metrics and actual reported usage, not a claim of semantic accuracy.
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(args, report):
    from dotenv import load_dotenv
    from src.agent.multi_runtime import MultiAgentPolicy
    from src.chat_service import ResearchChatService
    from src.embedding import load_embedding_resources
    from src.llm.factory import create_provider
    from src.llm.provider import ModelConfig, check_public_target, ModelError
    from src.storage.conversations import ConversationStore
    from src.storage.document_store import LocalDocumentStore

    load_dotenv(ROOT / '.env', override=False)
    config = ModelConfig(model=args.model, stream=False, max_output_tokens=1000)
    key = os.getenv('DEEPSEEK_API_KEY', '')
    if not key or key == 'your_deepseek_api_key_here':
        raise ModelError('missing_key', 'DEEPSEEK_API_KEY is required')
    # Check connectivity before loading cached embedding resources or creating turns.
    check_public_target(config.base_url)
    model, counter, profile = load_embedding_resources(local_files_only=True)
    folder = ROOT / 'data' / 'multi_agent_evaluation' / report['run_id']
    folder.mkdir(parents=True, exist_ok=False)
    store = LocalDocumentStore(args.data_root if not args.demo else folder / 'catalog')
    try:
        ids = args.document or []
        if args.demo:
            for filename, text in [('momentum.md', b'# Methods\n\nThe method updates position using momentum.\n\n# Results\n\nThe paper reports no accuracy metric.'),
                                   ('control.md', b'# Methods\n\nThe method uses a control group and a fixed validation dataset.\n\n# Results\n\nThe paper reports no accuracy metric.')]:
                doc = store.ingest(text, filename).document
                store.build_index(doc.document_id, model, profile, counter)
                ids.append(doc.document_id)
        retriever = store.load_scoped_retriever(ids, model, profile)
        conversations = ConversationStore(store)
        report.update(corpus='synthetic_smoke' if args.demo else 'selected_papers', document_count=len(ids),
                      model=config.to_dict(), question=args.question)
        for mode in ('single', 'multi'):
            provider = create_provider(config, key)
            started = time.monotonic()
            try:
                cid = conversations.create(ids, config, 'Multi-agent live smoke: ' + mode)
                result = ResearchChatService(conversations).ask(cid, args.question, provider, retriever,
                    uuid.uuid4().hex, agent_mode=mode, provider_factory=lambda: create_provider(config, key),
                    multi_agent_policy=MultiAgentPolicy(timeout_seconds=args.timeout))
                (folder / (mode + '.json')).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                usages = result['request_usage']
                incoming = [u.get('prompt_tokens', u.get('input_tokens')) for u in usages]
                outgoing = [u.get('completion_tokens', u.get('output_tokens')) for u in usages]
                report['modes'][mode] = {'status':'completed', 'seconds':round(time.monotonic()-started,3),
                    'model_calls':result['model_calls'],
                    'input_tokens':sum(v for v in incoming if v is not None) if any(v is not None for v in incoming) else None,
                    'output_tokens':sum(v for v in outgoing if v is not None) if any(v is not None for v in outgoing) else None,
                    'usage_unreported_calls':sum(a is None or b is None for a,b in zip(incoming,outgoing)),
                    'evidence_documents':len(result['evidence_document_ids']), 'missing_documents':len(result['missing_document_ids']),
                    'invalid_citations':len(result['invalid_citations']), 'missing_citations':result['missing_citations'],
                    'verification':result.get('multi_agent',{}).get('answer_status','not_run')}
            finally:
                provider.close()
        report['status'] = 'completed'
        report['raw_results'] = str(folder.relative_to(ROOT)).replace('\\','/')
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Authorize real, billable model requests')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true')
    source.add_argument('--data-root', type=Path)
    parser.add_argument('--document', action='append')
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--question', default='Compare the methods used in the two papers. What accuracy metrics are reported?')
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'multi_agent_live.json')
    args = parser.parse_args()
    if not args.live:
        parser.error('--live is required: this evaluation makes paid API calls')
    if args.demo and args.document or args.data_root and not 2 <= len(args.document or []) <= 5:
        parser.error('Use --demo alone, or --data-root with 2–5 --document IDs')
    if not 1 <= args.timeout <= 300:
        parser.error('--timeout must be between 1 and 300 seconds')
    report = {'version':'multi-agent-live-smoke-v1', 'run_id':datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8],
              'status':'failed', 'modes':{}, 'semantic_accuracy':'not_measured'}
    try:
        run(args, report)
    except Exception as exc:
        from src.agent.multi_runtime import safe_code
        report['error_code'] = safe_code(exc)
        # Do not print transport errors which may include credentials or URLs.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status']=='completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
