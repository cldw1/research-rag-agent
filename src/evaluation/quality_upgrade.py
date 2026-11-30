"""Frozen-evidence dialogue/cost experiments and auditable per-call reuse.

Adapts PaperAgent's token-efficiency and long-memory experiment patterns.
This is an evaluation runner, not a replacement for production persistence.
"""

import json
import statistics
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from threading import RLock

from src.evaluation.multi_agent import read, write, portable_messages, usage_metrics, percentile
from src.storage.artifacts import fingerprint
from src.llm.provider import Completion, ToolCall, ModelError


_IO_LOCK = RLock()


class CachedProvider:
    """Reuse exact confirmed responses; unconfirmed intents need explicit retry."""
    def __init__(self, inner, directory, *, retry_unknown=False, events=None, reserve=None):
        self.inner, self.config, self.directory = inner, inner.config, Path(directory)
        self.retry_unknown = retry_unknown
        self.events = events if events is not None else []
        self.reserve = reserve

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def close(self):
        self.inner.close()

    def complete(self, messages, **kwargs):
        request = {'config': self.config.to_dict(), 'messages': portable_messages(messages), 'options': kwargs}
        key = fingerprint(request)
        path = self.directory / (key + '.json')
        with _IO_LOCK:
            old = read(path) if path.exists() else None
            if old and (old['request'] != request or old['request_sha256'] != key):
                raise ValueError('Cached model request changed')
            if old and old['status'] == 'completed':
                response = old['response']
                if fingerprint(response) != old['response_sha256']:
                    raise ValueError('Cached response changed')
                self.events.append({'cached': True, 'usage': response['usage'], 'request_sha256': key})
                return Completion(content=response['content'], finish_reason=response['finish_reason'],
                                  usage=response['usage'], tool_calls=tuple(ToolCall(**t) for t in response['tool_calls']))
            if old and old['status'] != 'rejected' and not self.retry_unknown:
                raise ModelError('evaluation_unknown_call', 'Unconfirmed cached call requires --retry-unknown')
            if old:
                # Leave room for write()'s atomic temporary suffix on Windows.
                archive = path.with_name('attempt-' + str(time.time_ns()) + '-' + key[:12] + '.json')
                write(archive, old)
            if self.reserve:
                self.reserve()  # Local limits reject before recording a remote intent.
            record = {'request': request, 'request_sha256': key, 'status': 'intent'}
            write(path, record)
        try:
            result = self.inner.complete(messages, **kwargs)
            response = {'content': result.content, 'finish_reason': result.finish_reason,
                        'tool_calls': [asdict(c) for c in result.tool_calls], 'usage': dict(result.usage)}
            write(path, {**record, 'status': 'completed', 'response': response, 'response_sha256': fingerprint(response)})
            with _IO_LOCK:
                self.events.append({'cached': False, 'usage': response['usage'], 'request_sha256': key})
            return result
        except Exception as exc:
            code = getattr(exc, 'code', None)
            http_status = getattr(exc, 'http_status', None)
            rejected = code in {'target_unavailable','private_target','invalid_base_url','missing_key'}
            write(path, {**record, 'status': 'rejected' if rejected else 'unknown',
                         'error_code': code, 'http_status': http_status})
            with _IO_LOCK:
                self.events.append({'cached': False, 'usage': {}, 'request_sha256': key,
                                    'unknown': not rejected, 'remote_attempted': not rejected,
                                    'error_code': code, 'http_status': http_status})
            raise


class FrozenRetriever:
    """Same supplied source pool in every arm; no query-dependent retrieval."""
    frozen_evidence = True
    supports_lexical_query = True
    has_verified_sections = False

    def __init__(self, chunks, selected, bindings, *, members=True):
        self.chunks, self.selected = chunks, selected
        self.document_bindings, self.document_ids = dict(bindings), tuple(bindings)
        self.paper_id = self.document_ids[0] if len(bindings) == 1 else 'scope_' + fingerprint(bindings)[:24]
        self.allowed_paper_ids = frozenset([self.paper_id, *bindings])
        self.title, self.index_id, self.evidence_order = 'Frozen evaluation papers', next(iter(bindings.values())), 'rrf'
        if len(bindings) > 1 and members:
            self.document_retrievers = {did: FrozenRetriever([c for c in chunks if c['paper_id'] == did],
                [c for c in selected if c['paper_id'] == did], {did: index}, members=False) for did, index in bindings.items()}

    def get_paper_data(self, paper_id):
        if paper_id not in self.allowed_paper_ids:
            raise ValueError('Frozen retriever scope violation')
        ids = list(self.document_ids) if paper_id == self.paper_id else [paper_id]
        return {'chunks': [c for c in self.chunks if c['paper_id'] in ids], 'document_ids': ids,
                'documents': [{'paper_id': did, 'title': next(c.get('title', did) for c in self.chunks if c['paper_id'] == did)} for did in ids]}

    def search(self, query, paper_id, top_k=5, candidate_k=50, method='hybrid', **kwargs):
        ids = self.get_paper_data(paper_id)['document_ids']
        return [{**c, 'rank': i, 'selection': 'frozen_evidence'} for i, c in enumerate(
            [c for c in self.selected if c['paper_id'] in ids][:top_k], 1)]


def prepare_dialogues(source_run, spec):
    """Freeze actual source chunks; no generated answers are used as evidence."""
    run = Path(source_run)
    manifest = read(run / 'manifest.json')
    baseline = Path(manifest['retrieval_run'])
    from src.evaluation.pdf_benchmark import sha256
    for name, digest in manifest['inputs']['baseline'].items():
        if sha256((baseline / name).read_bytes()) != digest:
            raise ValueError('Original retrieval data changed')
    canonical = {c['chunk_id']: c for rows in read(baseline / 'chunks.json').values() for c in rows}
    cases = {c['question_id']: c for c in read(run / 'cases.json')}
    builds = {b['paper_id']: b for b in read(baseline / 'summary.json')['builds']}
    snapshot = []
    seen = set()
    for dialogue in spec['dialogues']:
        if (not isinstance(dialogue['id'], str) or not __import__('re').fullmatch(r'[a-zA-Z0-9_-]{1,80}', dialogue['id'])
                or dialogue['id'] in seen or not 2 <= len(dialogue['turns']) <= 40):
            raise ValueError('Invalid dialogue definition')
        seen.add(dialogue['id']); turns, bindings, corpus = [], {}, {}
        for turn in dialogue['turns']:
            case_id, arm = turn['source_case'], turn.get('source_variant', 'D')
            case = cases[case_id]
            record = read(run / 'records' / (case_id + '-' + arm + '.json'))
            result = read(run / record['result_file'])
            if record['status'] != 'completed' or fingerprint(result) != record['result_sha256']:
                raise ValueError('Original answer/result changed')
            # Validate the complete original source list against canonical chunks.
            for source in record['source_texts']:
                chunk = canonical[source['chunk_id']]
                if source['text'] != chunk['text'] or source['paper_id'] != chunk['paper_id']:
                    raise ValueError('Source text or attribution changed')
            selected = [dict(canonical[s['chunk_id']]) for s in record['source_texts']]
            if not selected or len(selected) > 5:
                raise ValueError('Expected frozen evidence budget of at most five chunks')
            question = turn.get('question') or case['question']
            if not isinstance(question, str) or not question.strip() or len(question) > 8000:
                raise ValueError('Invalid dialogue question')
            for target in case['targets']:
                build = builds[target['paper_id']]
                did = build['document_id']
                member = next((s for s in record['source_texts'] if s['paper_id'] == did), None)
                if member is None:
                    raise ValueError('Dialogue source must provide every selected paper')
                bindings[did] = member['persistent_index_id']
                for chunk in canonical.values():
                    if chunk['paper_id'] == did:
                        corpus[chunk['chunk_id']] = {**chunk, 'persistent_index_id': bindings[did]}
            selected = [{**c, 'persistent_index_id': bindings[c['paper_id']]} for c in selected]
            turns.append({'question': question, 'evidence': selected, 'source_case': case_id,
                          'reference_targets': case['targets'], 'probe': turn.get('probe', False),
                          'source_result_sha256': record['result_sha256']})
        snapshot.append({'id': dialogue['id'], 'bindings': bindings, 'chunks': list(corpus.values()), 'turns': turns})
    return snapshot


def run_dialogue(dialogue, arm, config, factory, directory, *, suite, retry_unknown=False, reserve=None):
    from src.agent.multi_research import MultiResearchAgent
    from src.agent.multi_runtime import MultiAgentPolicy
    from src.agent.research_memory import ResearchMemory, MemoryPolicy
    from src.retrieval.query_rewrite import QueryRewritePolicy
    from src.retrieval.session import RetrievalSession
    history, sources, rows = [], [], []
    memory_policy = MemoryPolicy(enabled=arm != 'off', projection_bytes=12000 if arm == 'wide' else 5000,
                                 max_questions=32 if arm == 'wide' else 12, max_facts=128 if arm == 'wide' else 64)
    memory = ResearchMemory(dialogue['bindings'], dialogue['chunks'], policy=memory_policy)
    policy = MultiAgentPolicy(verification_mode='claims-v1', context_view='full' if arm == 'full' else 'compact')
    for index, turn in enumerate(dialogue['turns']):
        path = Path(directory) / 'turns' / f'{index+1:02}.json'
        input_hash = fingerprint({'arm':arm,'suite':suite,'config':config.to_dict(),'policy':asdict(policy),
            'memory_policy':asdict(memory_policy),'bindings':dialogue['bindings'],'question':turn['question'],
            'evidence':turn['evidence'],'history':history,'memory':memory.to_dict()})
        if path.exists():
            row = read(path)
            if fingerprint(row['result']) != row['result_sha256'] or row.get('input_sha256') != input_hash:
                raise ValueError('Saved dialogue answer or input identity changed')
            result = row['result']
        else:
            io_directory = Path(directory) / 'model_io' / f'{index+1:02}'
            if not retry_unknown and any(len(p.stem)==64 and read(p)['status']!='completed' for p in io_directory.glob('*.json')):
                raise ModelError('evaluation_unknown_call', 'Unconfirmed turn requests require --retry-unknown')
            events = []
            retriever = RetrievalSession(FrozenRetriever(dialogue['chunks'], turn['evidence'], dialogue['bindings']))
            def provider():
                return CachedProvider(factory(), io_directory,
                                      retry_unknown=retry_unknown, events=events, reserve=reserve)
            raw = provider()
            started = time.monotonic()
            try:
                agent = MultiResearchAgent(raw, retriever, provider_factory=provider, policy=policy, sources=sources,
                    research_memory=memory, answer_policy='grounded', query_rewrite_policy=QueryRewritePolicy())
                result = agent.run(turn['question'], history)
            finally:
                raw.close()
            memory_before = memory.stats()
            row = {'dialogue_id': dialogue['id'], 'arm': arm, 'suite': suite, 'turn': index + 1,
                'input_sha256':input_hash,
                'question': turn['question'], 'probe': turn['probe'], 'seconds': time.monotonic() - started,
                'result': result, 'result_sha256': fingerprint(result), 'logical_usage': usage_metrics(result['request_usage']),
                'new_calls': sum(not e['cached'] for e in events), 'reused_calls': sum(e['cached'] for e in events),
                'new_call_usage': usage_metrics([e['usage'] for e in events if not e['cached']]),
                'memory_before': memory_before,
                'provided_evidence_sha256': fingerprint(sorted((s['paper_id'], s['chunk_id'], s['text'])
                        for s in source_texts(result, dialogue['chunks'])))}
            write(path, row)
        history.append(result['messages'])
        memory.update(turn['question'], result)
        sources = result['registered_sources']
        rows.append(row)
    return rows


def source_texts(result, chunks):
    canonical = {c['chunk_id']:c for c in chunks}
    sources = []
    for source in (result.get('rag_context') or {}).get('sources', []):
        chunk = canonical[source['chunk_id']]
        if source['paper_id'] != chunk['paper_id']:
            raise ValueError('Provided evidence attribution changed')
        sources.append({**source, 'text':chunk['text']})
    return sources


def apply_dialogue_reviews(summary, rows, reviews):
    """Imported source-bound reviews remain separate from self verification."""
    by_id = {r['dialogue_id']+'--'+r['arm']+'--'+str(r['turn']):r for r in rows}
    seen, groups = set(), defaultdict(list)
    fields = ('correctness','faithfulness','constraint_preservation')
    for review in reviews:
        key = review.get('id')
        row = by_id.get(key)
        if (not row or key in seen or review.get('result_sha256') != row['result_sha256']
                or review.get('reviewer_type') not in ('ai','human')
                or not isinstance(review.get('reviewer'),str) or not review['reviewer'].strip()
                or not isinstance(review.get('reason'),str) or not review['reason'].strip()
                or any(type(review.get(f)) is not int or not 0<=review[f]<=2 for f in fields)):
            raise ValueError('Review needs exact result hash, explicit provenance and independent scores')
        seen.add(key); groups[(review['reviewer_type'],row['arm'])].append(review)
    summary['reviewed_quality'] = {kind:{arm:{'reviewed_turns':len(values),
        'full_correct_rate':sum(v['correctness']==2 for v in values)/len(values),
        **{f:statistics.mean(v[f] for v in values) for f in fields}}
        for (source,arm),values in groups.items() if source==kind} for kind in ('ai','human')}
    human = sum(len(v) for (kind,_),v in groups.items() if kind=='human')
    summary['quality_review_pending'] = human < summary.get('expected_turns', len(rows))
    summary['accuracy_source'] = 'human_and_ai_separately' if reviews else 'not_measured'
    return summary


def summarize_dialogues(rows, expected_turns):
    groups, paired = defaultdict(list), defaultdict(dict)
    for row in rows:
        groups[row['arm']].append(row)
        paired[(row['dialogue_id'], row['turn'])][row['arm']] = row
    arms = {}
    for arm, values in groups.items():
        calls = [u for row in values for u in row['result']['request_usage']]
        arms[arm] = {'completed_turns': len(values), 'logical_calls': len(calls), **usage_metrics(calls),
            'new_calls_when_turns_computed': sum(r['new_calls'] for r in values),
            'reused_calls_when_turns_computed': sum(r['reused_calls'] for r in values),
            'p50_seconds': percentile([r['seconds'] for r in values], .5),
            'p95_seconds': percentile([r['seconds'] for r in values], .95),
            'verified': sum(r['result'].get('multi_agent',{}).get('answer_status') == 'verified' for r in values),
            'verified_partial': sum(r['result'].get('multi_agent',{}).get('answer_status') == 'verified_partial' for r in values),
            'independent_answer_accuracy': None}
    comparable = [v for v in paired.values() if set(v) >= {'full', 'compact'}
                  and v['full']['provided_evidence_sha256'] == v['compact']['provided_evidence_sha256']]
    totals = {}
    for arm in ('full', 'compact'):
        usages = [u for v in comparable for u in v[arm]['result']['request_usage']]
        metric = usage_metrics(usages)
        totals[arm] = None if metric['unreported_usage_calls'] else (
            metric['input_tokens'] + metric['output_tokens'] if metric['input_tokens'] is not None else None)
    ratio = totals['compact'] / totals['full'] if totals['full'] and totals['compact'] is not None else None
    return {'status': 'completed' if len(rows) == expected_turns else 'partial' if rows else 'prepared',
            'completed_turns': len(rows), 'expected_turns': expected_turns, 'arms': arms,
            'same_evidence_cost_pairs': len(comparable), 'same_evidence_reported_token_ratio': ratio,
            'quality_review_pending': True, 'accuracy_source': 'not_measured',
            'limitation': 'Controlled frozen retrieval; histories are generated separately per arm. '
                          'Verifier acceptance and probe completion are not answer accuracy. '
                          'Raw call ledger includes unknown/failed attempts; usage totals are reported, not billing.'}
