"""Fingerprinted multi-agent experiments, model I/O replay and honest metrics."""

import json
import os
import statistics
import time
import uuid
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from threading import RLock

from src.llm.provider import Completion, ModelError, ToolCall
from src.storage.artifacts import fingerprint


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def portable_messages(messages):
    return [{k:v for k,v in m.items() if k in ('role','content','reference_context','tool_calls','tool_call_id')}
            for m in messages]


class RecordingProvider:
    def __init__(self, inner, directory):
        self.inner, self.directory, self.config = inner, Path(directory), inner.config

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def close(self):
        self.inner.close()

    def complete(self, messages, **kwargs):
        request = {'config': self.config.to_dict(), 'messages': portable_messages(messages), 'options': kwargs}
        key = fingerprint(request)
        path = self.directory / (uuid.uuid4().hex + '.json')
        record = {'request_sha256': key, 'request': request, 'status': 'intent', 'started_ns':time.monotonic_ns()}
        write(path, record)
        try:
            response = self.inner.complete(messages, **kwargs)
            value = {'content':response.content, 'tool_calls':[asdict(c) for c in response.tool_calls],
                     'usage':response.usage, 'finish_reason':response.finish_reason}
            write(path, {**record, 'status':'completed', 'response':value, 'response_sha256':fingerprint(value)})
            return response
        except Exception as exc:
            from src.agent.multi_runtime import safe_code
            write(path, {**record, 'status':'unknown', 'error_code':safe_code(exc)})
            raise


class ReplayProvider:
    """Strict normalized protocol replay; never falls through to the network."""
    def __init__(self, config, directory, *, shared=None):
        self.config = config
        if shared is None:
            entries = defaultdict(list)
            for item in sorted((read(path) for path in Path(directory).glob('*.json')),key=lambda r:r.get('started_ns',0)):
                if item['request_sha256'] != fingerprint(item['request']):
                    raise ValueError('Recorded request changed')
                if item['status'] == 'completed':
                    if item['response_sha256'] != fingerprint(item['response']):
                        raise ValueError('Recorded response changed')
                    entries[item['request_sha256']].append(item['response'])
            shared = (entries, RLock())
        self.shared = shared

    def clone(self):
        return ReplayProvider(self.config, '', shared=self.shared)

    def close(self):
        pass

    def complete(self, messages, **kwargs):
        key = fingerprint({'config':self.config.to_dict(),'messages':portable_messages(messages),'options':kwargs})
        entries, lock = self.shared
        with lock:
            if not entries.get(key):
                raise ModelError('replay_miss', 'No matching recorded request; network replay is forbidden')
            value = entries[key].pop(0)
        return Completion(content=value['content'], tool_calls=tuple(ToolCall(**c) for c in value['tool_calls']),
                          usage=value['usage'], finish_reason=value['finish_reason'])


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values)-1)*fraction
    low, high = int(position), min(len(values)-1, int(position)+1)
    return values[low] + (values[high]-values[low])*(position-low)


def usage_metrics(usages):
    inputs = [u.get('prompt_tokens',u.get('input_tokens')) for u in usages]
    outputs = [u.get('completion_tokens',u.get('output_tokens')) for u in usages]
    return {'input_tokens':sum(x for x in inputs if x is not None) if any(x is not None for x in inputs) else None,
            'output_tokens':sum(x for x in outputs if x is not None) if any(x is not None for x in outputs) else None,
            'unreported_usage_calls':sum(a is None or b is None for a,b in zip(inputs,outputs))}


def output_diagnostics(result):
    from src.agent.research_agent import has_unexecuted_tool_protocol
    issues = []
    if not result.get('evidence_document_ids'):
        issues.append('no_body_evidence')
    if has_unexecuted_tool_protocol(result.get('answer','')):
        issues.append('unexecuted_tool_protocol')
    if result.get('truncated'):
        issues.append('truncated')
    if result.get('invalid_citations'):
        issues.append('invalid_citations')
    if result.get('missing_citations'):
        issues.append('missing_citations')
    return {'structurally_usable':not issues,'structural_issues':issues,
            'answer_status':result.get('multi_agent',{}).get('answer_status','unverified')}


REVIEW_FIELDS = ('answer_correct','citation_supported','ownership_correct','missing_information_correct')


def summarize(records, reviews=()):
    review_map = {}
    for review in reviews:
        key = (review['question_id'], review['variant'])
        if (key in review_map or review.get('human_reviewed') is not True
                or not isinstance(review.get('reviewer'),str) or not review['reviewer'].strip()
                or any(type(review.get(field)) is not bool for field in REVIEW_FIELDS)):
            raise ValueError('Reviews need unique IDs, a human reviewer and explicit boolean scores')
        review_map[key] = review
    by_variant = defaultdict(list)
    for record in records:
        by_variant[record['variant']].append(record)
    reviewable = {(r['question_id'],r['variant']) for r in records if r['status']=='completed'}
    if not set(review_map) <= reviewable:
        raise ValueError('Review references a missing or failed outcome')
    output = {}
    for variant, rows in sorted(by_variant.items()):
        complete = [r for r in rows if r['status']=='completed']
        judged = []
        for row in complete:
            review = review_map.get((row['question_id'],variant))
            if review:
                if review.get('result_sha256') != row['result_sha256']:
                    raise ValueError('Review does not match this exact answer/result')
                judged.append(review)
        times = [r['seconds'] for r in complete]
        metric = {'attempted_cases':len(rows), 'completed_cases':len(complete), 'failed_cases':len(rows)-len(complete),
                  'structurally_audited_cases':sum('structurally_usable' in r for r in complete),
                  'structurally_usable_cases':sum(r.get('structurally_usable') is True for r in complete),
                  'human_reviewed_cases':len(judged), 'p50_seconds':percentile(times,.5), 'p95_seconds':percentile(times,.95),
                  'model_calls':sum(r.get('model_calls',0) for r in rows),
                  'invalid_citations':sum(r.get('invalid_citations',0) for r in complete),
                  'usage_unreported_calls':sum(r.get('unreported_usage_calls',0) for r in rows)}
        for name in ('input_tokens','output_tokens'):
            values = [r[name] for r in rows if r.get(name) is not None]
            metric[name] = sum(values) if values else None
        for name in ('document_presence','mean_full_evidence_recall','all_required_papers_hit','all_gold_complete'):
            values = [r['retrieval'][name] for r in complete if r.get('retrieval',{}).get(name) is not None]
            metric[name] = statistics.mean(values) if values else None
        metric['human_quality'] = {name:statistics.mean(r[name] for r in judged) if judged else None for name in REVIEW_FIELDS}
        metric['verifier_acceptance'] = statistics.mean(r.get('verification')=='verified' for r in complete) if complete and variant=='D' else None
        output[variant] = metric
    return {'variants':output, 'semantic_accuracy_source':'human_reviews_only',
            'inference_limit':'Small development corpus; correlated questions, no broad generalization claim.'}


def verify_manifest(directory, current_identity):
    manifest = read(Path(directory)/'manifest.json')
    if manifest.get('identity') != fingerprint(current_identity):
        raise ValueError('Code, dataset, model, source indexes or protocol changed; use a new run')
    if manifest.get('inputs') != current_identity:
        raise ValueError('Manifest content changed')
    return manifest
