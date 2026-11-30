"""Small bounded runtime for independently owned research agents.

Checkpoints are diagnostic snapshots, not an exactly-once remote-call queue.
No SDK clients, credentials or native provider signatures are serialized.
"""

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, replace
from threading import RLock, Timer

from src.llm.control import CancellationToken
from src.llm.provider import ModelError
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import RunCheckpoint


@dataclass(frozen=True)
class MultiAgentPolicy:
    max_model_calls: int = 16
    max_workers: int = 2
    max_documents: int = 5
    timeout_seconds: float = 120
    targeted_repair: bool = True
    verification_enabled: bool = True
    worker_mode: str = 'agent'
    evidence_selection: str = 'query-coverage-v1'
    verification_mode: str = 'legacy'
    partial_answers: bool = True
    context_view: str = 'compact'

    def __post_init__(self):
        if (type(self.max_model_calls) is not int or not 8 <= self.max_model_calls <= 32
                or type(self.max_workers) is not int or not 1 <= self.max_workers <= 2
                or type(self.max_documents) is not int or not 2 <= self.max_documents <= 5
                or not 1 <= self.timeout_seconds <= 300):
            raise ValueError("Invalid multi-agent budget")
        if (type(self.targeted_repair) is not bool or type(self.verification_enabled) is not bool
                or self.worker_mode not in ('agent', 'workflow')):
            raise ValueError('Invalid multi-agent strategy')
        if self.evidence_selection not in ('query-coverage-v1','round_robin'):
            raise ValueError('Invalid evidence-selection strategy')
        if self.verification_mode not in ('legacy', 'claims-v1') or type(self.partial_answers) is not bool:
            raise ValueError('Invalid answer-audit policy')
        if self.context_view not in ('compact', 'full'):
            raise ValueError('Invalid stage context view')


def select_agent_mode(mode, question, retriever, config, provider_factory, policy):
    if not isinstance(question, str) or not question.strip() or len(question) > 8000:
        raise ModelError('invalid_question', '问题不能为空且不能超过 8000 字符')
    if mode not in ("single", "auto", "multi"):
        raise ModelError("invalid_agent_mode", "无效的 Agent 协作模式")
    documents = getattr(retriever, "document_ids", (retriever.paper_id,))
    eligible = (2 <= len(documents) <= policy.max_documents and config.supports_tools
                and callable(provider_factory))
    if mode == "multi" and not eligible:
        raise ModelError("multi_agent_unavailable", "多 Agent 模式需要选择 2–5 篇文献、启用工具调用，并提供独立模型客户端")
    explicit = re.search(r"比较|对比|异同|区别|共同|分别|各篇|多篇|跨论文|\b(compare|contrast|differences?|similarities?|across papers)\b", question, re.I)
    return "multi" if eligible and (mode == "multi" or mode == "auto" and explicit) else "single"


def safe_code(exc):
    code = getattr(exc, "code", "agent_failed")
    return code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,64}", code) else "agent_failed"


class AgentRuntime:
    def __init__(self, policy, *, cancellation=None, on_event=None, checkpoint_dir=None, identity=None,
                 checkpoint=None, retry_unknown=False, hold_checkpoint=False):
        self.policy, self.parent, self.on_event = policy, cancellation, on_event
        self.started = time.monotonic()
        self.lock, self.token = RLock(), CancellationToken()
        self.deadline_expired = False
        self.checkpoint = checkpoint or (RunCheckpoint(checkpoint_dir) if checkpoint_dir else None)
        self.run_id = self.checkpoint.run_id if self.checkpoint else uuid.uuid4().hex
        self.path = self.checkpoint.path if self.checkpoint else None
        self.hold_checkpoint = hold_checkpoint
        self.base_elapsed = 0
        self.state = {"version": "multi-research-v2", "run_id": self.run_id,
                      "status": "running", "identity": identity or {}, "calls": [], "tasks": [], "events": [],
                      'nodes': {}, 'policy': asdict(policy)}
        if self.checkpoint and self.checkpoint.state:
            old = self.checkpoint.state
            match_identity = lambda item: {k:v for k,v in item.items() if k != 'turn_id'}
            if (old.get('version') != self.state['version'] or old.get('policy') != self.state['policy']
                    or fingerprint(match_identity(old.get('identity', {}))) != fingerprint(match_identity(identity or {}))):
                if not hold_checkpoint:
                    self.checkpoint.release()
                raise ModelError('checkpoint_mismatch', 'Question, scope, history, code, model or policy changed')
            if any(c['status'] in ('running','unknown') for c in old['calls']) and not retry_unknown:
                if not hold_checkpoint:
                    self.checkpoint.release()
                raise ModelError('checkpoint_unknown_call', 'Unconfirmed calls require explicit retry on resume')
            self.state = old
            self.state['identity'] = identity or {}
            self.state['status'] = 'running'
            for call in self.state['calls']:
                if call['status'] == 'running':
                    call['status'] = 'unknown'
            self.base_elapsed = float(old.get('elapsed_seconds', 0))
        self.parent_key = cancellation.register(self.token.cancel) if cancellation else None
        self.timer = Timer(max(.001, policy.timeout_seconds - self.base_elapsed), self._expire)
        self.timer.daemon = True
        self.timer.start()
        try:
            self.save()
        except Exception:
            self.timer.cancel()
            if self.parent:
                self.parent.unregister(self.parent_key)
            if self.checkpoint:
                self.checkpoint.release()
            raise

    def _expire(self):
        self.deadline_expired = True
        self.token.cancel()

    def check(self):
        if self.parent:
            self.parent.check()
        if self.deadline_expired or self.elapsed() >= self.policy.timeout_seconds:
            raise ModelError("agent_deadline", "Multi-agent deadline exceeded")
        self.token.check()

    def save(self):
        # One writer lock; SDK workers never share a SQLAlchemy Session.
        with self.lock:
            self.state['elapsed_seconds'] = round(self.elapsed(), 3)
            if self.checkpoint:
                self.checkpoint.write(self.state)

    def elapsed(self):
        return self.base_elapsed + time.monotonic() - self.started

    def node(self, key, value):
        with self.lock:
            self.state['nodes'][key] = value
            self.save()

    def event(self, stage, status, *, task_id=None, **extra):
        with self.lock:
            record = {"run_id": self.run_id, "span_id": uuid.uuid4().hex,
                      "parent_id": self.run_id, "task_id": task_id, "stage": stage,
                      "status": status, "elapsed_seconds": round(self.elapsed(), 3), **extra}
            self.state["events"].append(record)
            self.save()
            if self.on_event:
                self.on_event({"kind": "agent_stage", **record})

    def begin_call(self, role, reserve):
        self.check()
        with self.lock:
            if len(self.state["calls"]) >= self.policy.max_model_calls - reserve:
                raise ModelError("agent_budget_exceeded", "Shared model call budget exhausted")
            record = {"call_id": uuid.uuid4().hex, "role": role, "status": "running", "usage": {}}
            self.state["calls"].append(record)
            self.save()
            return record

    def finish_call(self, record, response=None, error=None, cache_key=None):
        with self.lock:
            record.update(status="completed" if error is None else "unknown", usage=dict(response.usage) if response else {})
            if error:
                record["error_code"] = safe_code(error)
            if response is not None and cache_key:
                self.state['nodes'][cache_key] = {'content': response.content, 'finish_reason': response.finish_reason,
                    'usage': response.usage, 'tool_calls': [asdict(c) for c in response.tool_calls]}
            self.save()

    def finish_task(self, task):
        with self.lock:
            self.state['tasks'] = [t for t in self.state['tasks'] if t['task_id'] != task['task_id']]
            self.state["tasks"].append(task)
            self.save()

    def close(self, status):
        self.timer.cancel()
        if self.parent:
            self.parent.unregister(self.parent_key)
        with self.lock:
            for call in self.state['calls']:
                if call['status'] == 'running':
                    call['status'] = 'unknown'
            self.state["status"] = status
            self.save()
        if self.checkpoint and not self.hold_checkpoint:
            self.checkpoint.release()

    def committed(self):
        with self.lock:
            self.state['committed'] = True
            self.save()


class BudgetProvider:
    """Count attempts atomically before transport; reserve synthesis/review calls."""
    def __init__(self, provider, runtime, role, *, reserve=0):
        self.inner, self.runtime, self.role, self.reserve = provider, runtime, role, reserve
        self.cache_key = None
        # Internal drafts and worker tokens are never streamed as the final answer.
        self.config = replace(provider.config, stream=False)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def close(self):
        close = getattr(self.inner, "close", None)
        if close:
            close()

    def complete(self, messages, **kwargs):
        record = self.runtime.begin_call(self.role, self.reserve)
        key = self.runtime.token.register(self.close)
        try:
            self.runtime.check()
            response = self.inner.complete(messages, **kwargs)
            self.runtime.finish_call(record, response=response, cache_key=self.cache_key)
            self.runtime.check()
            return response
        except Exception as exc:
            if record["status"] == "running":
                self.runtime.finish_call(record, error=exc)
            if self.runtime.deadline_expired:
                raise ModelError("agent_deadline", "Multi-agent deadline exceeded") from None
            raise
        finally:
            self.runtime.token.unregister(key)
