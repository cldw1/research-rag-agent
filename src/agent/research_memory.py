"""Evidence-only research memory and bounded, role-specific projections.

Source acknowledgements are recorded in THIRD_PARTY_NOTICES.md.
Full dialogue remains in ConversationStore. Compression drops duplicate text
and projects references; it never turns an assistant answer into a source fact.
"""

import json
import re
from copy import deepcopy
from dataclasses import dataclass

from src.storage.artifacts import fingerprint


@dataclass(frozen=True)
class MemoryPolicy:
    enabled: bool = True
    max_facts: int = 64
    max_questions: int = 12
    projection_bytes: int = 5000
    selection: str = 'legacy'
    archive_questions: int = 64
    history_bytes: int = 4500

    def __post_init__(self):
        if (type(self.enabled) is not bool or not 1 <= self.max_facts <= 128
                or type(self.max_facts) is not int or type(self.max_questions) is not int
                or type(self.projection_bytes) is not int
                or not 1 <= self.max_questions <= 32 or not 512 <= self.projection_bytes <= 12000
                or self.selection not in ('legacy', 'semantic-v2', 'semantic-v3')
                or type(self.archive_questions) is not int or not 12 <= self.archive_questions <= 128
                or type(self.history_bytes) is not int or not 512 <= self.history_bytes <= 12000):
            raise ValueError('Invalid memory policy')


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class ResearchMemory:
    version = 'evidence-memory-v1'

    def __init__(self, bindings, chunks, *, policy=None, state=None):
        self.policy = policy or MemoryPolicy()
        self.bindings = dict(bindings)
        self.chunks = {(c['paper_id'], c['chunk_id']): c for c in chunks}
        self.state = {'version': self.version, 'bindings': self.bindings, 'questions': [],
                      'facts': [], 'unresolved_questions': [], 'compression_count': 0,
                      'active': {'entities': [], 'constraints': [], 'comparison_targets': list(bindings) if len(bindings)>1 else []}}
        if self.policy.enabled and state and state.get('version') == self.version:
            self.state = deepcopy(state)
            self.state['bindings'] = self.bindings
            self.state.setdefault('active', {'entities': [], 'constraints': [], 'comparison_targets': []})
            self.state['facts'] = [f for f in self.state.get('facts', []) if self.valid_fact(f)]
            if state.get('bindings') != self.bindings:
                self.state['active']['comparison_targets'] = list(bindings) if len(bindings)>1 else []

    @classmethod
    def from_turns(cls, bindings, chunks, turns, *, policy=None, model=None):
        if policy and policy.selection in ('semantic-v2', 'semantic-v3'):
            from src.agent.adaptive_memory import AdaptiveResearchMemory
            return AdaptiveResearchMemory.from_turns(bindings, chunks, turns, policy=policy, model=model)
        completed = [t for t in turns if t['status'] == 'completed' and t['result'].get('agent_mode') != 'direct']
        latest = completed[-1]['result'].get('research_memory') if completed else None
        memory = cls(bindings, chunks, policy=policy, state=latest)
        if latest is None:
            for turn in completed[-memory.policy.max_questions:]:
                memory.update(turn['question'], turn['result'])
        return memory

    def valid_fact(self, fact):
        if not isinstance(fact, dict):
            return False
        chunk = self.chunks.get((fact.get('document_id'), fact.get('chunk_id')))
        return bool(chunk and fact.get('index_id') == self.bindings.get(fact.get('document_id'))
                    and fact.get('text_hash') == fingerprint(chunk['text']) and fact.get('text') == chunk['text'])

    def update(self, question, result):
        if not self.policy.enabled:
            return
        if re.search(r'^\s*(新话题|换个话题|new topic|forget the previous)', question, re.I):
            self.state['questions'], self.state['unresolved_questions'] = [], []
            self.state['active'] = {'entities': [], 'constraints': [], 'comparison_targets': list(self.bindings) if len(self.bindings)>1 else []}
        from src.retrieval.query_constraints import identifiers
        active = self.state['active']
        active['entities'] = list(dict.fromkeys([*active['entities'], *sorted(identifiers(question))]))[-32:]
        if re.search(r'取消限制|不再限制|remove (?:the )?constraints?', question, re.I):
            active['constraints'] = []
        elif re.search(r'仅|只|不要|不使用|至少|至多|超过|\b(?:only|without|exclude|at least|at most)\b|\d', question, re.I):
            if question not in active['constraints']:
                active['constraints'].append(question)
                active['constraints'] = active['constraints'][-8:]
        questions = self.state['questions']
        if not questions or questions[-1] != question:
            questions.append(question)
        self.state['questions'] = questions[-self.policy.max_questions:]
        by_key = {(f['document_id'], f['chunk_id']): f for f in self.state['facts']}
        for source in result.get('cited_sources', []):
            key = (source['paper_id'], source['chunk_id'])
            chunk = self.chunks.get(key)
            if chunk is None or key[0] not in self.bindings:
                continue
            # Exact complete chunk text, not an LLM-generated claim or a clipped qualifier.
            by_key[key] = {'document_id': key[0], 'index_id': self.bindings[key[0]], 'chunk_id': key[1],
                           'citation': source['citation'], 'text': chunk['text'], 'text_hash': fingerprint(chunk['text'])}
        facts = list(by_key.values())
        if len(facts) > self.policy.max_facts:
            self.state['compression_count'] += 1
        self.state['facts'] = facts[-self.policy.max_facts:]
        unresolved = self.state['unresolved_questions']
        if result.get('missing_document_ids') or result.get('multi_agent', {}).get('answer_status') in ('abstained', 'verified_partial'):
            if question not in unresolved:
                unresolved.append(question)
        elif question in unresolved:
            unresolved.remove(question)
        self.state['unresolved_questions'] = unresolved[-8:]

    def view(self, role, *, document_id=None, question=None, byte_budget=None):
        if not self.policy.enabled:
            return {}
        from src.retrieval.query_rewrite import needs_history
        if question is not None and not needs_history(question):
            return {}  # Independent questions do not inherit old topics or constraints.
        questions = self.state['questions']
        value = {'version': self.version, 'role': role,
                 'papers': [{'document_id': did, 'title': next((c.get('title', did) for c in self.chunks.values() if c['paper_id']==did), did)}
                            for did in self.bindings if document_id is None or did == document_id],
                 'recent_user_questions': list(questions),
                 'entities': list(self.state['active']['entities']),
                 'user_constraints': list(self.state['active']['constraints']),
                 'comparison_targets': [did for did in self.state['active']['comparison_targets'] if document_id is None or did==document_id],
                 'unresolved_questions': list(self.state['unresolved_questions'])}
        if role not in ('rewrite', 'plan'):
            facts = [f for f in self.state['facts'] if (document_id is None or f['document_id']==document_id)
                     and self.valid_fact(f)]
            if question:
                terms=set(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]',question.casefold()))
                # The least relevant pointers are removed first under budget;
                # use current question words and verified text, never gold labels.
                def priority(f):
                    title=self.chunks[(f['document_id'],f['chunk_id'])].get('title','').casefold()
                    named=bool(title and title in question.casefold())
                    words=set(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]',(f['document_id']+' '+title+' '+f['text']).casefold()))
                    return (named,len(terms.intersection(words)))
                facts.sort(key=priority)
            value['evidence_references'] = [{k:v for k,v in f.items() if k != 'text'} for f in facts]
        if role == 'rewrite':
            # Routing sees user language, paper identities and constraints, never fact text.
            value.pop('unresolved_questions')
        limit = self.policy.projection_bytes if byte_budget is None else min(self.policy.projection_bytes, byte_budget)
        while len(packed(value).encode('utf-8')) > limit:
            # Keep source pointers available on long follow-ups. Old questions
            # and redundant paper descriptions can be recovered from storage;
            # current constraints and at least the most recent question survive
            # preferentially. Drop whole entries, never slice a source reference.
            if role not in ('rewrite','plan') and value.get('evidence_references'):
                candidates = ('unresolved_questions', 'papers', 'entities', 'comparison_targets',
                              'recent_user_questions', 'evidence_references', 'user_constraints')
                if len(value['recent_user_questions']) <= 1:
                    candidates = tuple(k for k in candidates if k != 'recent_user_questions') + ('recent_user_questions',)
            else:
                candidates = ('evidence_references', 'recent_user_questions', 'unresolved_questions', 'user_constraints', 'entities', 'papers', 'comparison_targets')
            field = next((name for name in candidates if value.get(name)), None)
            if field is None:
                return {}
            value[field].pop(0)  # Remove whole entries; do not truncate negation or numbers.
        return value

    def to_dict(self):
        return deepcopy(self.state) if self.policy.enabled else None

    def stats(self):
        stored = len(packed(self.state).encode('utf-8'))
        projected = len(packed(self.view('plan')).encode('utf-8'))
        return {'facts': len(self.state['facts']), 'questions': len(self.state['questions']),
                'stored_bytes': stored, 'plan_projection_bytes': projected,
                'compression': 'deduplication_and_provenance_projection', 'enabled': self.policy.enabled}
