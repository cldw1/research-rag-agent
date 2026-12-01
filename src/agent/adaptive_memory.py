"""Selective, evidence-linked conversational memory for the interactive workspace.

Only user language is embedded. Stored answers and original evidence remain in
the conversation store; memory stores verified index pointers, not summaries
of research claims. All scoring is local and has a deterministic fallback.
"""

import re
from copy import deepcopy

import numpy as np

from src.agent.research_memory import packed
from src.retrieval.query_constraints import identifiers
from src.retrieval.query_rewrite import NEW_TOPIC, needs_history as _needs_history
from src.storage.artifacts import fingerprint


_RECALL = re.compile(r"回顾|先前|最初|此前|之前讨论|上次|\b(?:recall|revisit|earlier discussion|previously discussed|as we discussed|first question)\b", re.I)
_FIRST = re.compile(r"最初|第一个问题|第一轮|\b(?:first question|first turn|initial question)\b", re.I)
_EARLIEST = re.compile(r"最早|首次|第一次|\b(?:earliest|first mentioned|first discussion)\b", re.I)
_CONSTRAINT = re.compile(r"仅|只|不要|不使用|至少|至多|排除|\b(?:only|without|exclude|at least|at most|do not|must not)\b|\d", re.I)
_STOP = set("what which how why when where is are was were does do did it its they their them this that these those the a an of and or to in on for about please explain recall revisit earlier previous previously discussed question first turn initial".split())
_CJK_STOP = {"之前", "先前", "讨论", "回顾", "最初", "什么", "怎么", "如何", "问题", "这个", "那个", "这些", "那些", "一下", "继续", "详细", "可以", "是否", "了吗", "为什么"}


def needs_history(question):
    return _needs_history(question, adaptive=True)


def _terms(text):
    words = {w for w in re.findall(r"[a-z0-9][a-z0-9_.+-]*", text.casefold()) if w not in _STOP}
    for group in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(group[i:i+2] for i in range(len(group)-1) if group[i:i+2] not in _CJK_STOP)
    return words


def _size(value):
    return len(packed(value).encode("utf-8"))


def _answer_excerpt(answer, question, limit=1000):
    """Keep complete paragraphs, never invent or cut a numeric qualifier."""
    if len(answer.encode("utf-8")) <= limit:
        return answer
    marker = "[Earlier answer excerpt; context only, not paper evidence]\n"
    paragraphs = [p for p in re.split(r"\n\s*\n", answer) if p.strip()]
    terms = _terms(question)
    ranked = sorted(range(len(paragraphs)), key=lambda i: (len(terms & _terms(paragraphs[i])), -i), reverse=True)
    chosen = []
    for i in ranked:
        candidate = marker + "\n\n".join(paragraphs[j] for j in sorted(chosen + [i]))
        if len(candidate.encode("utf-8")) <= limit:
            chosen.append(i)
    return (marker + "\n\n".join(paragraphs[i] for i in sorted(chosen)) if chosen else
            "[Earlier answer remains in conversation history; retrieve original evidence again.]")


class AdaptiveResearchMemory:
    version = "evidence-memory-v2"

    def __init__(self, bindings, chunks, *, policy, model=None):
        self.policy, self.model = policy, model
        self.coverage_first = policy.selection == "semantic-v3"
        if self.coverage_first:
            self.version = "evidence-memory-v3"
        self.bindings = dict(bindings)
        self.chunks = {(c["paper_id"], c["chunk_id"]): c for c in chunks}
        self.titles = {c["paper_id"]: c.get("title", c["paper_id"]) for c in self.chunks.values()}
        self.state = {"version": self.version, "bindings": self.bindings, "questions": [],
                      "records": [], "facts": [], "unresolved_questions": [], "compression_count": 0}
        self.current_question = None
        self.selected = []
        self.backend = "not_needed"
        self.history_stats = {}
        self.projection_sizes = {}

    def _recall(self, question):
        return bool(_RECALL.search(question) or (self.coverage_first and _EARLIEST.search(question)))

    def _first(self, question):
        return bool(_FIRST.search(question) or (self.coverage_first and _EARLIEST.search(question)))

    def _mentioned_papers(self, question):
        """Recognize corpus titles/short titles, not inferred document identities."""
        found = []
        text = question.casefold()
        for did, title in self.titles.items():
            aliases = {title.casefold(), re.split(r"[:：]", title, maxsplit=1)[0].strip().casefold()}
            if any(len(alias) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text)
                   for alias in aliases):
                found.append(did)
        return found

    @classmethod
    def from_turns(cls, bindings, chunks, turns, *, policy, model=None):
        memory = cls(bindings, chunks, policy=policy, model=model)
        if not policy.enabled:
            return memory
        # Rebuild from committed turns rather than trusting an older snapshot.
        # A scope/index change is a boundary for facts and task constraints.
        eligible, seen = [], set()
        for turn in reversed(turns):
            if turn["status"] != "completed" or turn["result"].get("agent_mode") == "direct":
                continue
            if turn["result"].get("document_bindings") != dict(bindings):
                break
            if turn["question"] not in seen:
                eligible.append(turn)
                seen.add(turn["question"])
            if NEW_TOPIC.search(turn["question"]) or len(seen) >= policy.archive_questions:
                break
        for turn in reversed(eligible):
            memory.update(turn["question"], turn["result"])
        return memory

    def valid_fact(self, fact):
        if not isinstance(fact, dict):
            return False
        chunk = self.chunks.get((fact.get("document_id"), fact.get("chunk_id")))
        return bool(chunk and fact.get("index_id") == self.bindings.get(fact.get("document_id"))
                    and fact.get("text_hash") == fingerprint(chunk["text"])
                    and type(fact.get("citation")) is int and fact["citation"] > 0)

    def update(self, question, result):
        if not self.policy.enabled or result.get("agent_mode") == "direct":
            return
        if NEW_TOPIC.search(question):
            for field in ("questions", "records", "facts", "unresolved_questions"):
                self.state[field] = []
        by_key = {(f["document_id"], f["chunk_id"]): f for f in self.state["facts"]}
        used, used_docs = [], set()
        for source in result.get("cited_sources", []):
            key = (source.get("paper_id"), source.get("chunk_id"))
            chunk = self.chunks.get(key)
            index = self.bindings.get(key[0])
            if not chunk or not index or source.get("persistent_index_id", index) != index:
                continue
            fact = {"document_id": key[0], "index_id": index, "chunk_id": key[1],
                    "citation": source.get("citation"), "text_hash": fingerprint(chunk["text"])}
            if self.valid_fact(fact):
                by_key.pop(key, None)
                by_key[key] = fact
                used.append(fact["citation"])
                used_docs.add(fact["document_id"])
        facts = list(by_key.values())
        self.state["facts"] = facts[-self.policy.max_facts:]
        unresolved = bool(result.get("missing_document_ids") or result.get("multi_agent", {}).get("answer_status")
                          in ("abstained", "verified_partial"))
        # Deduplicate questions without discarding their latest evidence links.
        records = [r for r in self.state["records"] if r["question"] != question]
        records.append({"question": question, "entities": sorted(identifiers(question)),
                        "constraint": bool(_CONSTRAINT.search(question)), "unresolved": unresolved,
                        "citations": sorted(set(used))})
        if self.coverage_first:
            records[-1]["documents"] = sorted(used_docs)
        before = len(records)
        records = records[-self.policy.archive_questions:]
        while len(records) > 1 and _size(records) > 96000:
            records.pop(0)
        self.state["compression_count"] += before - len(records) + max(0, len(facts) - self.policy.max_facts)
        self.state["records"] = records
        # Compatibility with query rewriting; archive is a separately bounded list.
        self.state["questions"] = [r["question"] for r in records[-self.policy.max_questions:]]
        self.state["unresolved_questions"] = [r["question"] for r in records if r["unresolved"]][-8:]

    def _semantic_scores(self, question, records):
        """One small batch on the already loaded local embedding model."""
        if self.model is None or len(records) < 3:
            return {}
        try:
            from src.embedding import semantic_query_text
            from src.retrieval.session import RETRIEVAL_RESOURCE_LOCK
            texts = [semantic_query_text(self.model, q) for q in [question] + [r["question"] for r in records]]
            with RETRIEVAL_RESOURCE_LOCK:
                valid = [i for i, text in enumerate(texts) if len(self.model.tokenizer.encode(
                    text, add_special_tokens=True, truncation=False)) <= self.model.max_seq_length]
                if not valid or valid[0] != 0 or len(valid) < 2:
                    return {}
                vectors = np.asarray(self.model.encode([texts[i] for i in valid], batch_size=16,
                    normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False), dtype=float)
            if vectors.ndim != 2 or len(vectors) != len(valid) or not np.isfinite(vectors).all():
                return {}
            norms = np.linalg.norm(vectors, axis=1)
            if np.any(norms <= 0):
                return {}
            vectors = vectors / norms[:, None]
            self.backend = "local_embedding_and_lexical"
            return {idx-1: float(np.clip(score, -1, 1)) for idx, score in zip(valid[1:], vectors[1:] @ vectors[0])}
        except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
            return {}  # No network fallback or extra generation call.

    def prepare(self, question):
        if self.current_question == question:
            return
        self.current_question, self.selected, self._priority = question, [], []
        self.backend, self.projection_sizes = "not_needed", {}
        if not self.policy.enabled or not needs_history(question):
            return
        records = self.state["records"]
        if not records:
            return
        terms = _terms(question)
        recall = self._recall(question)
        if not recall:
            # A self-contained question starts a new active topic, but does not
            # delete the archive. Only explicitly named older entities may
            # cross this boundary without a recall request.
            anchor = max((i for i, r in enumerate(records) if not needs_history(r["question"])), default=0)
            named = identifiers(question)
            records = [r for i, r in enumerate(records) if i >= anchor or named.intersection(r["entities"])]
        self.backend = "lexical_and_recency" if terms else "recency"
        semantic = self._semantic_scores(question, records) if terms else {}
        count = len(records)
        def score(i):
            overlap = len(terms & _terms(records[i]["question"])) / max(1, len(terms))
            return 2 * overlap + max(0., semantic.get(i, 0.)) + .15 * (i + 1) / count
        # Pin recent context for pronoun resolution, plus relevant older tasks.
        ranked = sorted(range(count), key=lambda i: (score(i), i), reverse=True)
        pinned = [count-1] if recall else list(range(max(0, count-2), count))[::-1]
        if self.coverage_first and recall:
            explicit = self._mentioned_papers(question)
            anchors = []
            for did in explicit:
                named_records = [i for i, r in enumerate(records) if did in self._mentioned_papers(r["question"])]
                related = named_records or [i for i, r in enumerate(records) if did in r.get("documents", [])]
                if related:
                    anchors.append(min(related) if self._first(question) else next(i for i in ranked if i in related))
            # For unnamed earliest-reference queries, keep the oldest anchor and
            # lexical/semantic matches ahead of unrelated recent turns.
            if not anchors and self._first(question):
                anchors = [0]
            pinned = anchors + ranked[:2] + pinned
        elif self._first(question):
            pinned.insert(0, 0)
        chosen = list(dict.fromkeys(pinned + ranked))[:4]
        self.selected = [records[i] for i in sorted(chosen)]
        self._priority = [records[i]["question"] for i in chosen]

    def project_history(self, history, question):
        self.prepare(question)
        raw_bytes = 2 + sum(_size(turn) for turn in history) + max(0, len(history)-1)
        # A standalone question has no history dependency. Explicit topic
        # resets also prevent older history from reappearing on later turns.
        projected = []
        if self.policy.enabled and needs_history(question):
            boundary = max((i for i, turn in enumerate(history) if NEW_TOPIC.search(turn[0]["content"])), default=0)
            eligible = history[boundary:]
            recall = self._recall(question)
            anchor = (0 if recall else max((i for i, t in enumerate(eligible)
                        if not needs_history(t[0]["content"])), default=0))
            recent = list(range(max(anchor, len(eligible)-2), len(eligible)))[::-1]
            by_question = {t[0]["content"]: i for i, t in enumerate(eligible)}
            ranked = [by_question[q] for q in getattr(self, "_priority", []) if q in by_question]
            order = list(dict.fromkeys((ranked + recent) if recall else (recent + ranked)))
            chosen = {}
            for i in order:
                if len(chosen) >= 3:
                    break
                turn = eligible[i]
                pair = [{"role":"user", "content":turn[0]["content"]},
                        {"role":"assistant", "content":_answer_excerpt(turn[-1]["content"], question)}]
                candidate = {**chosen, i: pair}
                if _size([candidate[k] for k in sorted(candidate)]) <= self.policy.history_bytes:
                    chosen = candidate
            projected = [chosen[i] for i in sorted(chosen)]
        self.history_stats = {"history_turns_before": len(history), "history_turns_after": len(projected),
                              "history_bytes_before": raw_bytes, "history_bytes_after": _size(projected),
                              "selection_backend": self.backend}
        return projected

    def view(self, role, *, document_id=None, question=None, byte_budget=None):
        if not self.policy.enabled:
            return {}
        if self.current_question is None and question is not None:
            self.prepare(question)
        if self.current_question is not None and not needs_history(self.current_question):
            return {}
        records = self.selected if self.current_question is not None else self.state["records"][-4:]
        value = {"version": self.version, "role": role,
                 "papers": [{"document_id": d, "title": self.titles.get(d, d)} for d in self.bindings
                            if document_id is None or d == document_id],
                 "recent_user_questions": [r["question"] for r in records],
                 "entities": sorted({e for r in records for e in r["entities"]}),
                 "user_constraints": [r["question"] for r in records if r["constraint"]],
                 "comparison_targets": [d for d in self.bindings if document_id is None or d == document_id],
                 "unresolved_questions": [r["question"] for r in records if r["unresolved"]]}
        if role not in ("rewrite", "plan"):
            relevant = {c for r in records for c in r["citations"]}
            value["evidence_references"] = [deepcopy(f) for f in self.state["facts"] if f["citation"] in relevant
                and (document_id is None or f["document_id"] == document_id) and self.valid_fact(f)]
            if self.coverage_first:
                # Protect a verified pointer for each requested/represented
                # paper before allocating the remaining bounded pointer budget.
                priority = {}
                for i, q in enumerate(getattr(self, "_priority", [])):
                    for r in records:
                        if r["question"] == q:
                            for citation in r["citations"]:
                                priority.setdefault(citation, i)
                refs = sorted(value["evidence_references"], key=lambda f: priority.get(f["citation"], 999))
                buckets = {}
                for ref in refs:
                    buckets.setdefault(ref["document_id"], []).append(ref)
                doc_order = list(dict.fromkeys(self._mentioned_papers(self.current_question or question or "") + list(buckets)))
                ordered = []
                while any(buckets.values()):
                    for did in doc_order:
                        if buckets.get(did):
                            ordered.append(buckets[did].pop(0))
                value["evidence_references"] = ordered
        if role == "rewrite":
            value.pop("unresolved_questions")
        limit = min(self.policy.projection_bytes, byte_budget) if byte_budget is not None else self.policy.projection_bytes
        while _size(value) > limit:
            # Whole records only; keep the highest ranked question/constraint
            # until all less useful metadata has been removed.
            fields = ("unresolved_questions", "entities", "papers", "comparison_targets", "evidence_references",
                      "recent_user_questions", "user_constraints")
            field = next((f for f in fields if value.get(f)), None)
            if field is None:
                return {}
            if field in ("recent_user_questions", "user_constraints"):
                priority = getattr(self, "_priority", [])
                worst = max(range(len(value[field])), key=lambda i: priority.index(value[field][i])
                            if value[field][i] in priority else len(priority))
                value[field].pop(worst)
            else:
                value[field].pop(-1 if self.coverage_first and field == "evidence_references" else 0)
        self.projection_sizes[role] = max(self.projection_sizes.get(role, 0), _size(value))
        return value

    def to_dict(self):
        return deepcopy(self.state) if self.policy.enabled else None

    def stats(self):
        return {"enabled": self.policy.enabled, "facts": len(self.state["facts"]),
                "questions": len(self.state["questions"]), "archive_questions": len(self.state["records"]),
                "stored_bytes": _size(self.state), "plan_projection_bytes": self.projection_sizes.get("plan", 0),
                "compression": "coverage_first_evidence_pointers-v3" if self.coverage_first else "semantic_selection_and_evidence_pointers-v2",
                "selection_backend": self.backend, **self.history_stats}
