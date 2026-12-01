"""Request-scoped reranking over immutable retrieved candidates.

Uses contextual passages and rank blending over version-bound retrievers.
Model loading is lazy and local-only during questions. See THIRD_PARTY_NOTICES.md.
"""

import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock


_MODELS, _LOCK = {}, RLock()
MODEL_REVISIONS = {
    'cross-encoder/ms-marco-MiniLM-L6-v2': '233902d25c440f23af6f7d6e94d2946bac0bee0a',
    'BAAI/bge-reranker-base': '2cfc18c9415c912f9d8155881c133215df768a70',
}


@dataclass(frozen=True)
class RerankPolicy:
    enabled: bool = False
    model_name: str = 'cross-encoder/ms-marco-MiniLM-L6-v2'
    candidate_k: int = 30
    retrieval_weight: float = .5
    fallback: bool = True
    device: str = 'cpu'
    adaptive: bool = False

    def __post_init__(self):
        if (type(self.enabled) is not bool or type(self.fallback) is not bool or type(self.adaptive) is not bool
                or type(self.candidate_k) is not int or not 10 <= self.candidate_k <= 64
                or type(self.retrieval_weight) not in (int, float)
                or not 0 <= self.retrieval_weight <= 1
                or self.model_name not in ('cross-encoder/ms-marco-MiniLM-L6-v2', 'BAAI/bge-reranker-base')
                or self.device not in ('cpu','cuda')):
            raise ValueError('Invalid reranking policy')


def cached_scorer(policy):
    with _LOCK:
        key = (policy.model_name, policy.device)
        if key not in _MODELS:
            from sentence_transformers import CrossEncoder
            cache = Path(__file__).resolve().parents[2] / 'models' / 'reranker_cache'
            _MODELS[key] = CrossEncoder(policy.model_name, device=policy.device, max_length=512,
                revision=MODEL_REVISIONS[policy.model_name], cache_folder=str(cache), local_files_only=True)
            while len(_MODELS)>1:
                _MODELS.pop(next(iter(_MODELS)))
        return _MODELS[key]


class RerankedRetriever:
    def __init__(self, retriever, policy, *, scorer=None):
        self.inner, self.policy, self.scorer = retriever, policy, scorer
        self.last_rerank = None
        if hasattr(retriever, 'document_retrievers'):
            self.document_retrievers = {did: RerankedRetriever(member, policy, scorer=scorer)
                                       for did, member in retriever.document_retrievers.items()}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def search(self, query, paper_id, top_k=5, candidate_k=50, method='hybrid', **kwargs):
        if type(top_k) is not int or not 1 <= top_k <= 64:
            raise ValueError('Invalid reranking result limit')
        if paper_id != self.paper_id and hasattr(self, 'document_retrievers'):
            if paper_id not in self.document_retrievers:
                raise ValueError('Reranking scope violation')
            member = self.document_retrievers[paper_id]
            result = member.search(query, paper_id, top_k, candidate_k, method, **kwargs)
            self.last_rerank = member.last_rerank
            return result
        started = time.monotonic()
        shortlist = self.policy.candidate_k
        reason = 'configured_full'
        # Retain the full candidate budget for global multi-paper retrieval and
        # complex synthesis. A selected single-paper worker usually needs a
        # smaller shortlist; still run the same Cross-Encoder, never skip it.
        scoped = len(getattr(self.inner, 'document_ids', (paper_id,))) == 1
        complex_query = len(query) > 180 or bool(re.search(
            r"综合|对比|比较|推导|矛盾|权衡|多个条件|\b(?:compare|contrast|synthesis|tradeoff|contradiction|derive)\b",
            query, re.I))
        if self.policy.adaptive and scoped and not complex_query and shortlist > 20:
            shortlist = 20
            reason = 'bounded_single_paper'
        hits = self.inner.search(query, paper_id, max(top_k, shortlist),
                                 max(candidate_k, shortlist), method=method, **kwargs)
        original = {c['chunk_id']: c for c in self.inner.get_paper_data(paper_id)['chunks']}
        seen, candidates = set(), []
        for hit in hits:
            cid = hit['chunk_id']
            source = original.get(cid)
            if source is None or hit['paper_id'] != source['paper_id'] or hit['text'] != source['text']:
                raise ValueError('Reranker candidate identity mismatch')
            if cid not in seen:
                seen.add(cid); candidates.append(hit)
        self.last_rerank = {'policy': asdict(self.policy), 'candidate_count': len(candidates),
                            'candidate_budget': max(top_k, shortlist), 'budget_reason': reason,
                            'model_revision': MODEL_REVISIONS[self.policy.model_name],
                            'status': 'empty', 'duration_ms': 0}
        if not candidates:
            return []
        try:
            scorer = self.scorer or cached_scorer(self.policy)
            score_query = kwargs.get('lexical_query') or query
            self.last_rerank['query_source'] = 'lexical_query' if kwargs.get('lexical_query') else 'query'
            pairs = [(score_query, f"Title: {h.get('title', '')}\nSection: {h.get('section_name') or h.get('section', '')}\nPassage: {h['text']}")
                     for h in candidates]
            with _LOCK:
                raw = scorer.predict(pairs, batch_size=8, show_progress_bar=False)
            values = [float(v) for v in raw]
            if len(values) != len(candidates) or any(not math.isfinite(v) for v in values):
                raise ValueError('Invalid Cross-Encoder scores')
            semantic = sorted(range(len(candidates)), key=lambda i: (-values[i], candidates[i]['chunk_id']))
            semantic_rank = {i:r for r, i in enumerate(semantic, 1)}
            w = self.policy.retrieval_weight
            blended = {i: w / (5 + i + 1) + (1 - w) / (5 + semantic_rank[i]) for i in range(len(candidates))}
            ordered = sorted(range(len(candidates)), key=lambda i: (-blended[i], candidates[i]['chunk_id']))
            selection = ordered[:top_k]
            documents = list(getattr(self.inner, 'document_ids', [paper_id]))
            if len(documents) > 1 and not getattr(self.inner, 'sharded', False):
                # Preserve candidate opportunity for every represented paper.
                heads = [next((i for i in ordered if candidates[i]['paper_id'] == did), None) for did in documents]
                heads = [i for i in heads if i is not None]
                selection = list(dict.fromkeys(heads + ordered))[:top_k]
            result = [{**candidates[i], 'rank': r, 'pre_rerank_rank': i + 1,
                       'reranker_score': values[i], 'rerank_blended_score': blended[i]}
                      for r, i in enumerate(selection, 1)]
            self.last_rerank['status'] = 'applied'
        except Exception as exc:
            if not self.policy.fallback:
                raise
            # Same candidate prefix as before scoring; never invent a successful rerank.
            result = [{**hit, 'rank': i} for i, hit in enumerate(candidates[:top_k], 1)]
            self.last_rerank.update(status='fallback', error_type=type(exc).__name__)
        self.last_rerank.update(duration_ms=round((time.monotonic() - started) * 1000), result_count=len(result))
        return result
