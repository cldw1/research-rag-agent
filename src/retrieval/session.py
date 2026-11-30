"""Per-request query state and retrieval trace; the trace omits query text."""

from copy import deepcopy
from inspect import signature
from threading import RLock


RETRIEVAL_RESOURCE_LOCK = RLock()


EVIDENCE_ORDERS = {
    'rrf': 'RRF（默认）',
    'bm25_first': '两路首位优先（BM25 先）',
    'dense_first': '两路首位优先（Dense 先）',
}


class RetrievalSession:
    def __init__(self, retriever, *, rerank_policy=None, reranker=None):
        if rerank_policy is not None and rerank_policy.enabled:
            from src.retrieval.cross_encoder import RerankedRetriever
            retriever = RerankedRetriever(retriever, rerank_policy, scorer=reranker)
        self._retriever= retriever
        self._order=getattr(retriever,'evidence_order','rrf')
        self._document_ids=tuple(getattr(retriever,'document_ids',(retriever.paper_id,)))
        self._calls=[]
        self._lexical_pair = None
        try:
            capability = getattr(retriever, 'supports_lexical_query', None)
            self.supports_lexical_query = (capability if type(capability) is bool else
                'lexical_query' in signature(retriever.search).parameters)
        except (TypeError, ValueError):
            self.supports_lexical_query = False

    def __getattr__(self, name):
        return getattr(self._retriever,name)

    def set_lexical_query(self, query, sparse):
        # Exact-match and request-local: never translate a different subquery
        # with this pair or mutate the cached/shared retriever.
        self._lexical_pair = (query, sparse) if sparse and self.supports_lexical_query else None

    def search(self, *args, **kwargs):
        query = kwargs.get('query', args[0] if args else None)
        method=kwargs.get('method',args[4] if len(args)>4 else 'hybrid')
        matched = self._lexical_pair is not None and query == self._lexical_pair[0]
        if matched and method != 'dense' and 'lexical_query' not in kwargs:
            kwargs['lexical_query'] = self._lexical_pair[1]
        translated = method != 'dense' and kwargs.get('lexical_query') not in (None, query)
        # SentenceTransformer/tokenizer resources are cached across UI jobs.
        # Keep encoding and FAISS/BM25 reads together; model I/O stays parallel.
        with RETRIEVAL_RESOURCE_LOCK:
            result=self._retriever.search(*args,**kwargs)
        paper_id=kwargs.get('paper_id',args[1] if len(args)>1 else self._retriever.paper_id)
        is_scope=len(self._document_ids)>1 and paper_id==self._retriever.paper_id
        actual=('global_relevance' if is_scope and getattr(self._retriever,'sharded',False)
                else self._order if is_scope and method=='hybrid' else 'rrf' if method=='hybrid' else method)
        record = {'paper_id':str(paper_id),'method':method,'evidence_order':actual,
            'document_ids':list(self._document_ids) if is_scope else [str(paper_id)],
            'top_k':kwargs.get('top_k',args[2] if len(args)>2 else 5),'result_count':len(result),
            'lexical_translation_applied': translated}
        rerank = getattr(self._retriever, 'last_rerank', None)
        if rerank is not None:
            record['reranking'] = deepcopy(rerank)
        self._calls.append(record)
        return result

    def snapshot(self):
        return {'multi_document_order':self._order,'selection_version':'global-relevance-v2' if getattr(self._retriever,'sharded',False) else 'branch-head-priority-v1',
                'body_searches':deepcopy(self._calls)}
