"""Read-only document tools; original chunks and bound indexes are never mutated."""
import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi

from src.embedding import semantic_query_text
from src.generation.strict_context_builder import build_strict_context
from src.llm.provider import ModelError
from src.retrieval.document_reading import resolve_section_chunks
from src.retrieval.session import RETRIEVAL_RESOURCE_LOCK
from src.retrieval.structured_retriever import lexical_rank_order, lexical_tokens


DOCUMENT_EVIDENCE_TOOLS = frozenset({'read_section', 'read_pages', 'expand_context', 'search_in_section',
                                     'locate_formula', 'locate_table', 'search_multiple_documents'})


def _normalized(text):
    return unicodedata.normalize('NFKC', text).strip()


def _number(text, prefix):
    match = re.fullmatch(rf'(?:{prefix}\s*[:.]?\s*)?\(?\s*([A-Za-z]?\d+(?:[.\-]\d+)*[A-Za-z]?)\s*\)?',
                         _normalized(text), re.IGNORECASE)
    return match.group(1) if match else None


def _math_line(text):
    return bool(re.search(r'[=≤≥≈∑∫√∂∞≠]|\\(?:frac|sum|int|begin|theta|alpha|beta)\b', text))


def _kind(chunk, kind):
    return kind in (chunk.get('source_metadata') or {}).get('block_kinds', [])


def _nearby(left, right):
    return (left.get('page_number') == right.get('page_number')
            and left.get('section_name') == right.get('section_name'))


class DocumentTools:
    def __init__(self, retriever, *, max_chars, known_sources):
        self.retriever, self.max_chars, self.known_sources = retriever, max_chars, known_sources
        self.document_ids = frozenset(getattr(retriever, 'document_ids', (retriever.paper_id,)))

    def _document(self, paper_id):
        if paper_id not in self.document_ids:
            raise ModelError('document_scope_violation', '此工具需要单篇已选文档的 ID，不能使用全库范围')
        # Use the bound member and its existing active-index validation. No file
        # paths are accepted, and all chunks/results must carry this document ID.
        data = self.retriever.get_paper_data(paper_id)
        members = getattr(self.retriever, 'document_retrievers', None)
        member = members[paper_id] if members is not None and paper_id in members else self.retriever
        chunks = data['chunks']
        if not chunks or any(c.get('paper_id') != paper_id for c in chunks):
            raise ModelError('no_evidence', '未找到该文档的有效索引内容')
        index_id = getattr(member, 'index_id', None)
        if index_id:
            chunks = [{**c, 'persistent_index_id': index_id} for c in chunks]
        return member, data, chunks

    def _payload(self, name, paper_id, candidates, **fields):
        # Preserve whole chunks. Try later candidates if an unusually long one
        # does not fit. Never fabricate a shorter source or its coordinates.
        kept = []
        for chunk in candidates:
            if len(kept) >= 8:
                break
            trial = kept + [chunk]
            _, sources = build_strict_context(trial, max_chars=self.max_chars)
            if len(sources) == len(trial):
                kept = trial
        text, sources = build_strict_context(kept, max_chars=self.max_chars)
        if not sources:
            raise ModelError('no_evidence', '当前范围没有可返回的完整片段，请缩小范围')
        return {'tool_name': name, 'paper_id': paper_id, 'evidence': text, 'sources': sources,
                'context_chars': len(text), 'chunk_count': len(sources), 'matched_chunks': len(candidates),
                'truncated': len(sources) < len(candidates), 'selected_document_ids': [paper_id],
                'covered_document_ids': [paper_id], 'missing_document_ids': [], **fields}

    @staticmethod
    def _section(chunks, section):
        found = resolve_section_chunks(chunks, section)
        if not found:
            raise ModelError('section_not_found', '该章节未能准确定位，请使用文档目录或按 PDF 页码读取')
        return found

    def get_document_profile(self, paper_id):
        member, _, chunks = self._document(paper_id)
        doc = getattr(member, 'document', None)
        sections = list(dict.fromkeys(str(c.get('section_name', '')) for c in chunks if c.get('section_name')))
        pages = sorted({c['page_number'] for c in chunks if type(c.get('page_number')) is int})
        return {'tool_name': 'get_document_profile', 'paper_id': paper_id,
                'title': str(getattr(doc, 'title', None) or chunks[0].get('title', ''))[:300],
                'filename': str(getattr(doc, 'filename', None) or chunks[0].get('source_metadata', {}).get('filename', ''))[:300],
                'author': str(getattr(doc, 'author', '') or '')[:300],
                'file_type': getattr(doc, 'file_type', None), 'page_count': getattr(doc, 'page_count', None),
                'indexed_page_count': len(pages), 'chunk_count': len(chunks), 'section_count': len(sections),
                'sections_preview': [s[:100] for s in sections[:12]], 'parse_status': getattr(doc, 'status', None),
                'metadata_only': True, 'note': 'Parsed metadata may be absent; do not infer authorship or research findings.'}

    def read_section(self, paper_id, section):
        _, _, chunks = self._document(paper_id)
        return self._payload('read_section', paper_id, self._section(chunks, section), section=section)

    def read_pages(self, paper_id, start_page, end_page):
        if end_page < start_page or end_page - start_page >= 5:
            raise ModelError('invalid_tool_arguments', '每次读取 1–5 个连续 PDF 页，结束页不得小于起始页')
        member, _, chunks = self._document(paper_id)
        pages = [c for c in chunks if type(c.get('page_number')) is int]
        if not pages:
            raise ModelError('pages_unavailable', '该文档没有已索引的稳定页码，请按章节或片段读取')
        page_count = getattr(getattr(member, 'document', None), 'page_count', None)
        if page_count is not None and end_page > page_count:
            raise ModelError('invalid_tool_arguments', '页码超过文档页数')
        found = [c for c in pages if start_page <= c['page_number'] <= end_page]
        return self._payload('read_pages', paper_id, found, start_page=start_page, end_page=end_page)

    def expand_context(self, paper_id, chunk_id, before, after):
        _, _, chunks = self._document(paper_id)
        pos = next((i for i, c in enumerate(chunks) if c['chunk_id'] == chunk_id), None)
        if pos is None or not any(s.get('paper_id') == paper_id and s.get('chunk_id') == chunk_id
                                  for s in self.known_sources()):
            raise ModelError('chunk_not_found', '请使用该文档已返回的有效 Chunk ID')
        nearby = chunks[max(0, pos-before):min(len(chunks), pos+after+1)]
        # Anchor is always first so a context cap cannot silently omit it.
        ordered = [chunks[pos]] + [c for c in nearby if c['chunk_id'] != chunk_id]
        payload = self._payload('expand_context', paper_id, ordered, anchor_chunk_id=chunk_id)
        if not any(s['chunk_id'] == chunk_id for s in payload['sources']):
            raise ModelError('no_evidence', '锚点超过上下文预算')
        return payload

    def search_in_section(self, paper_id, section, question):
        member, data, chunks = self._document(paper_id)
        found = self._section(chunks, section)
        # Search only in the section before ranking, so a globally popular
        # passage outside the section cannot displace a relevant local chunk.
        ids = {c['chunk_id'] for c in found}
        rows = [i for i, c in enumerate(chunks) if c['chunk_id'] in ids]
        vectors = np.asarray(data.get('vectors'))
        if vectors.ndim != 2 or len(vectors) != len(chunks) or not hasattr(member, 'model'):
            raise ModelError('section_search_unavailable', '当前索引不支持章节级混合检索，请使用章节读取')
        sparse = BM25Okapi([lexical_tokens(c['text']) or ['__empty__'] for c in found])
        bm25 = lexical_rank_order(sparse, question)
        query_text = semantic_query_text(member.model, question)
        with RETRIEVAL_RESOURCE_LOCK:
            if len(member.model.tokenizer.encode(query_text, add_special_tokens=True, truncation=False)) > member.model.max_seq_length:
                raise ModelError('invalid_tool_arguments', '检索问题超过 Embedding 长度上限')
            query_vector = np.asarray(member.model.encode([query_text], normalize_embeddings=True,
                                                          convert_to_numpy=True, show_progress_bar=False))[0]
            scores = vectors[rows] @ query_vector
        if not np.isfinite(scores).all():
            raise ModelError('section_search_unavailable', '章节向量得分无效')
        dense = np.argsort(-scores, kind='stable')
        fused = {}
        for order in (bm25, dense):
            for rank, i in enumerate(order, 1):
                fused[int(i)] = fused.get(int(i), 0.) + 1. / (60 + rank)
        ordered = [found[i] for i in sorted(fused, key=lambda i: (-fused[i], i))]
        return self._payload('search_in_section', paper_id, ordered, section=section, question=question, method='section_hybrid_rrf')

    def _located_payload(self, name, paper_id, chunks, anchors, neighbors, **fields):
        indices = list(dict.fromkeys(anchors + neighbors))
        payload = self._payload(name, paper_id, [chunks[i] for i in indices], **fields)
        matched = {chunks[i]['chunk_id'] for i in anchors}
        returned = {s['chunk_id'] for s in payload['sources']}
        if not matched.intersection(returned):
            raise ModelError('no_evidence', '定位到的原文片段超过上下文预算')
        payload['matched_anchor_ids'] = [chunks[i]['chunk_id'] for i in anchors if chunks[i]['chunk_id'] in returned]
        return payload

    def locate_formula(self, paper_id, formula):
        _, _, chunks = self._document(paper_id)
        number = _number(formula, r'(?:equation|eq|formula|式|公式)')
        anchors, neighbors = [], []
        for i, chunk in enumerate(chunks):
            lines = [_normalized(line) for line in chunk['text'].splitlines() if line.strip()]
            structured = _kind(chunk, 'formula')
            if number is None:
                if any(_normalized(formula) in line and (structured or _math_line(line)) for line in lines):
                    anchors.append(i)
                continue
            # A reference in a sentence ("see (5.14)") is not a formula label.
            label = rf'(?:\(\s*{re.escape(number)}\s*\)|\\tag\{{{re.escape(number)}\}})'
            for j, line in enumerate(lines):
                match = re.search(rf'{label}\s*$', line)
                if not match:
                    continue
                prefix = line[:match.start()].strip()
                previous = lines[j-1] if j else ''
                previous_chunk = i > 0 and _nearby(chunks[i-1], chunk) and (
                    _kind(chunks[i-1], 'formula') or _math_line(chunks[i-1]['text'].splitlines()[-1] if chunks[i-1]['text'].splitlines() else ''))
                if (structured or _math_line(prefix) or (not prefix and (_math_line(previous) or previous_chunk))):
                    anchors.append(i)
                    if not prefix and not previous and previous_chunk:
                        neighbors.append(i-1)
                    break
        if not anchors:
            raise ModelError('formula_not_found', '未在索引文本中定位公式；可读取相关章节或 PDF 页面核对')
        return self._located_payload('locate_formula', paper_id, chunks, anchors, neighbors,
                                     formula=formula, match_type='formula_label' if number else 'formula_text')

    def locate_table(self, paper_id, table):
        _, _, chunks = self._document(paper_id)
        number = _number(table, r'(?:table|表格|表)')
        anchors, neighbors = [], []
        for i, chunk in enumerate(chunks):
            lines = [_normalized(line) for line in chunk['text'].splitlines() if line.strip()]
            if number is not None:
                label = re.compile(rf'^(?:table\s*|表格?\s*){re.escape(number)}(?!\w|[.\-]\d)(?:\s*[:.、：]\s*|\s+|$)(.*)$', re.I)
                # Caption numbering must be exact. Exclude common prose references.
                found = any(m and not re.match(r'^(?:shows?|lists?|presents?|summari[sz]es?|reports?|contains?|gives?|provides?|illustrates?|indicates?|compares?|is|are|的|中|显示|给出|列出|所示)(?:\b|(?=[\u4e00-\u9fff]))', m.group(1), re.I)
                            for m in (label.match(line) for line in lines))
            else:
                found = any(line.casefold() == _normalized(table).casefold() and
                            (_kind(chunk, 'table') or re.match(r'^(?:table\s+|表格?\s*)\d', line, re.I)) for line in lines)
            if found:
                anchors.append(i)
                for j in (i-1, i+1):
                    if 0 <= j < len(chunks) and _nearby(chunk, chunks[j]) and _kind(chunks[j], 'table'):
                        neighbors.append(j)
        if not anchors:
            raise ModelError('table_not_found', '未在索引文本中定位表格标题；可读取相关章节或 PDF 页面核对')
        payload = self._located_payload('locate_table', paper_id, chunks, anchors, neighbors,
                                        table=table, match_type='table_caption')
        returned = {s['chunk_id'] for s in payload['sources']}
        payload['structured_table_included'] = any(_kind(chunks[i], 'table') and chunks[i]['chunk_id'] in returned
                                                   for i in anchors + neighbors)
        payload['note'] = ('Adjacent table blocks are contextual candidates; verify their caption before attributing cells. '
                           'The indexed format may omit rows, columns or figures.')
        return payload

    def search_multiple_documents(self, paper_id, question):
        # The scope ID is supplied by the conversation, never a caller-selected
        # path or arbitrary list of documents. Limit per-call local retrieval.
        ids = list(dict.fromkeys(getattr(self.retriever, 'document_ids', ())))
        if paper_id != self.retriever.paper_id or not 2 <= len(ids) <= 5:
            raise ModelError('invalid_tool_arguments', '逐篇检索需要包含 2–5 篇已选文献的会话范围 ID')
        groups = {}
        for did in ids:
            _, _, chunks = self._document(did)
            canonical = {c['chunk_id']: c for c in chunks}
            hits = self.retriever.search(query=question, paper_id=did, top_k=3, candidate_k=20, method='hybrid')
            if any(h.get('paper_id') != did or h.get('chunk_id') not in canonical for h in hits):
                raise ModelError('document_scope_violation', '逐篇检索返回了当前文献以外的片段')
            groups[did] = [canonical[cid] for cid in dict.fromkeys(h['chunk_id'] for h in hits[:3])]
        # Reserve one fitting source per paper before filling remaining slots.
        # Smaller alternatives prevent a long top hit from consuming the budget.
        def fits(candidates):
            return len(build_strict_context(candidates, max_chars=self.max_chars)[1]) == len(candidates)

        smallest = {did: min(group, key=lambda c: len(build_strict_context([c], max_chars=10**9)[0]))
                    for did, group in groups.items() if group}
        kept = []
        for pos, did in enumerate(ids):
            reserve = [smallest[d] for d in ids[pos+1:] if d in smallest]
            choice = next((c for c in groups[did] if fits(kept + [c] + reserve)), None)
            if choice is None:
                choice = next((c for c in sorted(groups[did], key=lambda c: len(c['text'])) if fits(kept + [c])), None)
            if choice is not None:
                kept.append(choice)
        kept_ids = {c['chunk_id'] for c in kept}
        candidates = kept + [c for rank in range(3) for did in ids for c in groups[did][rank:rank+1]
                             if c['chunk_id'] not in kept_ids]
        payload = self._payload('search_multiple_documents', paper_id, candidates, question=question,
                                method='per_document_hybrid', selected_document_ids=ids)
        counts = {did: sum(s['paper_id'] == did for s in payload['sources']) for did in ids}
        payload.update(covered_document_ids=[did for did in ids if counts[did]],
                       missing_document_ids=[did for did in ids if not counts[did]], document_counts=counts)
        return payload
