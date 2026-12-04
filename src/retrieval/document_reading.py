"""Bounded document/section evidence selection for interactive reading requests."""
import re

from src.generation.strict_context_builder import build_strict_context
from src.retrieval.structured_retriever import lexical_tokens


_SECTION_QUERY = re.compile(r'第\s*(\d+(?:\.\d+)*)\s*(?:章|节|小节)|(?:\b(?:section|chapter)\s+|§\s*)(\d+(?:\.\d+)*)\b|\b(\d+(?:\.\d+)+)\s*(?:节|小节)|(?:解释|讲解|介绍|阅读|精读|总结|概括|梳理|分析|讲讲)\s*(?:第\s*)?(\d+(?:\.\d+)+)(?![\d.])', re.I)
_HEADING = re.compile(r'(?m)^\s*(\d+(?:\.\d+)*)(?:[.、])?[ \t]*(?:\n[ \t\n]*)?([A-Za-z\u3400-\u9fff][^\n]{1,110})\s*$')
_REFERENCE = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*\s+)?(?:references|bibliography|参考文献|参考资料|引用文献)\s*$')
_INTRO = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*\s*[.\s]+)?(?:abstract|introduction|摘要|引言|绪论)\b')
_METHOD = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*\s*[.\s]+)?(?:methods?|methodology|algorithm|approach|研究方法|算法|方法)\b')
_END = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*\s*[.\s]+)?(?:conclusions?|discussion|limitations?|summary|结论|讨论|局限|小结)\b')


def reading_request(question):
    """Select only explicit overview/numbered-section requests; keep facts on RAG."""
    match = _SECTION_QUERY.search(question)
    if match:
        return ('section', next(g for g in match.groups() if g))
    if re.search(r'全文|整篇|整章|全文概述|本章(?:主要|内容|概述|总结)|主要讲了什么|主要内容是什么|'
                 r'\b(?:summari[sz]e|overview of)\s+(?:this|the|entire)\s+(?:paper|document|chapter)\b', question, re.I):
        return ('overview', None)
    if re.search(r'总结|概括|概述|梳理|精读', question) and re.search(r'这篇|该论文|本文|这份|该文档|这一章|本章|该章节|这章', question) and not re.search(r'中的|的(?:某|第|算法|公式|实验|数据|方法部分|引言部分)', question):
        return ('overview', None)
    if all(re.search(p, question) for p in ('核心贡献|主要贡献|核心内容', '研究方法|算法|方法', '局限|限制|不足')):
        return ('overview', None)
    return None


def _headings(chunk):
    # Prefer real parser headings; page-only metadata has no section identity.
    values = [str(v) for v in chunk.get('section_path', [])] + [str(chunk.get('section_name', ''))]
    values.append(chunk.get('text', ''))
    return list(dict.fromkeys(m[1] for value in values for m in _HEADING.finditer(value)))


def _section_span(chunks, target):
    headings = [_headings(c) for c in chunks]
    start = next((i for i, names in enumerate(headings) if target in names), None)
    if start is None:
        return None
    depth = len(target.split('.'))
    target_parts = tuple(map(int, target.split('.')))
    def is_later_boundary(number):
        parts = tuple(map(int, number.split('.')))
        # Bare page numbers and equation fragments can look like headings in
        # PDF text. A dotted section's boundary must share its chapter root.
        if depth > 1:
            return len(parts) >= 2 and parts[0] == target_parts[0] and len(parts) <= depth and parts > target_parts
        # For a whole chapter, a new numbered section under a later chapter
        # is a stronger boundary than a bare integer running page header.
        return len(parts) > 1 and parts[0] > target_parts[0] and parts[1] == 1
    def root_boundary(chunk):
        if depth != 1:
            return False
        # Standalone numbered article headings such as "3 Results" or
        # "3. Results" are valid boundaries. Avoid integer running pages.
        successor = str(target_parts[0] + 1)
        if any(re.match(r'^' + successor + r'(?:\.\s+|\s+|[、:])\S', str(v).strip())
               for v in [*chunk.get('section_path', ()), chunk.get('section_name', '')]):
            return True
        if re.search(r'(?m)^[ \t]*' + successor + r'(?:\.\s+|[ \t]+|[、:])[A-Za-z\u3400-\u9fff]', chunk.get('text', '')):
            return True
        return any(m[1] == successor and re.match(r'(?i)(?:abstract|introduction|methods?|materials|results|discussion|conclusions?|limitations|references|引言|方法|结果|结论|讨论|参考文献)\b', m[2])
                   for m in _HEADING.finditer(chunk.get('text', '')))
    end = next((i for i in range(start + 1, len(chunks)) if any(
        is_later_boundary(n) for n in headings[i]) or root_boundary(chunks[i])), len(chunks))
    return chunks[start:end]


def resolve_section_chunks(chunks, section):
    """Resolve an exact indexed heading or numbered heading; never fuzzy-guess."""
    def normalize(value):
        return ' '.join(str(value).split()).casefold()
    target = normalize(section)
    if not target:
        return []
    # Structured parser paths preserve the hierarchy. Match an exact path
    # component rather than a substring of prose or a guessed chapter name.
    def matches(value):
        value = normalize(value)
        return value == target or bool(re.fullmatch(r'\d+(?:\.\d+)*', target) and
                                      re.match(re.escape(target) + r'(?:\.\s+|\s+|[、:])', value))
    selected = [c for c in chunks if any(matches(v) for v in c.get('section_path', ())) or
                matches(c.get('section_name', ''))]
    if selected:
        # A repeated heading under two different parent sections is ambiguous.
        paths = set()
        for c in selected:
            path = tuple(map(normalize, c.get('section_path', ())))
            for i, part in enumerate(path):
                if matches(part):
                    paths.add(path[:i+1])
                    break
        if len(paths) > 1:
            return []
        return selected
    if re.fullmatch(r'\d+(?:\.\d+)*', target):
        return _section_span(chunks, target) or []
    # Page-only PDF parsers may still preserve a numbered heading in text.
    # Match its full title exactly; then use the same numbered boundary logic.
    numbers = list(dict.fromkeys(m[1] for c in chunks for m in _HEADING.finditer(c.get('text', ''))
                                 if normalize(m[2]) == target))
    if len(numbers) == 1:
        return _section_span(chunks, numbers[0]) or []
    if len(numbers) > 1:
        return []
    # Unnumbered standard article headings (e.g. Abstract) may appear on a
    # dedicated line without parser metadata. Require an exact line match and
    # a recognizable following boundary; do not match words inside prose.
    starts = [i for i, c in enumerate(chunks) if any(normalize(line) == target
              for line in c.get('text', '').splitlines())]
    if len(starts) != 1:
        return []
    start = starts[0]
    boundary = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*[.\s]+)?(?:abstract|introduction|methods?|materials and methods|results|discussion|conclusions?|limitations?|references|appendix|摘要|引言|方法|结果|讨论|结论|参考文献)\s*$')
    end = next((i for i in range(start+1, len(chunks)) if boundary.search(chunks[i].get('text', '')) or
                any('.' in n for n in _headings(chunks[i]))), None)
    return chunks[start:end] if end is not None else ([chunks[start]] if start == len(chunks)-1 else [])


def select_reading_evidence(chunks, paper_id, question, *, max_chars=12000, max_chunks=10):
    """Return original complete chunks only, within the selected index scope."""
    request = reading_request(question)
    if not request:
        return None
    kind, section = request
    pool = [c for c in chunks if c.get('paper_id') == paper_id and c.get('text', '').strip()]
    if not pool:
        return None
    if kind == 'section':
        span = _section_span(pool, section)
        if not span:
            return None  # Fall back to normal retrieval rather than guess a section.
        pool = span
    else:
        # Bibliography is not normally useful for overview facts. This uses an
        # actual heading, never a bare occurrence of the word 'references'.
        cutoff = next((i for i, c in enumerate(pool) if i > 0 and (
            _REFERENCE.search(c.get('text', '')) or _REFERENCE.fullmatch(c.get('section_name', '')))), len(pool))
        if cutoff:
            pool = pool[:cutoff]
    if not pool:
        return None

    def headings_for(pattern):
        return [i for i, c in enumerate(pool) if pattern.search(c.get('text', '')) or pattern.search(c.get('section_name', ''))]

    def adjacent(indices):
        return [j for i in indices for j in (i, i+1) if j < len(pool)]

    def spread():
        n = len(pool)
        return [round((n-1)*f) for f in (.45, .7, .25, .9)]

    if kind == 'overview':
        # Opening passages have priority even when the query is generic;
        # reserve middle and end coverage before filling remaining slots.
        opening = list(range(min(3, len(pool))))
        methods = adjacent(headings_for(_METHOD)[:2])
        ending = adjacent(headings_for(_END)[-1:])
        intro = adjacent(headings_for(_INTRO)[:2])
        coverage = spread()
        order = opening + methods[:1] + ending[:1] + [len(pool)-1, coverage[0], coverage[-1]] + methods[1:2] + ending[1:2] + intro + coverage + methods[2:]
    else:
        wanted = set(lexical_tokens(question))
        topical = sorted(range(len(pool)), key=lambda i: (-len(wanted.intersection(lexical_tokens(pool[i]['text']))), i))
        order = list(range(min(2, len(pool)))) + topical[:3] + spread() + topical
    selected = []
    for i in dict.fromkeys(order + list(range(len(pool)))):
        if len(selected) >= max_chunks:
            break
        trial = selected + [pool[i]]
        _, sources = build_strict_context(trial, max_chars=max_chars)
        if len(sources) == len(trial):
            selected = trial
    # Read in the original document order, without changing the underlying chunks.
    keys = {c['chunk_id'] for c in selected}
    ordered = [c for c in pool if c['chunk_id'] in keys]
    text, sources = build_strict_context(ordered, max_chars=max_chars)
    if not sources:
        return None
    return {'evidence': text, 'sources': sources, 'context_chars': len(text),
            'chunk_count': len(sources), 'selected_document_ids': [paper_id],
            'covered_document_ids': [paper_id], 'missing_document_ids': [],
            'reading_mode': kind, 'section_number': section,
            'document_chunk_count': len(pool)}
