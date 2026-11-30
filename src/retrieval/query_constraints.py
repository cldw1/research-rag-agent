"""Shared mechanical constraints for rewrites and bilingual retrieval queries.

These checks fail closed on recognizable drift; they do not prove semantic
equivalence. In particular, preserving a number's order is not a general parser
for arbitrary relations between variables and experimental conditions.
"""

from collections import Counter
import re


TERMS = re.compile(r'[A-Za-z][A-Za-z0-9_.+-]*')
NUMBERS = re.compile(r'(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


def normalized_terms(text):
    return {m.group().rstrip('._-').casefold() for m in TERMS.finditer(text)}


def identifier_spans(text):
    for match in TERMS.finditer(text):
        term = match.group().rstrip('._-')
        # Ordinary compounds (self-attention, fine-tuning) are not opaque model
        # IDs. Versioned names, acronyms and mixed-case IDs remain protected.
        if re.search(r'[A-Z]{2}|[a-z][A-Z]|\d', term):
            yield match.start(), match.start() + len(term), term.casefold()


def identifiers(text):
    return {term for _, _, term in identifier_spans(text)}


_TERM_ABBREVIATIONS = {
    'qa': r'问答|question[ -]answering',
    'nlp': r'自然语言处理|natural language processing',
    'llm': r'大(?:型)?语言模型|大模型|large language models?',
    'ml': r'机器学习|machine learning',
    'ai': r'人工智能|artificial intelligence',
    'gpu': r'显卡|图形处理器|graphics processing units?',
    'cpu': r'中央处理器|central processing units?',
    'bpe': r'字节对编码|byte[ -]pair encoding',
    'peft': r'参数高效微调|parameter[ -]efficient fine[ -]tuning',
}


def allowed_identifiers(text):
    """Permit only explicitly grounded terminology abbreviations, never model aliases."""
    return identifiers(text) | {term for term, pattern in _TERM_ABBREVIATIONS.items()
                                if re.search(pattern, text, re.I)}


def numeric_sequence(text):
    # Resolved GPT-3 / BGE-v1.5 names may come from history without introducing
    # an experimental number. Their complete identity is checked separately.
    chars = list(text)
    for start, end, _ in identifier_spans(text):
        chars[start:end] = ' ' * (end - start)
    return tuple(NUMBERS.findall(''.join(chars)))


_OPS = {
    'ge': r'at\s+least|(?:no|not)\s+(?:less|fewer)\s+than|至少|不少于|不低于|大于等于|>=|≥',
    'le': r'at\s+most|(?:no|not)\s+(?:more|greater)\s+than|至多|不超过|不高于|小于等于|<=|≤',
    'gt': r'more\s+than|greater\s+than|above|over|超过|高于|大于|>(?!=)',
    'lt': r'less\s+than|fewer\s+than|below|under|少于|低于|小于|<(?![=>])',
    'eq': r'exactly|恰好|等于|(?<![<>!])=(?!=)',
}
_BOUND = re.compile('(?:' + '|'.join(f'(?P<{key}>{pattern})' for key, pattern in _OPS.items())
                    + r')\s*(?P<value>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', re.I)
_POST_BOUND = re.compile(r'(?P<value>[+-]?\d+(?:\.\d+)?)\s*(?:个?\s*(?:tokens?|samples?|steps?|个))?\s*'
                         r'(?:(?P<ge>or\s+more|and\s+above|及以上|以上)|'
                         r'(?P<le>or\s+less|or\s+fewer|and\s+below|及以下|以下))', re.I)


def bounds(text):
    result = []
    for pattern in (_BOUND, _POST_BOUND):
        for match in pattern.finditer(text):
            operator = next(key for key in _OPS if key in match.groupdict() and match[key] is not None)
            result.append((operator, match['value']))
    return Counter(result)


def _without_bounds(text):
    return _POST_BOUND.sub(' ', _BOUND.sub(' ', text))


_NEGATION = re.compile(
    r"\b(?:not|no|without|never|cannot|can't|isn't|aren't|don't|doesn't|didn't|neither|nor)\b|"
    r'不(?!同)|未|没有|无需|无须|不能|不得|不可|并非', re.I)
_COMPARISON = re.compile(r'比较|对比|相比|区别|差异|而不是|而非|'
                         r'\b(?:compar\w*|versus|vs|differ|differences|rather\s+than|instead\s+of|over)\b', re.I)
_ONLY = re.compile(r'仅|只|唯一|\b(?:only|solely|exclusively)\b', re.I)
_NEGATION_GAP = re.compile(
    r'(?:(?:using|use|uses|require|requires|requiring|the|a|an|any|additional|direct|of|'
    r'training|fine-tuning|trained|with|使用|采用|需要|依赖|进行|经过|包含|任何|的|对|再|额外|训练|微调)|\s)*', re.I)


def _negative_body(text):
    # Contrastive exclusion can be translated with "over" / "rather than";
    # it is checked as comparison rather than counted as logical negation.
    return re.sub(r'而不是|而非', ' ', _without_bounds(text))


def negated_identifiers(text):
    body = _negative_body(text)
    spans, result = list(identifier_spans(body)), set()
    for negation in _NEGATION.finditer(body):
        after = next(((start, term) for start, _, term in spans if start >= negation.end()), None)
        if after and after[0] - negation.end() <= 64:
            gap = body[negation.end():after[0]]
            if _NEGATION_GAP.fullmatch(gap):
                result.add(after[1])
    return result


def validate_constraints(source, target):
    """Preserve ordered numbers, quantity bounds, polarity and named exclusions."""
    if numeric_sequence(source) != numeric_sequence(target):
        raise ValueError('Query changed the ordered numeric constraints')
    if bounds(source) != bounds(target):
        raise ValueError('Query changed a numeric bound')
    if _NEGATION.search(_negative_body(source)) and not _NEGATION.search(_negative_body(target)):
        raise ValueError('Query lost negation')
    if not negated_identifiers(source) <= negated_identifiers(target):
        raise ValueError('Query changed the target of a negation')
    if _COMPARISON.search(_without_bounds(source)) and not _COMPARISON.search(_without_bounds(target)):
        raise ValueError('Query lost comparison')
    if _ONLY.search(source) and not _ONLY.search(target):
        raise ValueError('Query lost an exclusivity constraint')
