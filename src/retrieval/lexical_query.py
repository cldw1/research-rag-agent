# Adapted with permission; see THIRD_PARTY_NOTICES.md.
"""Contract for an English lexical query, independent of the semantic query."""
from __future__ import annotations

import re

from src.retrieval.query_constraints import (TERMS, NUMBERS, allowed_identifiers, identifiers, normalized_terms,
                                             validate_constraints)

CJK = re.compile(r'[\u3400-\u9fff]')
SPARSE_QUERY_INSTRUCTION = (
    'For retrieval also return sparse_query_en: a faithful English rendering of the standalone '
    'retrieval question for BM25 over English papers. Preserve the question topic, negation, '
    'comparison, all constraints, Latin paper/method/model names and numbers exactly. '
    'Keep numeric dates as digits; do not replace a numeric month with an English month name. '
    'Keep numbers in their input order and preserve their lower/upper bounds and negated targets. '
    'Do not answer, infer mechanisms, add facts, expand acronyms or invent related keywords. '
    'Use only information in the query. For an already English query copy it unchanged. '
)


def english_sparse_query(query: str, value: object = None) -> str:
    """Keep English input intact; require an explicit translation for Chinese input."""
    if not CJK.search(query):
        return query
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Chinese retrieval query requires non-empty sparse_query_en')
    translated = value.strip()
    if CJK.search(translated) or not TERMS.search(translated):
        raise ValueError('sparse_query_en must be English')
    # Translation can inflect ordinary English words embedded in Chinese (token/tokens,
    # model/models). Lexical equality is not a semantic validation of a translation.
    names = identifiers(query)
    translated_terms = normalized_terms(translated)
    if not names <= translated_terms:
        raise ValueError('sparse_query_en must preserve model/method identifiers')
    if not identifiers(translated) <= allowed_identifiers(query):
        raise ValueError('sparse_query_en invented a model/method identifier')
    validate_constraints(query, translated)
    return translated
