"""Numeric citation syntax shared by answer finalization and optional retries."""

import re


_NUMERIC = r'\[[\d,，\s]*\d[\d,，\s]*\]'
# Literal notation must be distinguishable from evidence markers. Protect only
# delimited literal spans and unmistakable mathematical/ranking constructions;
# a bare [999] is still a citation, regardless of the registered source IDs.
_LITERAL = re.compile(
    r'(?m)^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n[\s\S]*?^ {0,3}(?P=fence)[ \t]*(?=\r?$)'
    r'|(?P<inline>`+)[^\n]*?(?P=inline)|\$\$[\s\S]*?\$\$|(?<!\$)\$(?!\s)[^\n$]+(?<!\s)\$(?!\$)'
    r'|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]'
    r'|(?:→|->|∈|\\to\b|\\in\b)\s*\[\s*\d+\s*,\s*\d+\s*\]'
    r'|\[\s*\d+\s*\](?:\s*[>＞<＜]\s*\[\s*\d+\s*\])+')
_CITATION = re.compile(_NUMERIC)


def citation_matches(answer: str):
    """Yield actual citation spans, excluding explicit literal notation."""
    literal = list(_LITERAL.finditer(answer))
    return (match for match in _CITATION.finditer(answer)
            if not any(span.start() <= match.start() and match.end() <= span.end()
                       for span in literal))


def extract_citation_numbers(answer: str) -> list[int]:
    """Read citation markers, not literal math/code; does not establish support."""
    return sorted({int(number) for match in citation_matches(answer)
                   for number in re.findall(r'\d+', match.group())})
