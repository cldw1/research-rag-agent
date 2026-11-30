"""Extract the exact source passages actually provided in the current response."""

import json
import re


def actual_evidence(result, chunks):
    canonical = {c['chunk_id']: c for c in chunks}
    registered = {(s['citation'], s['paper_id'], s['chunk_id']) for s in result.get('registered_sources', [])}
    rag = result.get('rag_context')
    if rag and rag.get('sources'):
        payloads = [rag]
    else:
        payloads = []
        for message in result.get('messages', []):
            if message.get('role') != 'tool':
                continue
            try:
                payload = json.loads(message.get('content', ''))
            except (ValueError, TypeError):
                continue
            if isinstance(payload, dict) and payload.get('evidence') and payload.get('sources'):
                payloads.append(payload)
    evidence = {}
    for payload in payloads:
        text = payload['evidence']
        blocks = list(re.finditer(r'(?m)^\[(\d+)\]\r?\nPaper ID:', text))
        if len(blocks) != len(payload['sources']):
            raise ValueError('Recorded evidence/source counts differ')
        for i, (match, source) in enumerate(zip(blocks, payload['sources'])):
            stop = blocks[i+1].start() if i+1 < len(blocks) else len(text)
            block = text[match.start():stop].strip()
            paper = re.search(r'(?m)^Paper ID: ([^\r\n]+)$', block)
            chunk = re.search(r'(?m)^Chunk ID: ([^\r\n]+)$', block)
            key = (source['citation'], source['paper_id'], source['chunk_id'])
            if (key not in registered or int(match[1]) != key[0] or not paper or not chunk
                    or paper[1] != key[1] or chunk[1] != key[2]):
                raise ValueError('Evidence identity differs from recorded registered source')
            if '\nContent:\n' not in block:
                if block.endswith('Evidence already provided in this turn.'):
                    continue
                raise ValueError('Recorded evidence has no source body')
            body = block.split('\nContent:\n', 1)[1].strip()
            original = canonical.get(key[2])
            if not original or original['paper_id'] != key[1] or body != original['text'].strip():
                raise ValueError('Provided source body is not the complete original chunk')
            evidence[key] = {**source, 'text': original['text']}
    return list(evidence.values())
