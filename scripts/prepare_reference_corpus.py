"""Acquire pinned public test data and exact publisher PDFs; no model calls."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.multi_agent import read, write


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root, workers=3, *, download=True):
    import httpx
    manifest = read(ROOT/'benchmarks/reference_protocol/upstream_manifest.json')
    for name, digest in manifest['files'].items():
        path = root/name
        if not path.exists():
            if not download:
                raise ValueError('Missing reference file: '+name)
            repository = manifest['repository'].removeprefix('https://github.com/')
            url = 'https://raw.githubusercontent.com/'+repository+'/'+manifest['commit']+'/'+name
            response = httpx.get(url, timeout=45, follow_redirects=False)
            response.raise_for_status()
            # GitHub original files and connector exports may differ only in terminal newline.
            raw = response.text.rstrip('\n').encode('utf-8')+b'\n'
            if sha(raw) != digest:
                raise ValueError('Pinned reference hash mismatch: '+name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        if sha(path.read_bytes()) != digest:
            raise ValueError('Reference file changed: '+name)
    # Import only the already hash-checked, pinned upstream extraction/chunking utilities.
    sys.path.insert(0, str(root.resolve()))
    from corpus.pdf_text import extract_text_from_pdf
    from retrieval.chunking import build_chunks_for_paper, write_chunks
    papers = [json.loads(s) for s in (root/'corpus/papers_meta.jsonl').read_text(encoding='utf-8').splitlines() if s]

    def acquire(paper):
        pid = paper['paper_id']
        path = root/'corpus/papers/pdf'/(pid+'.pdf')
        if not path.exists():
            if not download:
                raise ValueError('Missing publisher PDF: '+pid)
            with httpx.Client(timeout=httpx.Timeout(180, connect=20), follow_redirects=True) as client:
                response = client.get(paper['pdf_url'])
                response.raise_for_status()
            if not response.content.startswith(b'%PDF') or sha(response.content) != paper['pdf_sha256']:
                raise ValueError('Publisher PDF differs from pinned reference: '+pid)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.part')
            temp.write_bytes(response.content)
            temp.replace(path)
        if sha(path.read_bytes()) != paper['pdf_sha256']:
            raise ValueError('Publisher PDF hash mismatch: '+pid)
        text = extract_text_from_pdf(path)
        actual_text_sha=sha(text.encode())
        chunks = build_chunks_for_paper(paper, text, min_chunk_chars=40)
        print(pid+': '+str(len(chunks))+' verified full-text chunks', flush=True)
        return chunks, {'paper_id':pid,'pdf_sha256':paper['pdf_sha256'],
                        'text_sha256_actual':actual_text_sha,'text_sha256_reference':paper['text_sha256'],
                        'text_matches_reference':actual_text_sha==paper['text_sha256']}

    errors, chunks, extraction = [], [], []
    def attempt(paper):
        try:
            values, identity = acquire(paper)
            return values, identity, None
        except Exception as exc:
            # Provider/download URLs have no credentials; avoid response body and proxy details.
            return [], None, {'paper_id':paper['paper_id'],'error_type':type(exc).__name__,
                        'reason':str(exc) if isinstance(exc,ValueError) else 'Public corpus acquisition failed'}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for values, identity, error in pool.map(attempt, papers):
            chunks.extend(values)
            if identity:
                extraction.append(identity)
            if error:
                errors.append(error)
    report = {'status':'blocked' if errors else 'ready','papers':len(papers)-len(errors),
              'expected_papers':len(papers),'chunks':len(chunks),'errors':errors,
              'reference_commit':manifest['commit'],'extraction':extraction,
              'corpus_policy':'Exact publisher PDF bytes and all gold chunk IDs/quotes are required. '
                'Non-gold extraction differences are recorded; this is a rebuilt local corpus, not a bit-identical upstream index.'}
    if not errors:
        from src.evaluation.reference_protocol import validate_datasets
        report['datasets'] = validate_datasets(root, chunks)
        write_chunks(chunks, root/'corpus/chunks.jsonl')
        report['chunks_sha256'] = sha((root/'corpus/chunks.jsonl').read_bytes())
    write(root/'corpus/acquisition_report.json', report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'data/reference_protocol/upstream')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=4:
        parser.error('workers must be 1..4')
    report=prepare(args.root,args.workers,download=not args.offline)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['status']=='ready' else 2


if __name__=='__main__':
    raise SystemExit(main())
