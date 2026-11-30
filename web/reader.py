"""Verified originals, bounded reading pages and exact citation locations."""

from src.storage.artifacts import StorageError
from web.pdf_reader import page_layout


class DocumentReader:
    def __init__(self, documents):
        self.documents = documents

    def pages(self, document_id, *, page=1, limit=4, index_id=None):
        if page < 1 or not 1 <= limit <= 8:
            raise ValueError('阅读页码或数量无效')
        raw, _, kind = self.documents.read_original(document_id)
        if kind == 'pdf':
            import pymupdf
            try:
                with pymupdf.open(stream=raw, filetype='pdf') as pdf:
                    if page > len(pdf):
                        raise ValueError('页码超出文档范围')
                    return {'pages': [page_layout(pdf[n]) for n in range(page-1, min(len(pdf), page-1+limit))],
                            'total_pages': len(pdf), 'page': page, 'file_type': kind}
            except pymupdf.FileDataError as exc:
                raise StorageError('pdf_unreadable', 'PDF 原文无法读取') from exc
        doc = self.documents.get_indexed_document(document_id, index_id) if index_id else self.documents.get_document(document_id)
        # Text groups are sections, never fabricated source page numbers.
        blocks = doc.blocks
        groups = [blocks[i:i+20] for i in range(0, len(blocks), 20)] or [()]
        if page > len(groups):
            raise ValueError('原文片段超出范围')
        return {'pages': [{'page': i+1, 'text': '\n\n'.join(b.text for b in groups[i]),
                           'block_ids': [b.block_id for b in groups[i]]}
                          for i in range(page-1, min(len(groups), page-1+limit))],
                'total_pages': len(groups), 'page': page, 'file_type': kind}

    def image(self, document_id, number):
        import pymupdf
        raw, _, kind = self.documents.read_original(document_id)
        if kind != 'pdf':
            raise ValueError('该文档没有 PDF 页面')
        with pymupdf.open(stream=raw, filetype='pdf') as pdf:
            if not 1 <= number <= len(pdf):
                raise ValueError('页码超出文档范围')
            return pdf[number-1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False).tobytes('png')

    def reference(self, source):
        """Return a location only when the persisted evidence really matches."""
        did = source['paper_id']
        metadata = source.get('source_metadata', {})
        raw, filename, kind = self.documents.read_original(did)
        index_id = source.get('persistent_index_id') or metadata.get('persistent_index_id')
        target = source.get('page_number') or 1
        if kind != 'pdf':
            doc = self.documents.get_indexed_document(did, index_id) if index_id else self.documents.get_document(did)
            spans = metadata.get('spans', [])
            wanted = {s.get('block_id') for s in spans}
            ordinal = next((i for i,b in enumerate(doc.blocks) if b.block_id in wanted), 0)
            target = ordinal//20+1
        result = self.pages(did, page=target, limit=1, index_id=index_id)
        text = result['pages'][0]['text']
        evidence = source.get('text', '').strip()
        start = text.find(evidence)
        locations = [{'page': target, 'start': start, 'end': start+len(evidence)}] if evidence and start >= 0 else []
        if not locations:
            # Paragraph boundaries can differ, but highlight only a literal shared line.
            for part in evidence.splitlines():
                part = part.strip()
                pos = text.find(part)
                if len(part) >= 24 and pos >= 0:
                    locations.append({'page': target, 'start': pos, 'end': pos+len(part)})
        for location in locations:
            # JavaScript slices strings by UTF-16 code units, including math symbols.
            location['start']=len(text[:location['start']].encode('utf-16-le'))//2
            location['end']=len(text[:location['end']].encode('utf-16-le'))//2
        return {'pages': [target], 'locations': locations, 'index_id': index_id,
                'filename': filename, 'has_original': True, 'format': kind}
