"""Selectable PDF character layer, adapted with permission; see notices."""


def page_layout(page):
    import pymupdf

    characters, pieces, offset = [], [], 0
    blocks = [b for b in page.get_text('rawdict')['blocks'] if b['type'] == 0]
    # Build text and offsets together: repeated paragraphs must not share offsets.
    for block in sorted(blocks, key=lambda b: (b['bbox'][1], b['bbox'][0])):
        for line in block['lines']:
            for span in line['spans']:
                for char in span['chars']:
                    box = pymupdf.Rect(char['bbox']) * page.rotation_matrix
                    characters.append({'offset': offset, 'text': char['c'], 'box': list(box)})
                    pieces.append(char['c'])
                    offset += len(char['c'].encode('utf-16-le'))//2  # Browser string indices.
            characters.append({'offset': offset, 'text': '\n', 'box': None})
            pieces.append('\n')
            offset += 1
    return {'page': page.number + 1, 'text': ''.join(pieces), 'width': page.rect.width,
            'height': page.rect.height, 'characters': characters}
