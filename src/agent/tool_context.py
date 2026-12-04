"""Compact model views without removing evidence or tool-call/result pairs.

Full source provenance stays in the application transcript and citation registry.
Only duplicate machine-location/version fields are omitted from model input.
"""

import json
from copy import deepcopy

from src.agent.document_tools import DOCUMENT_EVIDENCE_TOOLS


PROJECTION_VERSION = 'tool-provenance-view-v1'
STORED_SOURCE_FIELDS = frozenset({'source_metadata','document_version','index_version',
                                 'persistent_index_id','section_path'})


def compact_tool_messages(messages):
    projected = deepcopy(messages)
    removed = 0
    for message in projected:
        if message.get('role') != 'tool' or not isinstance(message.get('content'),str):
            continue
        original = message['content']
        try:
            payload = json.loads(original)
        except (ValueError,TypeError):
            continue
        if (not isinstance(payload,dict) or payload.get('tool_name') not in DOCUMENT_EVIDENCE_TOOLS.union({'search_research_paper'})
                or not isinstance(payload.get('sources'),list)
                or any(not isinstance(s,dict) for s in payload['sources'])):
            continue
        if not any(STORED_SOURCE_FIELDS.intersection(s) for s in payload['sources']):
            continue
        payload['sources'] = [{k:v for k,v in source.items() if k not in STORED_SOURCE_FIELDS}
                              for source in payload['sources']]
        content = json.dumps(payload,ensure_ascii=False,separators=(',',':'))
        saved = len(original.encode('utf-8'))-len(content.encode('utf-8'))
        if saved > 0:
            message['content'] = content
            removed += saved
    return projected, removed
