import json

import pytest

from scripts.review_reference_evidence import actual_evidence


def payload(source,text):
    return {'sources':[source], 'evidence':
            f"[{source['citation']}]\nPaper ID: {source['paper_id']}\nTitle: Test\n"
            f"Chunk ID: {source['chunk_id']}\nContent:\n{text}"}


def tool(value):
    return {'role':'tool','content':json.dumps(value)}


def test_tool_call_evidence_is_recovered_when_rag_context_is_none():
    source={'citation':1,'paper_id':'paper','chunk_id':'paper:0'}
    chunks=[{'paper_id':'paper','chunk_id':'paper:0','text':'Original qualification: at most 12 tasks.'}]
    result={'rag_context':None,'registered_sources':[source],
            'messages':[tool(payload(source,chunks[0]['text']))]}
    assert actual_evidence(result,chunks)==[{**source,'text':chunks[0]['text']}]


def test_assistant_text_and_gold_cannot_supply_missing_tool_evidence():
    source={'citation':1,'paper_id':'paper','chunk_id':'paper:0'}
    chunks=[{'paper_id':'paper','chunk_id':'paper:0','text':'Original source.'}]
    result={'registered_sources':[source],
            'messages':[{'role':'assistant','content':json.dumps(payload(source,'Original source.'))}]}
    assert actual_evidence(result,chunks)==[]


def test_clipped_tool_text_is_not_silently_expanded_from_canonical_gold():
    source={'citation':1,'paper_id':'paper','chunk_id':'paper:0'}
    chunks=[{'paper_id':'paper','chunk_id':'paper:0','text':'Improved accuracy, but only in the small setting.'}]
    result={'registered_sources':[source], 'messages':[tool(payload(source,'Improved accuracy'))]}
    with pytest.raises(ValueError,match='complete original chunk'):
        actual_evidence(result,chunks)


def test_multi_agent_merge_budget_excludes_other_worker_sources():
    a={'citation':1,'paper_id':'a','chunk_id':'a:0'}
    b={'citation':2,'paper_id':'b','chunk_id':'b:0'}
    chunks=[{'paper_id':'a','chunk_id':'a:0','text':'Final evidence.'},
            {'paper_id':'b','chunk_id':'b:0','text':'Worker-only evidence.'}]
    result={'registered_sources':[a,b],'rag_context':payload(a,chunks[0]['text']),
            'messages':[tool(payload(b,chunks[1]['text']))]}
    assert actual_evidence(result,chunks)==[{**a,'text':'Final evidence.'}]


def test_duplicate_source_placeholder_does_not_create_extra_evidence():
    source={'citation':1,'paper_id':'paper','chunk_id':'paper:0'}
    chunks=[{'paper_id':'paper','chunk_id':'paper:0','text':'Original source.'}]
    placeholder={'sources':[source], 'evidence':
        '[1]\nPaper ID: paper\nChunk ID: paper:0\nEvidence already provided in this turn.'}
    result={'registered_sources':[source],
            'messages':[tool(payload(source,'Original source.')),tool(placeholder)]}
    assert actual_evidence(result,chunks)==[{**source,'text':'Original source.'}]


def test_evidence_must_match_registered_citation_and_paper_identity():
    source={'citation':1,'paper_id':'paper','chunk_id':'paper:0'}
    chunks=[{'paper_id':'paper','chunk_id':'paper:0','text':'Original source.'}]
    result={'registered_sources':[], 'messages':[tool(payload(source,'Original source.'))]}
    with pytest.raises(ValueError,match='registered source'):
        actual_evidence(result,chunks)
