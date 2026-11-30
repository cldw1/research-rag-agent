"""Large scopes and long PDFs keep bounded evidence, accurate sources and versions."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import pymupdf
from starlette.testclient import TestClient

from src.agent.paper_outline_tool import PaperOutlineTool
from src.agent.research_agent import ResearchAgent
from src.chat_service import ResearchChatService
from src.ingestion.parsers import ParseOptions, UnifiedDocumentParser
from src.llm.provider import Completion, ToolCall
from src.storage.conversations import ConversationStore
from src.storage.document_store import LocalDocumentStore
from tests.chat_helpers import FakeProvider, make_resources
from web.app import create_app

HEADERS={'X-Research-Workspace':'workspace'}


def add_papers(resources,count):
    ids=[resources.document.document_id]
    for n in range(count-1):
        extra=' The unique subject is quantum topology.' if n==count-2 else ''
        doc=resources.store.ingest(f'# Methods\n\nPaper {n} describes a distinct experiment.{extra}'.encode(),f'paper-{n}.md').document
        resources.store.build_index(doc.document_id,resources.model,resources.profile,resources.counter)
        ids.append(doc.document_id)
    return ids


def test_more_than_five_papers_and_all_library_api_keep_a_frozen_scope(tmp_path):
    r=make_resources(tmp_path/'library');ids=add_papers(r,8)
    try:
        app=create_app(r.store.root,embedding_loader=lambda:(r.model,r.counter,r.profile))
        with TestClient(app) as client:
            for body in [{'document_ids':ids},{'all_documents':True}]:
                response=client.post('/api/sessions',json=body,headers=HEADERS)
                assert response.status_code==201,response.text
                assert {d['document_id'] for d in response.json()['documents']}==set(ids)
            cid=response.json()['id']
            old=r.conversations.details(cid)['documents']
            doc=r.store.ingest(b'# Newly added\n\nA later addition.','later.md').document
            r.store.build_index(doc.document_id,r.model,r.profile,r.counter)
            assert client.get('/api/sessions/'+cid).json()['documents']==old
            result=client.post('/api/search',headers=HEADERS,json={'document_ids':ids,'query':'quantum topology','method':'bm25','top_k':1})
            assert result.status_code==200 and result.json()['results'][0]['document_id']==ids[-1]
    finally:r.store.close()


def test_large_scope_shards_vectors_and_ranks_relevant_later_papers_first(tmp_path):
    r=make_resources(tmp_path/'library');ids=add_papers(r,9)
    try:
        retriever=r.store.load_scoped_retriever(ids,r.model,r.profile)
        assert retriever.sharded and retriever.index is None and retriever.vectors is None
        r.model.encode=Mock(wraps=r.model.encode)
        rows=retriever.search('quantum topology',retriever.paper_id,top_k=3,method='bm25')
        assert rows[0]['paper_id']==ids[-1]
        # BM25 should return only actual lexical matches; unrelated papers
        # must not gain rank credit just to fill the result limit.
        assert len(rows)==1 and rows[0]['selection']=='global_relevance'
        r.model.encode.assert_not_called()
        retriever.search('quantum topology',retriever.paper_id,top_k=3)
        assert r.model.encode.call_count==1
        r.store.delete_document(ids[-1])
        with pytest.raises(ValueError):retriever.search('quantum topology',retriever.paper_id)
    finally:r.store.close()


def test_sixty_papers_have_no_business_count_cap_or_unbounded_prompt_catalog(tmp_path):
    import json
    r=make_resources(tmp_path/'library');ids=add_papers(r,60)
    try:
        retriever=r.store.load_scoped_retriever(ids,r.model,r.profile)
        cid=r.conversations.create(ids,r.config)
        assert len(r.conversations.details(cid)['documents'])==60
        agent=ResearchAgent(FakeProvider(r.config,[]),retriever)
        assert len(agent.system)<2400 and 'contains 60 documents' in agent.system
        outline=PaperOutlineTool(retriever).run(retriever.paper_id)
        assert outline['document_count']==60 and len(outline['documents'])==20 and outline['outline_truncated']
        payload=agent._execute(ToolCall('search','search_research_paper',json.dumps({'paper_id':retriever.paper_id,'question':'quantum topology'})),set())
        assert payload['scope_document_count']==60
        assert 'selected_document_ids' not in payload and 'selected_documents' not in payload
        assert len(payload['sources'])<=10 and len(payload['evidence'])<=7400
        assert all(source['paper_id'] in ids for source in payload['sources'])
        assert len(r.store.list_documents())==60
        model=FakeProvider(r.config,[Completion(tool_calls=(ToolCall('large-search','search_research_paper',
            json.dumps({'paper_id':retriever.paper_id,'question':'quantum topology'})),)),Completion('A sourced finding [1].')])
        result=ResearchChatService(r.conversations).ask(cid,'Find relevant evidence',model,retriever,'large-scope')
        assert result['cited_numbers']==[1] and not result['invalid_citations']
        assert all(c['input_estimate']<=c['input_budget'] for c in result['context_selections'])
        assert r.conversations.history(cid)[0]['status']=='completed'
        app=create_app(r.store.root,embedding_loader=lambda:(r.model,r.counter,r.profile))
        with TestClient(app) as client:
            response=client.post('/api/sessions',headers=HEADERS,json={'all_documents':True})
            assert response.status_code==201 and len(response.json()['documents'])==60
    finally:r.store.close()


def test_pdf_page_limit_is_explicit_and_zero_disables_only_the_page_limit():
    pdf=pymupdf.open()
    for n in range(3):pdf.new_page().insert_text((40,70),f'Actual page {n+1} contains enough selectable paper text.')
    raw=pdf.tobytes();pdf.close()
    from src.ingestion.document import DocumentParseError
    with pytest.raises(DocumentParseError,match='共 3 页.*2 页'):
        UnifiedDocumentParser(ParseOptions(max_pages=2)).parse(raw,'three.pdf')
    doc=UnifiedDocumentParser(ParseOptions(max_pages=0)).parse(raw,'three.pdf')
    assert doc.page_count==3 and {b.location.page_number for b in doc.blocks}=={1,2,3}
    with pytest.raises(ValueError):ParseOptions(max_pages=-1)
