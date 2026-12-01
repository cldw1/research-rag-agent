"""API/reader/storage regressions use real SQLite and FAISS, no external models."""

import json
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

from src.storage.backup import create_backup, restore_backup
from src.storage.document_store import LocalDocumentStore
from web.app import create_app
from web.presentation import answer_html, usage_summary
from web.store import WorkspaceStore
from tests.chat_helpers import make_resources, tool_answer


HEADERS={'X-Research-Workspace':'workspace'}


def wait_for(client,jid):
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        result=client.get('/api/jobs/'+jid).json()
        if result['status'] not in ('queued','running'):return result
        time.sleep(.01)
    raise AssertionError('Offline fixture job timed out')


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    for name in ('DEEPSEEK_API_KEY','OPENAI_API_KEY','ANTHROPIC_API_KEY','GEMINI_API_KEY','DASHSCOPE_API_KEY'):
        monkeypatch.setenv(name,'')
    resources=make_resources(tmp_path/'library')
    loader=Mock(return_value=(resources.model,resources.counter,resources.profile))
    def provider(config,key):
        value=tool_answer(resources)
        value.config=replace(config,stream=False)
        value.close=Mock()
        return value
    app=create_app(resources.store.root,embedding_loader=loader,provider_factory=provider)
    with TestClient(app) as client:
        yield resources,app.state.workspace,client,loader
    resources.store.close()


def test_boot_does_not_load_models_and_renders_own_brand(workspace):
    r,w,c,loader=workspace
    response=c.get('/')
    assert response.status_code==200 and 'ScholarLens' in response.text
    assert '<title>ScholarLens · 论文工作台</title>' in response.text
    assert 'Content-Security-Policy' in response.headers
    assert c.get('/api/status').json()['indexed_count']==1
    assert c.get('/api/papers').json()[0]['filename']=='paper.md'
    assert c.get('/api/sessions').status_code==200
    loader.assert_not_called()


def test_fresh_workspace_does_not_import_documents_or_create_sessions(tmp_path):
    loader = Mock(side_effect=AssertionError('Startup must not load embeddings'))
    app = create_app(tmp_path / 'empty-workspace', embedding_loader=loader)
    with TestClient(app) as client:
        assert client.get('/api/status').json()['paper_count'] == 0
        assert client.get('/api/status').json()['indexed_count'] == 0
        assert client.get('/api/papers').json() == []
        assert client.get('/api/sessions').json() == []
        assert '<details class="scope-picker">' in client.get('/').text
        loader.assert_not_called()


def test_library_keeps_document_count_and_hides_index_controls(workspace):
    _, _, client, _ = workspace
    page = client.get('/').text
    library = page.split('<section id="library-view"', 1)[1].split('</section>', 1)[0]
    advanced = page.split('<dialog id="library-tools-dialog"', 1)[1].split('</dialog>', 1)[0]
    assert 'id="library-total"' in library
    assert 'id="open-library-tools"' in library
    assert 'id="prepare-selected"' in library
    assert 'id="library-stats"' not in page
    for control in ('rebuild', 'index-selected', 'search-form', 'parse-backend'):
        assert f'id="{control}"' not in library
        assert f'id="{control}"' in advanced
    assert client.get('/api/status').json()['paper_count'] == 1


def test_chat_has_context_menu_and_no_top_level_metrics(workspace):
    _, _, client, _ = workspace
    page = client.get('/').text
    assert 'id="session-metrics"' not in page
    assert 'id="session-context-menu"' in page
    assert 'id="context-delete-session"' in page
    assert 'id="context-export-session"' in page
    assert 'id="export-session"' not in page
    assert 'id="action-dialog"' in page
    script = client.get('/assets/app.js').text
    assert 'dialog.showModal()' in script
    assert "prompt(" not in script and "!confirm(" not in script
    assert "el('button','session-more')" in script
    assert '确认新建研究会话？' in script
    assert "el('details','turn-details')" in script
    assert "setTimeout(()=>notify(), 5000)" in script


def test_foreign_origin_and_missing_workspace_header_cannot_write(workspace):
    r,w,c,_=workspace
    payload={'document_ids':[r.document.document_id]}
    assert c.post('/api/sessions',json=payload).status_code==403
    assert c.post('/api/sessions',json=payload,headers={**HEADERS,'Origin':'https://unrelated.example'}).status_code==403
    assert c.get('/api/papers',headers={'Host':'unrelated.example'}).status_code==400
    assert c.post('/api/sessions',json=payload,headers=HEADERS).status_code==201


def test_key_stays_in_browser_scoped_memory_and_is_never_returned_or_saved(workspace):
    r,w,c,_=workspace
    credential='fixture-memory-only-credential'
    response=c.post('/api/settings',headers=HEADERS,json={'api_key':credential,'stream':False})
    assert response.status_code==200 and response.json()['api_key_ready']
    assert credential not in response.text
    for path in ['/api/settings','/api/status','/api/papers','/api/sessions']:
        assert credential not in c.get(path).text
    assert all(credential.encode() not in p.read_bytes() for p in w.root.glob('*.sqlite*') if p.is_file())
    other=TestClient(c.app)
    try:assert not other.get('/api/settings').json()['api_key_ready']
    finally:other.close()
    assert c.post('/api/settings',headers=HEADERS,json={'clear_key':True}).json()['api_key_ready'] is False


def test_import_metadata_original_and_soft_delete_restore(workspace):
    r,w,c,loader=workspace
    text=b'# Reading notes\n\nAn experiment uses a control group.'
    response=c.post('/api/papers',headers=HEADERS,files={'file':('notes.md',text,'text/markdown')})
    assert response.status_code==202
    job=wait_for(c,response.json()['id']);assert job['status']=='completed'
    did=job['result']['document_id']
    assert c.get(f'/api/papers/{did}/original').content==text
    response=c.patch(f'/api/papers/{did}/metadata',headers=HEADERS,json={'title':'中文研究笔记','tags':['RAG','Agent','RAG']})
    assert response.status_code==200 and response.json()['tags']==['RAG','Agent']
    assert c.get(f'/api/papers/{did}/reader').json()['pages'][0]['text'].startswith('Reading notes')
    assert c.post('/api/library/batch',headers=HEADERS,json={'action':'delete','document_ids':[did]}).json()['updated']==1
    assert did not in {p['id'] for p in c.get('/api/papers').json()}
    assert c.get(f'/api/papers/{did}/original').status_code==404
    assert did in {p['id'] for p in c.get('/api/papers?deleted=1').json()}
    c.post('/api/library/batch',headers=HEADERS,json={'action':'restore','document_ids':[did]})
    assert c.get(f'/api/papers/{did}/original').content==text
    assert next(p for p in c.get('/api/papers').json() if p['id']==did)['title']=='中文研究笔记'
    loader.assert_not_called()


def test_scope_search_cache_and_index_rebuild_do_not_mix_versions(workspace):
    r,w,c,loader=workspace
    payload={'document_ids':[r.document.document_id],'query':'momentum','method':'hybrid'}
    before=c.post('/api/search',headers=HEADERS,json=payload)
    assert before.status_code==200 and before.json()['results']
    first=next(iter(w.cache.values()))
    assert c.post('/api/search',headers=HEADERS,json=payload).json()==before.json()
    assert next(iter(w.cache.values())) is first
    assert loader.call_count==1
    r.store.build_index(r.document.document_id,r.model,r.profile,r.counter,force=True)
    assert c.post('/api/search',headers=HEADERS,json=payload).status_code==200
    assert len(w.cache)==2
    r.store.delete_document(r.document.document_id)
    assert c.post('/api/search',headers=HEADERS,json=payload).status_code==404


def test_saved_history_from_streamlit_is_available_and_citation_reader_is_scoped(workspace):
    from src.chat_service import ResearchChatService
    r,w,c,loader=workspace
    cid=r.conversations.create(r.document.document_id,r.config)
    ResearchChatService(r.conversations).ask(cid,'What is momentum?',tool_answer(r),r.retriever,'existing')
    data=c.get('/api/sessions/'+cid).json()
    assert data['turns'][0]['status']=='completed'
    assert 'data-reference="1"' in data['turns'][0]['result']['answer_html']
    ref=c.get(f'/api/sessions/{cid}/references/1')
    assert ref.status_code==200 and ref.json()['locations']
    assert c.get(f'/api/sessions/{cid}/references/999').status_code==404
    assert 'paper.md' in c.get(f'/api/sessions/{cid}/export').text
    loader.assert_not_called()


def test_background_chat_uses_existing_agent_and_keeps_history_on_regeneration(workspace):
    r,w,c,loader=workspace
    c.post('/api/settings',headers=HEADERS,json={'stream':False})
    cid=c.post('/api/sessions',headers=HEADERS,json={'document_ids':[r.document.document_id]}).json()['id']
    for question in ['Explain momentum','Explain momentum']:
        response=c.post(f'/api/sessions/{cid}/messages',headers=HEADERS,json={'question':question})
        assert response.status_code==202
        result=wait_for(c,response.json()['id'])
        assert result['status']=='completed',result
    turns=c.get('/api/sessions/'+cid).json()['turns']
    assert len(turns)==2 and all(t['status']=='completed' for t in turns)
    assert all(t['result']['references'][0]['number']==1 for t in turns)
    assert c.get(f'/api/sessions/{cid}/references/1').status_code==200
    assert loader.call_count==1


def test_auto_route_clarifies_missing_documents_without_loading_retrieval(workspace):
    r,w,c,loader=workspace
    c.post('/api/settings',headers=HEADERS,json={'stream':False,'agent_mode':'auto'})
    cid=c.post('/api/sessions',headers=HEADERS,json={'document_ids':[r.document.document_id]}).json()['id']
    response=c.post(f'/api/sessions/{cid}/messages',headers=HEADERS,json={'question':'比较两篇论文'})
    assert response.status_code==202
    assert wait_for(c,response.json()['id'])['status']=='completed'
    result=c.get('/api/sessions/'+cid).json()['turns'][-1]['result']
    assert result['usage']['call_count']==0
    assert result['references']==[]
    assert result['trace']['stages'][0]['name']=='意图识别与任务路由'
    loader.assert_not_called()


def test_change_session_documents_preserves_turns_and_old_citations(workspace):
    from src.chat_service import ResearchChatService
    from src.llm.provider import Completion, ToolCall
    from tests.chat_helpers import FakeProvider
    from src.ingestion.structured_chunker import ChunkConfig
    import json
    r,w,c,_=workspace
    first_id=r.document.document_id
    second=r.store.ingest(b'# Methods\n\nControl group measures experiment accuracy.', 'second.md').document
    r.store.build_index(second.document_id,r.model,r.profile,r.counter,ChunkConfig(strategy='structure'))
    second_id=second.document_id
    service=ResearchChatService(r.conversations)
    cid=r.conversations.create(first_id,r.config)
    service.ask(cid,'Explain momentum.',tool_answer(r),r.retriever,'first')
    original=r.conversations.history(cid)
    original_ref=c.get(f'/api/sessions/{cid}/references/1').json()
    response=c.patch(f'/api/sessions/{cid}/documents',headers=HEADERS,json={'document_ids':[first_id,second_id]})
    assert response.status_code==200 and response.json()['id']==cid
    assert len(response.json()['documents'])==2
    assert r.conversations.history(cid)==original
    retriever=r.store.load_scoped_retriever([first_id,second_id],r.model,r.profile)
    # Retrieve both scopes, then identify the actual newly allocated reference.
    model=FakeProvider(r.config,[Completion(tool_calls=(ToolCall('compare','search_research_paper',json.dumps({'paper_id':retriever.paper_id,'question':'momentum experiment'})),)),Completion('Comparison [1].')])
    result=service.ask(cid,'Compare methods.',model,retriever,'compare')
    assert set(result['evidence_document_ids'])=={first_id,second_id}
    comparison_sources=r.conversations.sources(cid)
    second_number=next(s['citation'] for s in comparison_sources if s['paper_id']==second_id)
    assert second_number>1
    response=c.patch(f'/api/sessions/{cid}/documents',headers=HEADERS,json={'document_ids':[second_id]})
    assert response.status_code==200
    assert r.conversations.history(cid)[0]==original[0]
    assert c.get(f'/api/sessions/{cid}/references/1').json()==original_ref
    single=r.store.load_retriever(second_id,r.model,r.profile)
    model=FakeProvider(r.config,[Completion(tool_calls=(ToolCall('second','search_research_paper',json.dumps({'paper_id':second_id,'question':'experiment'})),)),Completion(f'Control group [{second_number}]. Historical reference [1].')])
    result=service.ask(cid,'Explain experiment.',model,single,'second')
    assert result['invalid_citations']==[1]
    assert [s['citation'] for s in result['cited_sources']]==[second_number]
    assert len(r.conversations.history(cid))==3
    assert r.conversations.sources(cid)[:len(comparison_sources)]==comparison_sources
    assert all(s['paper_id']==second_id for s in r.conversations.sources(cid)[len(comparison_sources):])
    assert [ref['number'] for ref in c.get(f'/api/sessions/{cid}').json()['turns'][-1]['result']['references']]==[second_number]
    assert c.get(f'/api/sessions/{cid}/references/1').json()==original_ref
    assert c.get(f'/api/sessions/{cid}/export').status_code==200
    assert len(c.get('/api/sessions').json())==1


def test_change_session_documents_rejects_pending_turn_and_invalid_selection(workspace):
    r,w,c,_=workspace
    did=r.document.document_id
    cid=r.conversations.create(did,r.config)
    path=f'/api/sessions/{cid}/documents'
    assert c.patch(path,headers=HEADERS,json={'document_ids':[]}).status_code==409
    turn,_=r.conversations.begin(cid,'question',r.config,'running')
    assert c.patch(path,headers=HEADERS,json={'document_ids':[did]}).status_code==409
    r.conversations.cancel(cid,turn)
    assert c.patch(path,headers=HEADERS,json={'document_ids':[did]}).status_code==200


def test_backups_include_annotations_and_recover_only_pending_web_jobs(workspace,tmp_path):
    r,w,c,_=workspace
    w.store.set_metadata(r.document.document_id,'A saved title',['RAG'])
    jid=w.store.add('index',{'document_ids':[r.document.document_id]})
    target=tmp_path/'backup'
    manifest=create_backup(w.documents,target)
    assert 'workspace.sqlite3' in manifest['files']
    restored=restore_backup(target,tmp_path/'restored')
    recovered=WorkspaceStore(restored)
    assert recovered.metadata()[r.document.document_id]['title']=='A saved title'
    assert recovered.get(jid)['status']=='error'
    store=LocalDocumentStore(restored)
    try:assert store.active_index_info(r.document.document_id)['index_id']
    finally:store.close()


def test_markdown_cannot_execute_html_or_fetch_remote_images_and_links_grouped_cites():
    html=answer_html('<script>bad()</script>\n\n![x](https://example.org/track)\n\nClaim [1, 2]. `literal [1]`',[{'number':1},{'number':2}])
    assert '<script>' not in html and '<img' not in html
    assert html.count('data-reference=')==2
    assert '<code>literal [1]</code>' in html
    usage=usage_summary({'request_usage':[{}],'model_calls':1})
    assert usage['total_tokens'] is None and usage['reported_calls']==0


def test_reader_returns_real_pdf_pages_and_bounds_requests(workspace):
    import pymupdf
    r,w,c,loader=workspace
    pdf=pymupdf.open()
    for text in ['Repeated paragraph on first page','Repeated paragraph on second page']:
        page=pdf.new_page();page.insert_text((50,70),text)
    raw=pdf.tobytes();pdf.close()
    did=w.documents.ingest(raw,'source.pdf').document.document_id
    data=c.get(f'/api/papers/{did}/reader?page=2&limit=1').json()
    assert data['total_pages']==2 and data['pages'][0]['page']==2
    assert 'second page' in data['pages'][0]['text']
    assert data['pages'][0]['characters']
    assert c.get(f'/api/papers/{did}/pages/2.png').content.startswith(b'\x89PNG')
    assert c.get(f'/api/papers/{did}/reader?page=3').status_code==422
    assert c.get(f'/api/papers/{did}/reader?limit=999').status_code==422
    loader.assert_not_called()


@pytest.mark.parametrize('query,value,valid',[
    ('What is LoRA rank 8?',None,True),('LoRA 的 rank 8 是什么？','What is LoRA rank 8?',True),
    ('LoRA 的 rank 8 是什么？','What is LoRA rank 16?',False),('LoRA 的方法？','What is BERT?',False),
    ('中文问题',None,False)])
def test_english_lexical_query_preserves_names_and_numbers(query,value,valid):
    from src.retrieval.lexical_query import english_sparse_query
    if valid:assert english_sparse_query(query,value)==(query if value is None else value)
    else:
        with pytest.raises(ValueError):english_sparse_query(query,value)


def test_invalid_document_batch_does_not_remove_valid_members(workspace):
    r,w,c,_=workspace
    response=c.post('/api/library/batch',headers=HEADERS,json={'action':'delete','document_ids':[r.document.document_id,'missing']})
    assert response.status_code==404
    assert r.store.list_documents()[0]['document_id']==r.document.document_id


def test_second_workspace_cannot_recover_jobs_of_a_running_server(workspace):
    from src.storage.artifacts import StorageError
    r,w,c,_=workspace
    jid=w.store.add('index',{'document_ids':[r.document.document_id]})
    with pytest.raises(StorageError,match='已有网页服务'):
        create_app(w.root)
    assert w.store.get(jid)['status']=='queued'


def test_citation_offsets_use_browser_utf16_indices_after_math_symbols(workspace):
    r,w,c,_=workspace
    document=w.documents.ingest('𝒙\n\nA literal statement supported by the document.'.encode(),'symbols.md').document
    source={'paper_id':document.document_id,'text':'A literal statement supported by the document.','source_metadata':{}}
    result=w.reader.reference(source)
    text=w.reader.pages(document.document_id)['pages'][0]['text']
    location=result['locations'][0]
    encoded=text.encode('utf-16-le')
    assert encoded[location['start']*2:location['end']*2].decode('utf-16-le')==source['text']


def test_external_streamlit_generation_does_not_expose_a_nonexistent_web_job(workspace):
    r,w,c,_=workspace
    cid=r.conversations.create(r.document.document_id,r.config)
    r.conversations.begin(cid,'An existing Streamlit request',r.config,'streamlit-request')
    turn=c.get('/api/sessions/'+cid).json()['turns'][0]
    assert turn['status']=='running' and turn['external'] is True


def test_batch_index_reports_individual_failure_and_keeps_the_other_index(workspace):
    from src.storage.artifacts import StorageError
    r,w,c,_=workspace
    second=w.documents.ingest(b'# Another paper\n\nA control experiment.','second.md').document
    original=w.documents.build_index
    def build(did,*args,**kwargs):
        if did==second.document_id:raise StorageError('fixture_index_failure','该文件索引未完成')
        return original(did,*args,**kwargs)
    w.documents.build_index=build
    response=c.post('/api/library/index',headers=HEADERS,json={
        'document_ids':[r.document.document_id,second.document_id],'chunk_config':{'strategy':'structure'}})
    assert response.status_code==202
    result=wait_for(c,response.json()['id'])
    assert result['status']=='error'
    records=result['result']['records']
    assert records[0]['status']=='completed' and records[0]['filename']=='paper.md'
    assert records[1]['code']=='fixture_index_failure' and records[1]['message']=='该文件索引未完成'
    assert w.documents.active_index_info(r.document.document_id)['index_id']
