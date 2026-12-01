from dataclasses import replace
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

from src.embedding import MODEL_NAME, MULTILINGUAL_MODEL
from src.retrieval import profiles
from src.retrieval.profiles import PRESETS, resolve_device
from src.storage.document_store import LocalDocumentStore
from src.ingestion.structured_chunker import ChunkConfig
from tests.chat_helpers import make_resources
from web.app import create_app
from tests.test_web_workspace import HEADERS, wait_for


def test_device_selection_and_quality_profile(monkeypatch):
    monkeypatch.setattr(profiles,'device_status',lambda:{'cuda_available':False,'cuda_name':None})
    assert resolve_device('auto')=='cpu'
    with pytest.raises(ValueError):resolve_device('cuda')
    monkeypatch.setattr(profiles,'device_status',lambda:{'cuda_available':True,'cuda_name':'fixture'})
    assert resolve_device('auto')=='cuda'
    assert resolve_device('cpu')=='cpu'
    policy=PRESETS['quality'].rerank_policy('cuda')
    assert policy.enabled and policy.device=='cuda' and policy.candidate_k==40
    assert policy.model_name=='BAAI/bge-reranker-base'


def test_switch_model_requires_rebuild_preserves_original_and_persists(tmp_path,monkeypatch):
    r=make_resources(tmp_path/'catalog')
    did=r.document.document_id
    small=replace(r.profile,model_name=MODEL_NAME)
    large=replace(r.profile,model_name=MULTILINGUAL_MODEL)
    config=ChunkConfig(strategy='structure')
    old=r.store.build_index(did,r.model,small,r.counter,config).index_id
    r.store.close()
    loader=Mock(side_effect=lambda **kw:(r.model,r.counter,large if kw['model_name']==MULTILINGUAL_MODEL else small))
    monkeypatch.setattr('src.embedding.load_embedding_resources',loader)
    monkeypatch.delenv('RAG_EMBEDDING_MODEL',raising=False)
    with TestClient(create_app(r.store.root)) as c:
        settings=c.get('/api/settings').json()
        assert settings['retrieval']['embedding_model']==MODEL_NAME
        assert c.get('/api/papers').json()[0]['index_compatible']
        result=c.post('/api/settings',headers=HEADERS,json={'retrieval':{**PRESETS['quality'].to_dict(),'device':'cpu'}})
        assert result.status_code==200 and result.json()['indexes_needing_rebuild']==1
        loader.assert_not_called()
        paper=c.get('/api/papers').json()[0]
        assert paper['index_id']==old and paper['indexed'] and not paper['index_compatible']
        assert c.post('/api/sessions',headers=HEADERS,json={'document_ids':[did]}).status_code==409
        assert c.post('/api/search',headers=HEADERS,json={'document_ids':[did],'query':'momentum'}).status_code==409
        job=c.post('/api/library/index',headers=HEADERS,json={'chunk_config':{'strategy':'structure'}})
        assert job.status_code==202
        assert wait_for(c,job.json()['id'])['status']=='completed'
        paper=c.get('/api/papers').json()[0]
        assert paper['index_compatible'] and paper['index_id']!=old and paper['embedding_model']==MULTILINGUAL_MODEL
        assert c.get('/api/papers/'+did+'/original').status_code==200
        assert c.post('/api/sessions',headers=HEADERS,json={'document_ids':[did]}).status_code==201
    with TestClient(create_app(r.store.root)) as c:
        assert c.get('/api/settings').json()['retrieval']['embedding_model']==MULTILINGUAL_MODEL
        assert c.get('/api/papers').json()[0]['index_compatible']


def test_new_workspace_quality_default_without_loading_models(tmp_path,monkeypatch):
    monkeypatch.delenv('RAG_EMBEDDING_MODEL',raising=False)
    loader=Mock(side_effect=AssertionError('startup must not load model weights'))
    monkeypatch.setattr('src.embedding.load_embedding_resources',loader)
    with TestClient(create_app(tmp_path/'empty')) as c:
        assert c.get('/api/settings').json()['retrieval']==PRESETS['quality'].to_dict()
        assert c.get('/api/status').json()['paper_count']==0
        loader.assert_not_called()
