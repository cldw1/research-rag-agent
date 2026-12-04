"""Phase-one read-only tools: scoped dispatch, evidence registration, no live model."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent.research_agent import ResearchAgent
from src.agent.document_tools import DocumentTools
from src.chat_service import ResearchChatService
from src.llm.provider import Completion, ModelError, ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider, FixtureEmbedding, make_resources


class IndexedFixture:
    paper_id = 'paper'
    allowed_paper_ids = {'paper'}
    document_ids = ('paper',)
    index_id = 'index'
    model = FixtureEmbedding()
    document = SimpleNamespace(title='Methods note', filename='methods.pdf', author='Researcher',
                               file_type='pdf', page_count=3, status='ready')

    def __init__(self):
        self.chunks = [
            self.chunk('a', 'Introduction', 'experiment control', 1),
            self.chunk('b', 'Methods', 'momentum position update', 2),
            self.chunk('c', 'Methods', 'experiment measurement', 2),
            self.chunk('d', 'Results', 'momentum conclusion', 3),
        ]
        self.vectors = self.model.encode([c['text'] for c in self.chunks])

    def chunk(self, cid, section, text, page):
        return {'paper_id': self.paper_id, 'chunk_id': cid, 'title': self.document.title,
                'section_name': section, 'section_path': [section], 'page_number': page,
                'section_index': page-1, 'text': text}

    def get_paper_data(self, paper_id):
        assert paper_id == self.paper_id
        return {'chunks': self.chunks, 'vectors': self.vectors}

    def search(self, *args, **kwargs):
        raise AssertionError('Section-specific search must not perform global retrieval')


def test_profiles_sections_pages_neighbors_and_local_hybrid():
    r = IndexedFixture()
    tools = DocumentTools(r, max_chars=4500, known_sources=lambda: [{'paper_id':'paper','chunk_id':'b'}])
    profile = tools.get_document_profile('paper')
    assert profile['page_count'] == 3 and profile['author'] == 'Researcher' and profile['metadata_only']
    section = tools.read_section('paper', 'Methods')
    assert [s['chunk_id'] for s in section['sources']] == ['b', 'c']
    pages = tools.read_pages('paper', 2, 2)
    assert [s['chunk_id'] for s in pages['sources']] == ['b', 'c']
    nearby = tools.expand_context('paper', 'b', 1, 1)
    assert [s['chunk_id'] for s in nearby['sources']] == ['b', 'a', 'c']
    hits = tools.search_in_section('paper', 'Methods', 'momentum')
    assert hits['method'] == 'section_hybrid_rrf'
    assert [s['chunk_id'] for s in hits['sources']] == ['b', 'c']
    assert all(s['persistent_index_id'] == 'index' for s in nearby['sources'])


@pytest.mark.parametrize('method,args,code', [
    ('read_section', ('paper', 'Unknown'), 'section_not_found'),
    ('read_pages', ('paper', 2, 1), 'invalid_tool_arguments'),
    ('read_pages', ('paper', 1, 4), 'invalid_tool_arguments'),
    ('expand_context', ('paper', 'd', 0, 1), 'chunk_not_found'),
    ('read_pages', ('foreign', 1, 1), 'document_scope_violation'),
])
def test_tool_rejects_unavailable_scope_or_anchor(method, args, code):
    tools = DocumentTools(IndexedFixture(), max_chars=4500, known_sources=lambda: [])
    with pytest.raises(ModelError) as err:
        getattr(tools, method)(*args)
    assert err.value.code == code


def test_extended_tool_loop_and_stable_citations(tmp_path):
    r = make_resources(tmp_path)
    try:
        cid = r.conversations.create(r.document.document_id, r.config)
        did = r.document.document_id
        # The current fixture has actual Methods/Results heading metadata.
        calls = [Completion(tool_calls=(ToolCall('method', 'read_section', json.dumps({'paper_id': did, 'section': 'Methods'})),)),
                 Completion('Momentum uses a position update [1].')]
        provider = FakeProvider(r.config, calls)
        result = ResearchChatService(r.conversations).ask(cid, 'What does the Methods section say about momentum?',
            provider, r.retriever, 'tool-reading', document_reading=True, adaptive_routing=True,
            query_rewrite_policy=QueryRewritePolicy(enabled=False))
        assert result['tool_calls'][0]['tool_name'] == 'read_section'
        assert result['tool_calls'][0]['status'] == 'completed' and result['cited_numbers'] == [1]
        assert not result['invalid_citations']
        names = {s['function']['name'] for s in provider.requests[0]['tools']}
        assert names == {'search_research_paper','read_section','search_in_section'}
        assert result['tool_schedule']['version'] == 'evidence-first-schedule-v2'
        expanded = ResearchAgent(FakeProvider(r.config, []), r.retriever, document_reading=True)
        assert len(expanded.tools) == 11
        assert r.conversations.history(cid)[0]['status'] == 'completed'
        old = ResearchAgent(FakeProvider(r.config, []), r.retriever)
        assert len(old.tools) == 2
        worker = ResearchAgent(FakeProvider(r.config, []), r.retriever, document_reading=True, body_search_only=True)
        assert [s['function']['name'] for s in worker.tools] == ['search_research_paper']
    finally:
        r.store.close()


def test_read_then_expand_uses_registered_anchor_and_citation_numbers(tmp_path):
    r = make_resources(tmp_path)
    try:
        cid = r.conversations.create(r.document.document_id, r.config)
        did = r.document.document_id
        anchor = next(c['chunk_id'] for c in r.retriever.chunks if c['section_name'] == 'Methods')
        provider = FakeProvider(r.config, [
            Completion(tool_calls=(ToolCall('read', 'read_section', json.dumps({'paper_id':did,'section':'Methods'})),)),
            Completion(tool_calls=(ToolCall('expand', 'expand_context', json.dumps({'paper_id':did,'chunk_id':anchor,'before':0,'after':1})),)),
            Completion('The methods describe momentum [1].')])
        result = ResearchChatService(r.conversations).ask(cid, 'Explain momentum in Methods and adjacent context.', provider, r.retriever, 'chain',
            document_reading=True, adaptive_routing=True, query_rewrite_policy=QueryRewritePolicy(enabled=False))
        assert [c['tool_name'] for c in result['tool_calls']] == ['read_section','expand_context']
        assert all(c['status'] == 'completed' for c in result['tool_calls']) and result['model_calls'] == 3
        sources = result['registered_sources']
        assert len({(s['paper_id'],s['chunk_id']) for s in sources}) == len(sources)
        assert not result['invalid_citations']
    finally:
        r.store.close()


def test_registry_rejects_boolean_page_and_extra_arguments(tmp_path):
    r = make_resources(tmp_path)
    try:
        agent = ResearchAgent(FakeProvider(r.config, []), r.retriever, document_reading=True)
        for args in ({'paper_id':r.document.document_id,'start_page':True,'end_page':2},
                     {'paper_id':r.document.document_id,'start_page':1,'end_page':2,'path':'example.pdf'}):
            with pytest.raises(ModelError) as err:
                agent._execute(ToolCall('invalid', 'read_pages', json.dumps(args)), set())
            assert err.value.code == 'invalid_tool_arguments'
    finally:
        r.store.close()


def test_metadata_only_is_not_substantive_grounding():
    from src.agent.research_agent import profile_request
    assert profile_request('这篇论文的作者是谁？')
    assert not profile_request('论文标题和研究方法是什么？')


def test_raw_pdf_headings_without_structured_paths():
    from src.retrieval.document_reading import resolve_section_chunks
    def raw(cid, text):
        return {'chunk_id':cid, 'text':text, 'section_name':'Page 1', 'section_path':[]}
    chunks = [raw('a','Abstract\nMain contribution'), raw('b','Continuation of abstract'),
              raw('c','1 Introduction\nfirst section'), raw('d','2 Methods\nmethod details'),
              raw('e','3 Results\nresult')]
    assert [c['chunk_id'] for c in resolve_section_chunks(chunks,'Abstract')] == ['a','b']
    assert [c['chunk_id'] for c in resolve_section_chunks(chunks,'2')] == ['d']


def test_formula_and_table_locate_original_chunks_not_prose_references():
    r = IndexedFixture()
    r.chunks = [r.chunk('mention', 'Methods', 'See equation (5.14)\nTable 2 shows the results.', 2),
                r.chunk('different', 'Methods', 'z = x + y (5.140)\nTable 20. Other results', 2),
                r.chunk('equation', 'Methods', 'p = m v', 2),
                r.chunk('label', 'Methods', '(5.14)', 2),
                r.chunk('caption', 'Results', 'Table 2. Sampling results', 3),
                r.chunk('table', 'Results', '| method | score |\n| A | 0.9 |', 3)]
    r.chunks[-1]['source_metadata'] = {'block_kinds': ['table'], 'spans': [{'block_id': 't2'}]}
    tools = DocumentTools(r, max_chars=4500, known_sources=lambda: [])
    formula = tools.locate_formula('paper', 'Eq. (5.14)')
    assert [s['chunk_id'] for s in formula['sources']] == ['label', 'equation']
    assert 'p = m v' in formula['evidence']
    assert tools.locate_formula('paper', 'p = m v')['matched_anchor_ids'] == ['equation']
    table = tools.locate_table('paper', '表2')
    assert [s['chunk_id'] for s in table['sources']] == ['caption', 'table']
    assert table['structured_table_included'] and table['sources'][1]['source_metadata']['spans'] == [{'block_id':'t2'}]
    assert all(s['persistent_index_id'] == 'index' for s in formula['sources'] + table['sources'])
    for name, arg, code in [('locate_formula', '5.1', 'formula_not_found'), ('locate_table', '3', 'table_not_found')]:
        with pytest.raises(ModelError) as err:
            getattr(tools, name)('paper', arg)
        assert err.value.code == code


def test_bounded_multidoc_search_reserves_per_document_and_reports_missing():
    class Scope:
        paper_id = 'scope'
        document_ids = ('a', 'b', 'c')

        def __init__(self):
            self.calls = []
            self.data = {did: [{'paper_id': did, 'chunk_id': did + str(i), 'text': text,
                                'title': did, 'section_name': 'Methods'}
                               for i, text in enumerate(('long ' * 200, 'short finding'))] for did in self.document_ids}

        def get_paper_data(self, did):
            return {'chunks': self.data[did]}

        def search(self, *, query, paper_id, top_k, candidate_k, method):
            self.calls.append((paper_id, top_k, candidate_k, method))
            return self.data[paper_id]

    scope = Scope()
    tools = DocumentTools(scope, max_chars=400, known_sources=lambda: [])
    result = tools.search_multiple_documents('scope', 'method')
    assert result['covered_document_ids'] == ['a','b','c'] and not result['missing_document_ids']
    assert result['document_counts'] == {'a':1,'b':1,'c':1}
    assert result['context_chars'] <= 400 and result['truncated']
    assert scope.calls == [(did,3,20,'hybrid') for did in scope.document_ids]
    narrow = DocumentTools(scope, max_chars=100, known_sources=lambda: []).search_multiple_documents('scope', 'method')
    assert set(narrow['covered_document_ids']) | set(narrow['missing_document_ids']) == set(scope.document_ids)
    assert narrow['missing_document_ids']
    valid_search = scope.search
    scope.search = lambda **kwargs: [] if kwargs['paper_id'] == 'b' else valid_search(**kwargs)
    incomplete = tools.search_multiple_documents('scope', 'method')
    assert incomplete['covered_document_ids'] == ['a','c'] and incomplete['missing_document_ids'] == ['b']
    assert incomplete['document_counts']['b'] == 0
    scope.search = lambda **kwargs: scope.data['c']
    with pytest.raises(ModelError) as err:
        tools.search_multiple_documents('scope', 'method')
    assert err.value.code == 'document_scope_violation'
    scope.search = valid_search
    scope.data['b'] = []
    with pytest.raises(ModelError) as err:
        tools.search_multiple_documents('scope', 'method')
    assert err.value.code == 'no_evidence'
    with pytest.raises(ModelError):
        tools.search_multiple_documents('a', 'method')


@pytest.mark.parametrize('name,argument,value,answer', [
    ('locate_formula', 'formula', '3.2', 'Momentum satisfies p = m v [1].'),
    ('locate_table', 'table', 'Table 2', 'Table 2 reports sampling results [1].'),
])
def test_numbered_locator_through_persisted_agent_loop(tmp_path, name, argument, value, answer):
    from src.ingestion.structured_chunker import ChunkConfig
    r = make_resources(tmp_path)
    try:
        doc = r.store.ingest(b'# Methods\n\np = m v (3.2)\n\n# Results\n\nTable 2. Sampling results\n\n| Method | Score |\n| --- | --- |\n| A | 0.9 |', 'numbered.md').document
        did = doc.document_id
        r.store.build_index(did, r.model, r.profile, r.counter, ChunkConfig(strategy='structure'))
        retriever = r.store.load_retriever(did, r.model, r.profile)
        cid = r.conversations.create(did, r.config)
        provider = FakeProvider(r.config, [Completion(tool_calls=(ToolCall('locate', name, json.dumps({'paper_id':did, argument:value})),)), Completion(answer)])
        question = f'Explain equation {value}.' if argument == 'formula' else f'Explain {value}.'
        result = ResearchChatService(r.conversations).ask(cid, question, provider, retriever, 'locate',
            document_reading=True, query_rewrite_policy=QueryRewritePolicy(enabled=False))
        assert result['tool_calls'][0]['tool_name'] == name and result['tool_calls'][0]['status'] == 'completed'
        assert result['cited_numbers'] == [1] and not result['invalid_citations']
        assert r.conversations.sources(cid)[0]['persistent_index_id'] == retriever.index_id
    finally:
        r.store.close()
