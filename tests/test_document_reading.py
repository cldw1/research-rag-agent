"""Interactive document reading and natural answer behavior (no live API)."""
from src.agent.answer_audit import AUDIT_VERSION, partial_answer
from src.chat_service import ResearchChatService
from src.llm.provider import Completion
from src.retrieval.document_reading import reading_request, select_reading_evidence
from tests.chat_helpers import FakeProvider, make_resources


def chunk(i, text, paper='p', page=None):
    return {'paper_id': paper, 'chunk_id': f'{paper}-{i}', 'title': 'Test chapter',
            'page_number': i+1 if page is None else page, 'section_name': f'Page {i+1}', 'text': text}


def test_overview_preserves_opening_methods_and_end_not_bibliography():
    chunks = [chunk(0, 'Abstract\nThe sampler improves state exploration.'),
              chunk(1, '1 Introduction\nMotivation and principal contribution.'),
              chunk(2, '2 Methods\nConstruct the coupling.'),
              *[chunk(i, 'Proof or experiment.') for i in range(3, 12)],
              chunk(12, '5 Discussion\nThe assumption restricts validity.'),
              chunk(13, 'References\nSmith et al.'), chunk(14, 'Further bibliography.'),
              chunk(15, 'Unselected private source.', paper='other')]
    payload = select_reading_evidence(chunks, 'p', '请总结这篇论文的核心贡献、研究方法与局限，并标注依据。')
    ids = {s['chunk_id'] for s in payload['sources']}
    assert {'p-0', 'p-1', 'p-2', 'p-12'} <= ids
    assert not {'p-13', 'p-14', 'other-15'} & ids
    assert 'bibliography' not in payload['evidence']


def test_numbered_section_extends_past_running_page_headers():
    chunks = [chunk(0, '5.1\nIntroduction'), chunk(1, '5.2\nHamiltonian dynamics'),
              chunk(2, '116\nHandbook of methods\nMomentum and position equations.'),
              chunk(3, '5.2.1\nExample\nSimulation detail.'),
              chunk(4, '5.3\nOther methods'), chunk(5, 'References')]
    payload = select_reading_evidence(chunks, 'p', '请讲解第5.2节')
    assert payload['section_number'] == '5.2'
    assert {s['chunk_id'] for s in payload['sources']} == {'p-1', 'p-2', 'p-3'}
    assert select_reading_evidence(chunks, 'p', '请解释第9.2节') is None
    assert reading_request('What is a particular metric?') is None
    assert reading_request('请解释第 5 页的公式') is None


def test_document_summary_bypasses_tool_budget_and_saves_real_citation(tmp_path):
    r = make_resources(tmp_path)
    try:
        cid = r.conversations.create(r.document.document_id, r.config)
        provider = FakeProvider(r.config, [Completion('Momentum uses a position update [1].')])
        result = ResearchChatService(r.conversations).ask(cid, '请总结这篇论文的核心内容。', provider,
            r.retriever, 'reading', adaptive_routing=True, document_reading=True)
        assert result['tool_calls'][0]['tool_name'] == 'document_reading'
        assert result['query_rewrite']['reason'] == 'document_reading'
        assert result['model_calls'] == 1 and result['cited_numbers'] == [1]
        assert not result['invalid_citations'] and result['rag_context']['reading_mode'] == 'overview'
        assert provider.requests[0]['tools'] is None
        assert 'Answer the user\'s substantive question directly' in provider.requests[0]['messages'][0]['content']
        assert r.conversations.history(cid)[0]['status'] == 'completed'
    finally:
        r.store.close()


def test_verified_subset_starts_with_content_and_does_not_repeat_audit():
    review = {'version': AUDIT_VERSION, 'units': [{'status': 'supported', 'text': 'HMC uses momentum [1].'},
              {'status': 'unsupported', 'text': 'Unsupported claim [2].'}],
              'requirements': [{'status': 'answered', 'text': 'Explain HMC'}],
              'question_coverage': {'missing': []}}
    assert partial_answer(review, '解释HMC') == 'HMC uses momentum [1].'
