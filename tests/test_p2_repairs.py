"""P2 regressions with scripted providers; no paid generation or quality claims."""
import json

from src.agent.intent_router import route_question
from src.agent.multi_runtime import MultiAgentPolicy
from src.agent.research_memory import MemoryPolicy
from src.chat_service import ResearchChatService
from src.generation.citations import extract_citation_numbers
from src.llm.provider import Completion
from src.retrieval.query_rewrite import QueryRewritePolicy, prepare_rewrite
from tests.chat_helpers import FakeProvider, make_resources, tool_answer
from tests.test_multidoc import collection
from tests.test_multi_agent import ask, setup_models
from tests.test_quality_upgrade import judgments, plan
from web.presentation import answer_html


def test_literals_and_citations_are_distinct():
    text = 'f(x) → [0,1]. Cases `[1]` and `[2]`; [2] > [1] > [3]. Evidence [17,19].'
    assert extract_citation_numbers(text) == [17, 19]
    assert extract_citation_numbers('Unsupported claim [999].') == [999]
    assert extract_citation_numbers('Evidence [1 2] and [3，4].') == [1, 2, 3, 4]
    assert extract_citation_numbers('Unsupported [999,]') == [999]
    assert extract_citation_numbers('```python\na = [1, 2]\n```\n\nEvidence [17].') == [17]
    assert extract_citation_numbers(r'Formula $x \in [0, 1]$ [17].') == [17]
    html = answer_html(text, [{'number': n} for n in (1, 2, 3, 17, 19)])
    assert 'data-reference="17"' in html and 'data-reference="19"' in html
    assert all(f'data-reference="{n}"' not in html for n in (1, 2, 3))


def test_math_does_not_trigger_unnecessary_repair(tmp_path):
    r = make_resources(tmp_path)
    try:
        cid = r.conversations.create(r.document.document_id, r.config)
        p = tool_answer(r, answer='Momentum uses a position update [1]. Example: x → [0,1].')
        result = ResearchChatService(r.conversations).ask(cid, 'Explain momentum.', p, r.retriever, 'math',
            memory_policy=MemoryPolicy(selection='semantic-v3'), query_rewrite_policy=QueryRewritePolicy(enabled=False))
        assert result['cited_numbers'] == [1] and not result['invalid_citations']
        assert 'citation_guard' not in result and len(p.requests) == 2
    finally:
        r.store.close()


def test_explicit_off_topic_route_avoids_model_and_preserves_general_academics(collection):
    r = collection
    assert route_question('离开论文话题，请帮我写生日邀请函。', 2).route == 'out_of_scope'
    assert route_question('抛开论文话题，什么是 RAG？', 2).route == 'general'
    assert route_question('分析论文中关于生日派对的案例。', 2).route != 'out_of_scope'
    provider = FakeProvider(r.config, [])
    def forbidden():
        raise AssertionError('Out-of-scope request must not retrieve')
    result = ResearchChatService(r.conversations).ask(r.cid, '离开论文话题，写一份旅行购物清单。', provider, None,
        'out-of-scope', agent_mode='auto', adaptive_routing=True, retriever_factory=forbidden)
    assert result['intent_routing']['route'] == 'out_of_scope' and result['model_calls'] == 0
    assert not result['cited_numbers'] and not provider.requests


def test_earliest_discussion_rewrite_keeps_chronological_context(collection):
    r = collection
    history = [[{'role': 'user', 'content': 'Discuss Alpha.'}, {'role': 'assistant', 'content': 'Alpha finding.'}],
               [{'role': 'user', 'content': 'Discuss Beta.'}, {'role': 'assistant', 'content': 'Beta finding.'}]]
    messages, _ = prepare_rewrite('Which work did we first discuss?', history, r.retriever, r.config,
                                  QueryRewritePolicy())
    assert 'conversation order' in messages[0]['content'] and 'publication priority' in messages[0]['content']
    data = json.loads(messages[-1]['content'].split('\n', 1)[1])
    assert [x['question'] for x in data['recent_conversation']] == ['Discuss Alpha.', 'Discuss Beta.']


def test_failed_second_audit_restores_previously_verified_units(collection):
    r = collection
    first = 'Momentum uses a position update [1].\n\nThe experiment used 999 GPUs [2].'
    parent, factory, _ = setup_models(r, root=[plan(r), Completion(first),
        Completion(json.dumps(judgments())), Completion('Unverified replacement [1][2].'),
        Completion('{"malformed":true}')])
    result = ask(r, parent, factory, multi_agent_policy=MultiAgentPolicy(verification_mode='claims-v1'))
    assert result['multi_agent']['answer_status'] == 'verified_partial'
    assert 'position update' in result['answer']
    assert '999' not in result['answer'] and 'replacement' not in result['answer']
    assert result['cited_numbers'] == [1] and not result['invalid_citations']
    assert result['multi_agent']['verification'][-1]['error_code']
