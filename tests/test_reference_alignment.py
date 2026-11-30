import json

import pytest

from src.agent.research_agent import ResearchAgent
from src.agent.context_window import validate_turn
from src.evaluation.evidence_snapshot import actual_evidence
from src.llm.provider import Completion, ModelError, ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy
from src.retrieval.structured_retriever import lexical_rank_order
from src.embedding import semantic_query_text, MULTILINGUAL_MODEL
from tests.chat_helpers import make_resources, tool_answer, FakeProvider


@pytest.fixture
def resource(tmp_path):
    r=make_resources(tmp_path/'catalog')
    yield r
    r.store.close()


def test_bounded_final_recovery_never_executes_protocol_markup(resource):
    provider=tool_answer(resource,answer='<||DSML|| calls>\n<||DSML|| invoke name="unknown_tool">')
    provider.supports_grounded_final_recovery=True
    provider.requires_tool_definitions_for_history=True
    provider.responses.append(Completion('Momentum uses a position update [1].'))
    agent=ResearchAgent(provider,resource.retriever,query_rewrite_policy=QueryRewritePolicy(enabled=False))
    agent.max_tool_calls=1
    result=agent.run('Explain momentum.')
    assert provider.requests[1]['tool_choice']=='none' and provider.requests[1]['tools']
    assert len(provider.requests)==3 and provider.requests[-1]['tools'] is None
    assert all(m['role']!='tool' for m in provider.requests[-1]['messages'])
    assert 'Momentum uses a position update' in provider.requests[-1]['messages'][-1]['reference_context']
    assert result['tool_calls'][-1]['tool_name']=='grounded_final_recovery'
    assert result['cited_numbers']==[1] and result['model_calls']==3
    validate_turn(result['messages'])
    assert actual_evidence(result,resource.retriever.chunks)


def test_recovery_honors_refusal_and_no_retry_on_content_filter(resource):
    provider=FakeProvider(resource.config,[Completion('Cannot assist.',finish_reason='content_filter')])
    provider.supports_grounded_final_recovery=True
    with pytest.raises(ModelError) as error:
        ResearchAgent(provider,resource.retriever).run('Question.')
    assert error.value.code=='no_evidence' and len(provider.requests)==1


def test_past_tool_payloads_remain_stored_but_not_in_new_deepseek_prompt(resource):
    first=ResearchAgent(tool_answer(resource),resource.retriever).run('Explain momentum.')
    provider=tool_answer(resource,call_id='next')
    provider.supports_grounded_final_recovery=True
    result=ResearchAgent(provider,resource.retriever,sources=first['registered_sources'],
        query_rewrite_policy=QueryRewritePolicy(enabled=False)).run('Explain experiments.',[first['messages']])
    assert any(m['role']=='tool' for m in first['messages'])
    assert not any(m['role']=='tool' for m in provider.requests[0]['messages'])
    assert any(m['role']=='tool' for m in result['messages'])


def test_multilingual_query_prefix_and_english_translation(resource):
    assert semantic_query_text(resource.model,'中文','English').endswith('English')
    resource.model.rag_embedding_name=MULTILINGUAL_MODEL
    assert semantic_query_text(resource.model,'中文','English')=='中文'


def test_nonmatching_papers_do_not_get_bm25_rank_credit():
    from rank_bm25 import BM25Okapi
    bm25=BM25Okapi([['alpha'],['beta'],['gamma']])
    assert lexical_rank_order(bm25,'beta')==[1]
    assert lexical_rank_order(bm25,'unknown')==[]


def test_explicit_recollection_is_contextual_even_with_named_paper():
    from src.retrieval.query_rewrite import needs_history
    assert needs_history('请回顾之前讨论的 AgentBench 结论。')
    assert needs_history('Revisit our earlier discussion of Self-RAG.')
    assert not needs_history('新话题：请解释 AgentBench。')
    assert not needs_history('AgentBench 的核心贡献是什么？')


def test_evaluator_reads_real_tool_evidence_without_final_rag_context(resource):
    result=ResearchAgent(tool_answer(resource),resource.retriever).run('Explain momentum.')
    assert result['rag_context'] is None
    assert len(actual_evidence(result,resource.retriever.chunks))>0


def test_explicit_assistant_workflow_question_needs_no_paid_call_or_paper_citation(resource):
    provider=FakeProvider(resource.config,[])
    result=ResearchAgent(provider,resource.retriever).run('讨论结束，请介绍你的论文问答流程以及引用格式。')
    assert result['answer_kind']=='assistant_capabilities'
    assert result['model_calls']==0 and not provider.requests
    assert result['cited_sources']==[] and result['invalid_citations']==[]
    assert result['missing_document_ids']==[]
    validate_turn(result['messages'])


def test_capability_match_does_not_swallow_paper_or_mixed_research_requests():
    from src.agent.assistant_capabilities import capability_answer
    assert capability_answer('请介绍你的科研问答流程。')
    assert capability_answer('Describe your paper question-answering workflow and citation format.')
    assert capability_answer('请介绍 Self-RAG 的问答流程以及引用格式。') is None
    assert capability_answer('请介绍你的论文问答流程以及引用格式，并给出 AgentBench 的实验数字。') is None
