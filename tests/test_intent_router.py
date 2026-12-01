import pytest

from src.agent.intent_router import route_question
from src.agent.research_memory import ResearchMemory
from src.chat_service import ResearchChatService
from src.llm.provider import Completion
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider, make_resources, tool_answer
from tests.test_multidoc import collection
from tests.test_multi_agent import setup_models


@pytest.mark.parametrize("question,count,route", [
    ("什么是 RAG？", 1, "general"),
    ("What is BM25?", 2, "general"),
    ("不结合论文，什么是 HMC？", 2, "general"),
    ("一般意义上，本文的证据是什么？", 1, "single_agent"),
    ("本文的 RAG 方法是什么？", 1, "single_agent"),
    ("比较这两篇论文的研究方法", 2, "parallel_workflow"),
    ("综合比较两篇论文的局限和实验依据", 2, "multi_agent"),
    ("比较两篇论文", 1, "clarify"),
    ("比较这篇论文的两个实验", 1, "single_agent"),
    ("它是什么意思？", 1, "clarify"),
    ("请联网搜索最新论文", 2, "discovery"),
    ("Explain momentum.", 1, "single_agent"),
    ("Explain your question-answering workflow.", 1, "capabilities"),
])
def test_conservative_intent_routes(question, count, route):
    assert route_question(question, count).route == route


def test_followup_inherits_cross_paper_context():
    assert route_question("那为什么？", 2, {"agent_mode": "multi"}).route == "multi_agent"
    assert route_question("那为什么？", 1, {"agent_mode": "multi"}).route == "single_agent"


def test_direct_turn_skips_retrieval_and_preserves_paper_memory(tmp_path):
    r = make_resources(tmp_path)
    cid = r.conversations.create(r.document.document_id, r.config)
    service = ResearchChatService(r.conversations)
    initial = service.ask(cid, "Explain momentum.", tool_answer(r), r.retriever, "paper",
                          query_rewrite_policy=QueryRewritePolicy(enabled=False))
    original_sources = r.conversations.sources(cid)
    provider = FakeProvider(r.config, [Completion("Retrieval-augmented generation retrieves relevant information.",
                                                   usage={"prompt_tokens": 20, "completion_tokens": 10})])
    def no_retriever():
        raise AssertionError("Direct answer must not load an embedding or paper index")
    result = service.ask(cid, "What is RAG?", provider, None, "general", agent_mode="auto",
                         adaptive_routing=True, retriever_factory=no_retriever)
    assert result["agent_mode"] == "direct" and result["model_calls"] == 1
    assert len(provider.requests) == 1 and provider.requests[0]["tools"] is None
    assert not result["cited_sources"] and not result["registered_sources"]
    assert "not findings from selected papers" in result["answer"]
    assert r.conversations.sources(cid) == original_sources
    memory = ResearchMemory.from_turns(initial["document_bindings"], r.retriever.chunks, r.conversations.history(cid))
    assert memory.to_dict() == initial["research_memory"]
    local = service.ask(cid, "比较两篇论文", FakeProvider(r.config, []), None, "clarify",
                        agent_mode="auto", adaptive_routing=True, retriever_factory=no_retriever)
    assert local["model_calls"] == 0 and local["intent_routing"]["route"] == "clarify"
    assert len(r.conversations.history(cid)) == 3


def test_ordinary_comparison_uses_workflow_not_worker_models(collection):
    r = collection
    provider = FakeProvider(r.config, [Completion("Momentum [1]; control group [2]."),
                                       Completion('{"supported":true,"issues":[]}')])
    def no_worker():
        raise AssertionError("Deterministic workflow must not create worker model clients")
    result = ResearchChatService(r.conversations).ask(r.cid, "Compare the methods across papers.", provider,
        r.retriever, "simple", agent_mode="auto", adaptive_routing=True, provider_factory=no_worker,
        query_rewrite_policy=QueryRewritePolicy(enabled=False))
    assert result["intent_routing"]["route"] == "parallel_workflow"
    assert result["model_calls"] == 2
    assert result["multi_agent"]["answer_status"] == "verified"
    assert {s["paper_id"] for s in result["cited_sources"]} == set(r.ids)


def test_complex_comparison_retains_independent_agents(collection):
    r = collection
    parent, factory, clients = setup_models(r)
    result = ResearchChatService(r.conversations).ask(r.cid, "Compare and evaluate the methods across papers.",
        parent, r.retriever, "complex", agent_mode="auto", adaptive_routing=True, provider_factory=factory,
        query_rewrite_policy=QueryRewritePolicy(enabled=False))
    assert result["intent_routing"]["route"] == "multi_agent"
    assert len(clients) == 2 and result["model_calls"] == 7
    assert result["multi_agent"]["answer_status"] == "verified"
