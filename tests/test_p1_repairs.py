"""Targeted no-API regressions for the post-P0 repair candidate."""

from src.agent.adaptive_memory import AdaptiveResearchMemory
from src.agent.intent_router import route_question
from src.agent.research_memory import MemoryPolicy, packed
from src.chat_service import ResearchChatService
from src.llm.provider import Completion
from src.retrieval.cross_encoder import RerankPolicy, RerankedRetriever
from src.retrieval.query_rewrite import QueryRewritePolicy
from tests.chat_helpers import FakeProvider, make_resources, tool_answer
from tests.test_multidoc import collection
from tests.test_quality_upgrade import Scorer


def test_ambiguous_preference_clarifies_without_retrieval(collection):
    r = collection
    previous = {"agent_mode": "multi"}
    assert route_question("那个更好吗？", 2, previous).route == "clarify"
    assert route_question("Which one is better?", 2, previous).route == "clarify"
    assert route_question("哪个准确率更高？", 2, previous).route != "clarify"
    assert route_question("比较两篇论文的核心贡献", 2).route == "parallel_workflow"
    provider = FakeProvider(r.config, [])
    def forbidden():
        raise AssertionError("Clarification must not retrieve")
    result = ResearchChatService(r.conversations).ask(r.cid, "哪个更好？", provider, None, "clarify",
        agent_mode="auto", adaptive_routing=True, retriever_factory=forbidden)
    assert result["intent_routing"]["route"] == "clarify"
    assert result["model_calls"] == 0
    assert not result["cited_sources"]
    assert "指标" in result["answer"]


def test_earliest_and_two_paper_recall_preserves_anchors_under_budget():
    a, b = "a", "b"
    chunks = [{"paper_id": a, "chunk_id": "a1", "title": "Alpha: Research Methods", "text": "Alpha original finding"},
              {"paper_id": b, "chunk_id": "b1", "title": "Beta: Statistics", "text": "Beta original finding"}]
    memory = AdaptiveResearchMemory({a: "ia", b: "ib"}, chunks,
        policy=MemoryPolicy(selection="semantic-v3", projection_bytes=1500))
    q1, q2 = "Alpha 的训练数据规模限制是什么？", "Beta 的评估方法是什么？"
    memory.update(q1, {"cited_sources": [{"paper_id": a, "chunk_id": "a1", "citation": 1, "persistent_index_id": "ia"}]})
    memory.update(q2, {"cited_sources": [{"paper_id": b, "chunk_id": "b1", "citation": 2, "persistent_index_id": "ib"}]})
    history = [[{"role": "user", "content": q}, {"role": "assistant", "content": "Historical answer."}] for q in (q1, q2)]
    for i in range(12):
        q = f"Introduce independent topic {i}."
        memory.update(q, {})
        history.append([{"role": "user", "content": q}, {"role": "assistant", "content": "Unrelated."}])
    earliest = memory.project_history(history, "最早谈到训练数据规模的那篇工作是哪篇？")
    assert q1 in [t[0]["content"] for t in earliest]
    q = "请分别回顾《Alpha: Research Methods》与《Beta: Statistics》最初讨论的结论"
    projected = memory.project_history(history, q)
    assert {q1, q2} <= {t[0]["content"] for t in projected}
    view = memory.view("worker", question=q)
    assert {f["document_id"] for f in view["evidence_references"]} == {a, b}
    assert len(packed(view).encode("utf-8")) <= 1500
    assert all("text" not in f for f in view["evidence_references"])


def test_citation_guard_repairs_once_and_does_not_commit_invalid_claim(tmp_path):
    r = make_resources(tmp_path)
    cid = r.conversations.create(r.document.document_id, r.config)
    service = ResearchChatService(r.conversations)
    p = tool_answer(r, answer="Momentum uses a position update [999].")
    p.responses.append(Completion("Momentum uses a position update [1]."))
    result = service.ask(cid, "Explain momentum.", p, r.retriever, "repair",
        memory_policy=MemoryPolicy(selection="semantic-v3"), query_rewrite_policy=QueryRewritePolicy(enabled=False))
    assert result["citation_guard"]["status"] == "repaired"
    assert result["citation_guard"]["original_invalid_citations"] == [999]
    assert result["cited_numbers"] == [1] and not result["invalid_citations"]
    assert len(p.requests) == 3
    bad = tool_answer(r, call_id="second", answer="Unsupported claim [999].")
    bad.responses.append(Completion("Another unsupported claim [999]."))
    result = service.ask(cid, "Explain momentum again.", bad, r.retriever, "reject",
        memory_policy=MemoryPolicy(selection="semantic-v3"), query_rewrite_policy=QueryRewritePolicy(enabled=False))
    assert result["citation_guard"]["status"] == "abstained"
    assert "unsupported claim" not in result["answer"].lower()
    assert not result["cited_numbers"] and not result["invalid_citations"]
    assert len(bad.requests) == 3
    r.store.close()


def test_adaptive_reranker_retains_full_global_budget(collection):
    r = collection
    scorer = Scorer()
    policy = RerankPolicy(enabled=True, candidate_k=40, adaptive=True)
    wrapped = RerankedRetriever(r.retriever, policy, scorer=scorer)
    wrapped.search("momentum methods", r.ids[0], top_k=5)
    assert wrapped.last_rerank["candidate_budget"] == 20
    assert wrapped.last_rerank["status"] == "applied"
    wrapped.search("Compare the methods", r.ids[0], top_k=5)
    assert wrapped.last_rerank["candidate_budget"] == 40
    wrapped.search("momentum methods", r.retriever.paper_id, top_k=5)
    assert wrapped.last_rerank["candidate_budget"] == 40
