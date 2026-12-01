"""Long-dialogue selection tests with local, deterministic fixture embeddings."""

import json
from copy import deepcopy

import numpy as np

from src.agent.adaptive_memory import AdaptiveResearchMemory
from src.agent.research_agent import ResearchAgent
from src.agent.research_memory import MemoryPolicy, ResearchMemory, packed
from src.chat_service import ResearchChatService
from src.llm.provider import Completion
from src.retrieval.query_rewrite import QueryRewritePolicy, prepare_rewrite
from tests.chat_helpers import FakeProvider, FixtureEmbedding, make_resources, tool_answer
from tests.test_multidoc import collection
from tests.test_multi_agent import setup_models


POLICY = MemoryPolicy(selection="semantic-v2")
NO_REWRITE = QueryRewritePolicy(enabled=False)


class SemanticFixture(FixtureEmbedding):
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.array([[1., 0.] if "optimization schedule" in t or "learning dynamics" in t else [0., 1.]
                         for t in texts])


def pair(question, answer="An earlier answer."):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def test_semantic_recall_selects_an_older_task_without_repeating_tool_evidence():
    model = SemanticFixture()
    memory = AdaptiveResearchMemory({"paper": "index"}, [], policy=POLICY, model=model)
    old = "Discuss the optimization schedule without exceeding 100 steps."
    questions = [old] + [f"Describe the experiment number {i}." for i in range(15)]
    history = []
    for q in questions:
        memory.update(q, {})
        turns = pair(q, "Summary of optimization schedule.\n\n" + "Long source detail. " * 2000)
        turns[1:1] = [{"role": "assistant", "content": "", "tool_calls": [{"id": "tool"}]},
                       {"role": "tool", "tool_call_id": "tool", "content": "HISTORICAL-TOOL-RESULT"}]
        history.append(turns)
    original = deepcopy(history)
    question = "Recall the learning dynamics from our earlier discussion."
    projected = memory.project_history(history, question)
    assert model.calls == 1
    assert memory.stats()["selection_backend"] == "local_embedding_and_lexical"
    assert old in [t[0]["content"] for t in projected]
    assert old in memory.view("rewrite", question=question)["recent_user_questions"]
    assert old in memory.view("rewrite", question=question)["user_constraints"]
    # Reusing the same selection across planner/worker/synthesizer costs no more encoding.
    memory.view("synthesize", question="A rewritten standalone query")
    assert model.calls == 1
    assert len(projected) <= 3 and len(packed(projected).encode("utf-8")) <= POLICY.history_bytes
    assert "HISTORICAL-TOOL-RESULT" not in packed(projected)
    assert "Long source detail." not in packed(projected)
    assert history == original
    assert memory.stats()["history_bytes_after"] < memory.stats()["history_bytes_before"]
    assert memory.state["questions"][0] != old  # Old task is outside the short list.
    assert len(memory.state["records"]) == 16


def test_topic_anchor_and_explicit_reset_prevent_stale_constraints():
    memory = AdaptiveResearchMemory({"paper": "index"}, [], policy=POLICY)
    old = "Explain LoRA using only 10 training steps."
    current = "Explain momentum."
    history = [pair(old), pair(current)]
    for q in (old, current):
        memory.update(q, {})
    projected = memory.project_history(history, "What about its update?")
    assert [t[0]["content"] for t in projected] == [current]
    view = memory.view("rewrite", question="What about its update?")
    assert old not in packed(view)
    assert [t[0]["content"] for t in memory.project_history(history, "为什么会这样？")] == [current]
    assert memory.project_history(history, "Explain HMC.") == []
    assert memory.view("rewrite", question="Explain HMC.") == {}
    new = "New topic: explain the experiment."
    memory.update(new, {})
    history.append(pair(new))
    assert [t[0]["content"] for t in memory.project_history(history, "Recall the first question?")] == [new]
    assert memory.state["questions"] == [new]


def test_pointer_only_memory_rebuilt_from_committed_turns_and_scope():
    chunks = [{"paper_id": "paper", "chunk_id": "chunk", "text": "Exact original evidence.", "title": "Paper"}]
    result = {"document_bindings": {"paper": "index"}, "cited_sources": [
        {"paper_id": "paper", "chunk_id": "chunk", "citation": 5, "persistent_index_id": "index"}]}
    turns = [{"status": "completed", "question": "What is the workflow?", "result": result}]
    memory = ResearchMemory.from_turns({"paper": "index"}, chunks, turns, policy=POLICY)
    assert memory.state["facts"] and memory.valid_fact(memory.state["facts"][0])
    assert "Exact original evidence." not in packed(memory.to_dict())
    assert not memory.valid_fact({**memory.state["facts"][0], "text_hash": "forged"})
    changed = ResearchMemory.from_turns({"paper":"new-index"}, chunks, turns, policy=POLICY)
    assert not changed.state["facts"] and not changed.state["records"]
    # Do not resurrect old-version records when returning to a previous scope.
    turns.append({"status":"completed", "question":"Other scope", "result":{"document_bindings":{"other":"index"}}})
    assert not ResearchMemory.from_turns({"paper":"index"}, chunks, turns, policy=POLICY).state["records"]


def test_local_embedding_failure_falls_back_and_rewrite_keeps_old_question(tmp_path):
    class Broken(FixtureEmbedding):
        def encode(self, *args, **kwargs):
            raise RuntimeError("fixture failure")
    r = make_resources(tmp_path)
    memory = AdaptiveResearchMemory({r.retriever.paper_id:r.retriever.index_id}, r.retriever.chunks, policy=POLICY, model=Broken())
    old = "Explain LoRA without SFT."
    qs = [old] + [f"Describe experiment {i}." for i in range(4)]
    for q in qs:
        memory.update(q, {})
    question = "Recall the earlier LoRA discussion."
    projected = memory.project_history([pair(q) for q in qs], question)
    messages, _ = prepare_rewrite(question, projected, r.retriever, r.config,
                                  QueryRewritePolicy(translate_english_corpus=False), memory)
    data = json.loads(messages[-1]["content"].split("\n", 1)[1])
    assert old in packed(data)
    assert memory.stats()["selection_backend"] == "lexical_and_recency"
    r.store.close()


def test_service_migrates_legacy_memory_and_keeps_full_transcript(tmp_path):
    r = make_resources(tmp_path)
    cid = r.conversations.create(r.document.document_id, r.config)
    service = ResearchChatService(r.conversations)
    first = service.ask(cid, "Explain momentum.", tool_answer(r), r.retriever, "old",
                        query_rewrite_policy=NO_REWRITE)
    original = deepcopy(r.conversations.history(cid)[0])
    provider = tool_answer(r, call_id="new")
    second = service.ask(cid, "What about its update?", provider, r.retriever, "new",
                         memory_policy=POLICY, query_rewrite_policy=NO_REWRITE)
    assert second["research_memory"]["version"] == "evidence-memory-v2"
    assert second["cited_numbers"] == first["cited_numbers"] == [1]
    assert all("text" not in f for f in second["research_memory"]["facts"])
    assert second["memory_stats"]["history_turns_after"] == 1
    assert second["memory_stats"]["history_bytes_after"] < second["memory_stats"]["history_bytes_before"]
    assert not any(m["role"] == "tool" for m in provider.requests[0]["messages"])
    assert r.conversations.history(cid)[0] == original
    assert r.conversations.history(cid)[1]["messages"] == second["messages"]
    # Old citation numbers remain registered, but cannot count as new evidence without retrieval.
    memory = ResearchMemory.from_turns(first["document_bindings"], r.retriever.chunks,
                                      r.conversations.history(cid), policy=POLICY)
    agent = ResearchAgent(FakeProvider(r.config, []), r.retriever, sources=r.conversations.sources(cid),
                          research_memory=memory)
    agent.sent_this_turn, agent.query_rewrite = set(), {}
    stale = agent._finish("question", [{"role":"user","content":"question"}], Completion("Old claim [1]."), [], [], [])
    assert stale["invalid_citations"] == [1] and not stale["cited_sources"]
    r.store.close()


def test_multi_agent_receives_role_scoped_memory_and_retrieves_evidence_again(collection):
    r = collection
    service = ResearchChatService(r.conversations)
    parent, factory, _ = setup_models(r)
    first = service.ask(r.cid, "Compare the methods across papers.", parent, r.retriever, "first",
        agent_mode="multi", provider_factory=factory, memory_policy=POLICY, query_rewrite_policy=NO_REWRITE)
    parent, factory, workers = setup_models(r)
    second = service.ask(r.cid, "What about their experimental settings?", parent, r.retriever, "second",
        agent_mode="multi", provider_factory=factory, memory_policy=POLICY, query_rewrite_policy=NO_REWRITE)
    plan = json.loads(parent.requests[0]["messages"][-1]["content"])
    assert "Compare the methods across papers." in plan["research_memory"]["recent_user_questions"]
    assert "evidence_references" not in plan["research_memory"]
    assert second["multi_agent"]["answer_status"] == "verified"
    assert second["cited_numbers"] == first["cited_numbers"] == [1, 2]
    assert len(workers) == 2
    assert second["memory_stats"]["history_turns_after"] == 1
    assert all("text" not in f for f in second["research_memory"]["facts"])
