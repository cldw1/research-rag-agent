"""Non-retrieval answers; never register paper citations or tool results."""

from src.agent.context_window import SlidingWindow
from src.agent.intent_router import local_answer
from src.agent.research_agent import ResearchAgent, has_unexecuted_tool_protocol
from src.generation.citations import extract_citation_numbers
from src.llm.provider import ModelError


class DirectAnswer:
    # Reuse the exact cancellation/streaming contract of the research agent.
    _request = ResearchAgent._request
    _notify = ResearchAgent._notify

    def __init__(self, provider, cancellation, on_event):
        self.provider, self.cancellation, self.on_event = provider, cancellation, on_event

    def run(self, question, decision, bindings):
        current = [{"role": "user", "content": question}]
        answer = local_answer(decision, question)
        usage, contexts = [], []
        truncated = False
        if answer is None:
            # No previous paper answers, evidence, tools or registry are supplied.
            system = (
                "Explain the user's general academic concept in their language. "
                "This is a general explanation, not an analysis of the selected papers. "
                "Do not claim to have read documents, invent references, or use numeric citation markers. "
                "If the question requires specific paper evidence, say so and ask for a paper-focused question. "
                "Distinguish established concepts from uncertainty."
            )
            selection = SlidingWindow(self.provider.config).select(system, [], current)
            response = self._request(selection.messages)
            if response.tool_calls or has_unexecuted_tool_protocol(response.content):
                raise ModelError("unexecuted_tool_protocol", "Unexpected tool output for a general answer")
            answer = response.content.strip()
            if not answer:
                raise ModelError("empty_answer", "The model did not return an answer")
            answer = ("**概念解释（非所选论文的结论）**\n\n" if any('\u4e00' <= c <= '\u9fff' for c in question)
                      else "**General explanation (not findings from selected papers)**\n\n") + answer
            usage.append(dict(response.usage))
            contexts.append({"input_estimate": selection.input_estimate,
                             "input_budget": selection.input_budget, "dropped_turns": selection.dropped_turns,
                             "count_method": selection.count_method})
            truncated = response.finish_reason == "length"
        if self.cancellation:
            self.cancellation.check()
        current.append({"role": "assistant", "content": answer})
        return {"question": question, "answer": answer, "messages": current,
                "answer_kind": decision.intent, "intent_routing": decision.to_dict(),
                "agent_mode": "direct", "selected_document_ids": list(bindings),
                "document_bindings": bindings, "evidence_document_ids": [], "missing_document_ids": [],
                "registered_sources": [], "cited_sources": [], "cited_numbers": [],
                "invalid_citations": extract_citation_numbers(answer), "missing_citations": False,
                "tool_calls": [], "context_selections": contexts, "request_usage": usage,
                "model_calls": len(usage), "truncated": truncated, "rag_context": None,
                "retrieval_settings": {"body_searches": []}}
