"""Request-local limits for the interactive academic document tool loop."""
import json
import re

from src.retrieval.query_rewrite import needs_history


class AdaptiveLoopBudget:
    version = 'interactive-tool-budget-v1'

    def __init__(self, question, document_count, has_history):
        self.comparison = document_count > 1 and bool(re.search(
            r'比较|对比|异同|差异|分别|各篇|每篇|\b(?:compare|contrast|differences?|each paper|both papers)\b', question, re.I))
        complex_task = bool(re.search(r'推导|证明|综合|逐步|详细分析|局限|适用条件|\b(?:derive|prove|synthesi[sz]e|step.by.step|limitations?|tradeoffs?)\b', question, re.I))
        if self.comparison or complex_task or len(question) > 180:
            self.initial, self.reason = 4, 'complex_or_comparison'
        elif has_history and needs_history(question, adaptive=True):
            self.initial, self.reason = 3, 'followup'
        else:
            self.initial, self.reason = 2, 'focused'
        self.limit = self.initial
        self.attempted = self.executed = self.duplicates = 0
        self.extensions = []
        self.context_limited = False
        self.signatures = set()

    def extend_if_needed(self, *, successful, covered, document_count):
        if self.attempted >= self.limit and self.limit < 4 and (
                not successful or self.comparison and covered < document_count):
            self.limit += 1
            self.extensions.append('no_usable_result' if not successful else 'missing_document_coverage')

    def duplicate(self, call):
        try:
            args = json.loads(call.arguments)
            signature = (call.name, json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(',', ':')))
        except (TypeError, ValueError):
            return False
        if signature in self.signatures:
            self.duplicates += 1
            return True
        self.signatures.add(signature)
        return False

    def snapshot(self):
        return {'version': self.version, 'initial_limit': self.initial, 'final_limit': self.limit,
                'hard_limit': 4, 'reason': self.reason, 'attempted': self.attempted,
                'executed': self.executed, 'duplicate_calls': self.duplicates,
                'extensions': list(self.extensions), 'context_limited': self.context_limited}
