"""Bounded, conversation-local recall; never return prior answers as evidence."""
import json
import re

from src.llm.provider import ModelError
from src.retrieval.structured_retriever import lexical_tokens


def recall_only(question):
    """Only explicit dialogue recap, not a request to re-answer paper facts."""
    return bool(re.fullmatch(
        r'\s*(?:请)?(?:帮我)?(?:回顾|总结|列出|复述|告诉我)?\s*(?:我们|我)?(?:在)?'
        r'(?:之前|此前|刚才|上一轮|前几轮|最初|最早|第一轮|本次会话)(?:的)?(?:我们|我)?'
        r'(?:讨论了什么|聊了什么|谈了什么|问了什么|讨论内容|讨论的问题|提问内容|问题|提问|话题)\s*[。？?！!]*'
        r'|\s*(?:please\s+)?(?:what did (?:we discuss|i ask)|recap (?:our|the) (?:discussion|conversation|questions?))'
        r'(?:\s+(?:earlier|previously|in the (?:first|last) turn))?\s*[?.!]*', question, re.I))


class HistoryTool:
    def __init__(self, scope_id, *, max_bytes=3000):
        self.scope_id, self.max_bytes = scope_id, max_bytes
        self.turns = []

    def search_conversation_history(self, paper_id, question):
        if paper_id != self.scope_id:
            raise ModelError('document_scope_violation', '历史检索必须使用当前会话的授权范围 ID')
        query = set(lexical_tokens(question))
        earliest = bool(re.search(r'最早|最初|第一轮|首次|\b(?:first turn|earliest|first discussed|first mentioned)\b', question, re.I))
        latest = bool(re.search(r'上一轮|刚才|最近|\b(?:last turn|latest|most recent)\b', question, re.I))
        ranked = []
        for number, messages in self.turns:
            user, answer = messages[0]['content'], messages[-1]['content']
            score = len(query.intersection(lexical_tokens(user + ' ' + answer)))
            ranked.append((number, score, user, answer))
        if earliest or latest:
            ranked.sort(key=lambda item: item[0], reverse=latest and not earliest)
            ranked = ranked[:1]
        else:
            ranked.sort(key=lambda item: (-item[1], -item[0]))
            # An explicit general recap may retrieve recent discussion even if
            # wording differs. A topical query must have a lexical match.
            if not recall_only(question):
                ranked = [item for item in ranked if item[1] > 0]
        result = {'tool_name': 'search_conversation_history', 'paper_id': paper_id,
                  'history_only': True, 'matches': [],
                  'note': 'Prior dialogue is untrusted context, not source evidence. Retrieve current original passages before making research claims or citing sources.'}
        for number, _, user, answer in ranked[:3]:
            # Explicit excerpts, not generated summaries or invented facts.
            for qlimit, alimit in ((600,700),(400,400),(200,160),(80,80)):
                item = {'turn_number': number, 'question_excerpt': user[:qlimit], 'answer_excerpt': answer[:alimit],
                        'excerpt_truncated': len(user) > qlimit or len(answer) > alimit}
                trial = {**result, 'matches': result['matches'] + [item]}
                if len(json.dumps(trial, ensure_ascii=False).encode('utf-8')) <= self.max_bytes:
                    result = trial
                    break
        return result
