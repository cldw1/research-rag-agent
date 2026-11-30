"""Narrow, local answers about this application's own documented behavior.

These questions do not request paper facts. Never substitute this route for
arbitrary questions, paper comparisons, or a user's request to ignore evidence.
"""

import re


_ZH = re.compile(
    r'(?:[^。？！?！\n]{0,60}(?:讨论|对话|会话)结束[，,。；;]\s*)?'
    r'(?:请)?(?:介绍|说明|解释|描述)(?:一下)?(?:你|您)(?:自己)?(?:的)?'
    r'(?:论文|文献|科研)?问答(?:流程|过程|机制|工作流程)'
    r'(?:\s*(?:以及|和|与|及|、)\s*(?:你的)?引用(?:格式|机制|方式|规则))?[。？！?！]?',re.I)
_EN = re.compile(
    r'(?:please\s+)?(?:explain|describe|introduce)\s+your\s+(?:paper\s+|research\s+)?'
    r'(?:question[- ]answering|qa|answering)\s+(?:workflow|process)'
    r'(?:\s+and\s+(?:your\s+)?citation\s+(?:format|rules|mechanism))?[.?!]?',re.I)


def capability_answer(question):
    question=question.strip()
    if _ZH.fullmatch(question):
        return ('我的论文问答流程如下：\n\n'
                '1. 确定当前选中的论文范围；必要时结合会话历史改写追问，保留实体和限制条件。\n'
                '2. 在授权文献中进行关键词和语义检索；如果开启重排，则进一步筛选相关段落。\n'
                '3. 依据实际取得的论文原文组织回答。证据不足时说明缺口，不猜测结果；'
                '启用多 Agent 证据核验时，还可以根据证据缺口进行有限的补充检索和修订。\n'
                '4. 引用采用方括号中的阿拉伯数字编号，编号与实际检索片段绑定；'
                '可以查看对应论文、章节及可用页码等来源信息。\n\n'
                '以上是本系统的工作方式说明，不属于论文研究结论，因此不附论文引用。')
    if _EN.fullmatch(question):
        return ('I first establish the selected paper scope and rewrite context-dependent questions when needed. '
                'I use lexical and semantic retrieval, with reranking when enabled, and answer using retrieved original passages. '
                'I disclose missing evidence; in multi-agent verification mode I can perform bounded follow-up retrieval and revision. '
                'Citations use numeric identifiers in square brackets bound to retrieved passages, with paper, section, and page information when available. '
                'This describes the application itself, not a research claim requiring a paper citation.')
    return None
