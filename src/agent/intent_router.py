"""Conservative, deterministic routing for interactive research conversations.

Uncertain questions stay on the grounded path; only explicit general questions
may bypass retrieval. Evaluation callers opt in separately.
"""

import re
from dataclasses import asdict, dataclass

from src.agent.assistant_capabilities import capability_answer


@dataclass(frozen=True)
class IntentDecision:
    intent: str
    route: str
    reason: str
    effort: str
    version: str = "intent-router-v3"

    def to_dict(self):
        return asdict(self)

    @property
    def direct(self):
        return self.route in ("general", "capabilities", "clarify", "discovery", "out_of_scope")


def _matches(pattern, question):
    return bool(re.search(pattern, question, re.I))


def ambiguous_preference(question):
    """A bare preference cannot be evidence-verified without object/criterion."""
    referent = r"那个|这个|哪一个|哪个|哪篇|哪种|它们?|前者|后者|\b(?:that one|this one|which one|which paper|it|former|latter)\b"
    preference = r"更好|更优|更强|好一些|哪个好|谁好|哪个优|\b(?:better|best|superior|prefer)\b"
    criterion = r"准确率|正确率|召回率|精度|性能|速度|延迟|耗时|成本|效率|资源|参数量|数据集|指标|场景|条件|任务|方面|维度|\b(?:accuracy|recall|precision|latency|speed|cost|efficiency|dataset|metric|scenario|task|memory|performance)\b"
    return (len(question) <= 140 and _matches(referent, question)
            and _matches(preference, question) and not _matches(criterion, question))


_PAPER = r"论文|文献|原文|本文|该文|作者|章节|页码|引用|证据|paper|article|author|citation|evidence|section"
_COMPARE = r"比较|对比|异同|差异|分别|各篇|每篇|多篇|两篇|\b(?:compare|contrast|differences?|similarities|across papers|each paper|both papers)\b"
_COMPLEX = r"综合|深入|批判|推导|矛盾|局限|权衡|适用条件|实验依据|评估|证明|\b(?:synthesi[sz]e|critique|tradeoffs?|derive|contradictions?|limitations?|evaluate)\b"
_FOLLOWUP = r"^(?:那|那么|还有|接着|继续|它|这些|上述|刚才|其中|为什么|如何理解|what about|and |why|how about)"
_GENERAL_TERM = r"(?:rag|bm25|tf[- ]?idf|faiss|rrf|transformer|attention|embedding|hmc|mcmc|smc|向量检索|混合检索|检索增强生成|交叉编码器|大语言模型|余弦相似度|马尔可夫链|蒙特卡洛方法|哈密顿蒙特卡洛|梯度下降|贝叶斯推断|置信区间)"


def route_question(question, document_count, previous_result=None):
    q = question.strip()
    if capability_answer(q) is not None:
        return IntentDecision("assistant_capabilities", "capabilities", "documented_application_behavior", "none")
    # Only route clearly non-academic requests locally. A new academic topic
    # or a request for a general concept is not an out-of-scope request.
    departure = re.match(r"^(?:离开|抛开|不谈|跳出|暂不讨论)(?:当前|选定|选中)?(?:论文|文献|科研|研究)(?:的话题|话题|内容)?[，,:：。\s]+|"
                         r"^(?:off[- ]topic|unrelated to (?:the )?(?:papers?|research)|leaving (?:the )?(?:paper|research) topic)[,.:\s]+", q, re.I)
    if departure:
        task = q[departure.end():]
        if not _matches(_PAPER, task) and _matches(
                r"生日|聚会|派对|婚礼|旅游行程|购物清单|菜谱|笑话|情书|祝福语|邀请函|"
                r"\b(?:birthday|party invitation|wedding|vacation itinerary|shopping list|recipe|joke|love letter|greeting card)\b", task):
            return IntentDecision("non_research_request", "out_of_scope", "explicit_non_research_topic", "none")
    if _matches(r"^(?:请)?(?:联网|上网|在线|从互联网|从网上)(?:搜索|检索|查找|查询)|^(?:请)?(?:搜索|查找|推荐|检索)(?:最新|相关|新的|近期)(?:研究|论文|文献)|^(?:search the web|find recent papers|find new papers)\b", q):
        return IntentDecision("literature_discovery", "discovery", "external_search_not_enabled", "none")
    # An explicit request to explain outside the paper scope is accepted only
    # when the remaining question does not itself request paper evidence.
    explicit_general = re.match(r"^(?:请)?(?:不结合(?:所选)?论文|不依赖(?:所选)?论文|不参考(?:所选)?论文|一般意义上|从通用概念出发|从基础概念出发|in general)\s*[，,:：]?\s*", q, re.I)
    concept = q[explicit_general.end():] if explicit_general else q[departure.end():] if departure else q
    # Explicit paper evidence always takes precedence over concept keywords.
    if not _matches(_PAPER, concept) and not _matches(_COMPARE, concept):
        if (_matches(r"^(?:请)?(?:解释|介绍|说明)?(?:一下)?\s*(?:什么是|何谓)?\s*" + _GENERAL_TERM + r"\s*(?:是什么|的定义|的基本原理)?[？?。.]?$", concept)
                or _matches(r"^(?:what is|define|explain)\s+(?:the\s+)?" + _GENERAL_TERM + r"[?.]?$", concept)
                or (explicit_general and concept)):
            return IntentDecision("concept_explanation", "general", "explicit_general_concept", "light")
    if document_count >= 2 and ambiguous_preference(q):
        return IntentDecision("ambiguous_comparison", "clarify", "missing_comparison_criterion", "none")
    if not previous_result and _matches(r"^(?:它|这个|那个|上述|刚才的|this|that|it)\s*(?:呢|是什么|(?:是)?什么意思|为什么|怎么样|\?)?[？?。.]?$", q):
        return IntentDecision("ambiguous", "clarify", "missing_referent", "none")
    if document_count < 2 and _matches(r"(?:两|二|多|各|所有|其他)篇(?:论文|文献)|\b(?:two papers|both papers|across papers)\b", q) and _matches(_COMPARE, q):
        return IntentDecision("cross_paper_comparison", "clarify", "insufficient_documents", "none")
    if document_count >= 2 and _matches(_COMPARE, q):
        complex_task = _matches(_COMPLEX, q) or len(q) > 160
        return IntentDecision("cross_paper_comparison", "multi_agent" if complex_task else "parallel_workflow",
                              "complex_comparison" if complex_task else "bounded_comparison", "high" if complex_task else "medium")
    from src.retrieval.query_rewrite import needs_history
    if document_count >= 2 and previous_result and (_matches(_FOLLOWUP, q) or needs_history(q, adaptive=True)):
        previous = previous_result.get("intent_routing", {}).get("route")
        if previous in ("parallel_workflow", "multi_agent") or previous_result.get("agent_mode") == "multi":
            return IntentDecision("followup", "multi_agent", "prior_cross_paper_context", "high")
    return IntentDecision("paper_qa", "single_agent", "grounded_default", "standard")


def local_answer(decision, question):
    if decision.route == "out_of_scope":
        return ("这里是科研文献工作台，主要帮助阅读论文、比较研究方法和追溯证据，暂不处理无关的日常创作任务。欢迎继续提问科研或学术相关问题。"
                if re.search(r'[\u4e00-\u9fff]', question) else
                "This research workspace focuses on academic questions, paper analysis and evidence. I can help with those tasks, but not unrelated everyday writing requests.")
    if decision.route == "capabilities":
        return capability_answer(question)
    if decision.route == "discovery":
        return "当前工作台不会自动联网检索新文献。请将需要研究的论文导入文献库后选择它们，我可以据原文分析、比较和追溯证据。"
    if decision.route == "clarify":
        if decision.reason == "missing_comparison_criterion":
            return ("请问你具体指哪篇论文或哪种方法？希望比较哪个指标或使用场景，例如准确率、速度或成本？明确比较对象和标准后，我可以按原文证据进行比较。"
                    if re.search(r"[\u4e00-\u9fff]", question) else
                    "Which paper or method do you mean, and what criterion or use case should I compare (for example accuracy, speed, or cost)?")
        if decision.reason == "insufficient_documents":
            return "当前会话的论文不足两篇。请在当前会话中补充选择要比较的论文，再继续提问；也可以明确你想在同一篇论文中比较的对象。"
        return "你想了解的是哪个概念、方法或论文中的结论？请补充具体对象，我就可以继续回答。"
    return None
