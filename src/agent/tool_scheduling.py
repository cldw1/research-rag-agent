"""Evidence-first scheduling for the academic document loop (opt-in candidate).

Routing and coverage are deliberately coarse, local heuristics. They are not a
claim verifier, and never use benchmark gold, invent citations, or change scope.
"""
import json
import re

from src.agent.loop_policy import AdaptiveLoopBudget
from src.retrieval.query_rewrite import needs_history


_PATTERNS = {
    'outline': r'目录|章节列表|\boutline\b|table of contents|(?:list|show) (?:the )?(?:paper )?sections',
    'profile': r'作者|总页数|多少页|文件类型|文档信息|论文标题|文档标题|\b(?:authored|author|page count|document metadata|document profile|paper title|file type)\b|how many pages|who wrote',
    'methods': r'研究方法|实验设置|随机种子|分层|\b(?:methods?|methodology|seed|strata|experimental setup|sampling procedure)\b',
    'results': r'实验结果|验证结果|误差|准确率|性能|运行时间|中位数|\b(?:results?|validation|error|accuracy|runtime|performance|median|outcomes?)\b',
    'formula': r'公式|方程|\b(?:formula|equation|expression)\b|\beq\.',
    'table': r'表格|表\s*\d+|\btable\b(?!\s+of contents)',
    'limitations': r'局限|限制|假设|\b(?:limitations?|assumptions?)\b',
    'adjacent': r'相邻|上下文|前后文|\b(?:adjacent|neighboring|neighbouring|surrounding passage)\b',
    'pages': r'第\s*\d+\s*页|页码|\bpages?\s+\d+\b',
}


def _match(pattern, text):
    return bool(re.search(pattern, text, re.I))


class EvidenceFirstBudget(AdaptiveLoopBudget):
    version = 'evidence-first-budget-v2'

    def __init__(self, question, document_count, has_history):
        super().__init__(question, document_count, has_history)
        self.initial = self.limit = 2
        self.reason = 'progressive_evidence_budget'

    def extend_if_needed(self, *, successful, covered, document_count, missing=(), relevant=True):
        if self.attempted < self.limit or self.limit >= 4 or not relevant:
            return
        reason = ('no_usable_result' if not successful else
                  'missing_document_coverage' if self.comparison and covered < document_count else
                  'missing_requested_evidence' if missing else None)
        if reason:
            self.limit += 1
            self.extensions.append(reason)


class EvidenceFirstSchedule:
    version = 'evidence-first-schedule-v2'

    def __init__(self, question, document_count, has_history, *, outline_only=False,
                 profile_only=False, recall_only=False):
        self.question = question
        self.document_count = document_count
        self.required = {name for name, pattern in _PATTERNS.items() if _match(pattern,question)}
        self.history = has_history and needs_history(question, adaptive=True)
        if self.history or recall_only:
            self.required.add('history')
        self.metadata_only = 'outline' if outline_only else 'profile' if profile_only else 'history' if recall_only else None
        if self.metadata_only:
            self.required = {self.metadata_only}
        self.comparison = document_count > 1 and _match(r'比较|对比|异同|差异|分别|各篇|每篇|\b(?:compare|contrast|differences?|each paper|both papers)\b',question)
        self.covered = set()
        self.widened = False
        self.exposures = []
        self.rejected = 0

    def names(self):
        if self.metadata_only:
            return {{'outline':'get_paper_outline','profile':'get_document_profile','history':'search_conversation_history'}[self.metadata_only]}
        names = {'search_research_paper','read_section'}
        if 'outline' in self.required or self.widened:
            names.add('get_paper_outline')
        if 'profile' in self.required:
            names.add('get_document_profile')
        if 'history' in self.required:
            names.add('search_conversation_history')
        if 'formula' in self.required:
            names.add('locate_formula')
        if 'table' in self.required:
            names.add('locate_table')
        if 'pages' in self.required or self.widened:
            names.add('read_pages')
        if _match(r'章节|小节|\bsection\b',self.question) or self.widened:
            names.add('search_in_section')
        if 'adjacent' in self.required or self.widened:
            names.add('expand_context')
        if 2 <= self.document_count <= 5:
            names.add('search_multiple_documents')
        return names

    def missing(self):
        return self.required - self.covered

    def observe(self, name, payload):
        if name == 'get_paper_outline':
            self.covered.add('outline')
        elif name == 'get_document_profile':
            self.covered.add('profile')
        elif name == 'search_conversation_history':
            self.covered.add('history')  # Empty archive is a valid recall result, not paper evidence.
        if not payload.get('sources'):
            return
        evidence = payload.get('evidence','')
        # Read only accepted original blocks. Omit machine identifiers and
        # headings when checking body content where appropriate.
        content = '\n'.join(re.findall(r'(?ms)^Content:\n(.*?)(?=^\[\d+\]\nPaper ID:|\Z)',evidence))
        sections = ' '.join(str(s.get('section','')) for s in payload['sources'])
        if _match(r'\b(?:methods?|methodology)\b|方法|实验设置',sections) or _match(r'随机种子|\b(?:seed|strata|methodology|sampling procedure)\b',content):
            self.covered.add('methods')
        if _match(r'\b(?:results?|evaluation|validation|diagnostics)\b|结果|实验评估',sections) or _match(r'\b(?:runtime|absolute error|accuracy|median|validation results)\b|运行时间|绝对误差|准确率|中位数',content):
            self.covered.add('results')
        if name == 'locate_formula' or _match(r'\w\s*=\s*\S|\\(?:frac|sum|tag)\s*\{',content):
            self.covered.add('formula')
        if payload.get('structured_table_included') or _match(r'(?m)^\s*\|[^\n]+\|[^\n]+\|',content):
            self.covered.add('table')
        if _match(_PATTERNS['limitations'], sections) or _match(r'\bassumes?\b|假设|局限',content):
            self.covered.add('limitations')
        if name == 'expand_context' or _match(r'\b(?:defines|definition|explanation)\b|定义|解释',content) and 'formula' in self.covered:
            self.covered.add('adjacent')
        if name == 'read_pages':
            self.covered.add('pages')

    def priority(self, call):
        name=call.name
        if name not in self.names():
            return -100
        missing=self.missing()
        facet={'get_paper_outline':'outline','get_document_profile':'profile','search_conversation_history':'history',
               'locate_formula':'formula','locate_table':'table','read_pages':'pages','expand_context':'adjacent'}.get(name)
        if name in ('get_paper_outline','get_document_profile','search_conversation_history'):
            return 100 if self.metadata_only else 40 if facet in missing else 0
        if name=='search_multiple_documents' and self.comparison:
            return 95
        if facet in missing:
            return 90
        if name in ('read_section','search_in_section'):
            try:
                args=json.loads(call.arguments)
                section=str(args.get('section','')) if isinstance(args,dict) else ''
            except (TypeError,ValueError):
                section=''
            facets={f for f in ('methods','results','limitations','formula','table') if _match(_PATTERNS[f],section)}
            if facets & missing:
                return 85
            if missing and facets:
                return 25
            return 30 if missing else 60
        return 70 if name=='search_research_paper' else 55

    def order(self,calls):
        return sorted(calls,key=self.priority,reverse=True)

    def snapshot(self):
        return {'version':self.version,'required_cues':sorted(self.required),'observed_cues':sorted(self.covered),
                'missing_cues':sorted(self.missing()),'widened':self.widened,'rejected_unselected':self.rejected,
                'exposed_tool_counts':list(self.exposures),'coverage_is_heuristic':True}
