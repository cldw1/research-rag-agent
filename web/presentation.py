"""Safe Markdown and projections of real saved messages, tools and API usage.

Markdown token rendering follows the source acknowledgements in
THIRD_PARTY_NOTICES.md. Research RAG Agent defines the data contracts.
"""

import re
from markdown_it import MarkdownIt
from markdown_it.common.utils import escapeHtml

from src.agent.context_window import ByteTokenEstimator
from src.generation.citations import citation_matches


def answer_html(answer, references=()):
    md = MarkdownIt('commonmark', {'html': False}).enable('table')
    numbers = {str(ref['number']) for ref in references}

    def render_text(items, idx, options, env):
        text = items[idx].content
        parts, end = [], 0
        for match in citation_matches(text):
            parts.append(escapeHtml(text[end:match.start()]))
            values = re.findall(r'\d+', match.group())
            if not any(n in numbers for n in values):
                parts.append(escapeHtml(match.group()))
            else:
                parts.append(', '.join(f'<button class="citation" data-reference="{n}" aria-label="查看引用 {n}">[{n}]</button>'
                                      if n in numbers else f'[{n}]' for n in values))
            end = match.end()
        parts.append(escapeHtml(text[end:]))
        return ''.join(parts)

    md.renderer.rules['text'] = render_text
    md.renderer.rules['image'] = lambda *args: '[图片]'
    default_link = md.renderer.rules.get('link_open')
    def link_open(tokens, idx, options, env):
        tokens[idx].attrSet('rel', 'noopener noreferrer')
        tokens[idx].attrSet('target', '_blank')
        return default_link(tokens, idx, options, env) if default_link else md.renderer.renderToken(tokens, idx, options, env)
    md.renderer.rules['link_open'] = link_open
    return md.render(str(answer))


def streaming_answer_html(text):
    if text.rfind('[') > text.rfind(']'):
        text = text[:text.rfind('[')]
    return answer_html(text)


def usage_summary(result):
    calls = []
    audit = result.get('multi_agent', {}).get('calls', [])
    for index, item in enumerate(result.get('request_usage', [])):
        incoming = item.get('prompt_tokens', item.get('input_tokens'))
        outgoing = item.get('completion_tokens', item.get('output_tokens'))
        calls.append({'stage': '模型生成', 'input_tokens': incoming, 'output_tokens': outgoing,
                      'model': '', 'status': 'ok'})
        if index < len(audit):
            calls[-1].update(stage=audit[index]['role'], status='ok' if audit[index]['status']=='completed' else 'unknown')
    known = [c for c in calls if c['input_tokens'] is not None and c['output_tokens'] is not None]
    incoming = sum(c['input_tokens'] for c in known) if known else None
    outgoing = sum(c['output_tokens'] for c in known) if known else None
    return {'calls': calls, 'call_count': result.get('model_calls', len(calls)), 'reported_calls': len(known),
            'input_tokens': incoming, 'output_tokens': outgoing,
            'total_tokens': incoming+outgoing if known else None,
            'peak_input_tokens': max((c['input_tokens'] for c in known), default=None),
            'peak_input_estimated': False}


def readable_trace(result, seconds=0):
    stages = []
    routing = result.get('intent_routing')
    if routing:
        labels = {'general':'通用概念解释（不检索论文）','capabilities':'工作台功能说明',
                  'clarify':'澄清问题','discovery':'文献发现提示','single_agent':'单 Agent 论文问答',
                  'parallel_workflow':'逐篇检索与综合','multi_agent':'多 Agent 协作研究'}
        reasons = {'explicit_general_concept':'用户询问通用概念',
                   'documented_application_behavior':'用户询问工作台行为',
                   'missing_referent':'缺少明确的提问对象',
                   'insufficient_documents':'当前文献数量不足',
                   'external_search_not_enabled':'未启用外部文献检索',
                   'bounded_comparison':'普通跨文献比较',
                   'complex_comparison':'复杂跨文献研究',
                   'prior_cross_paper_context':'延续跨文献研究上下文',
                   'grounded_default':'默认依据所选文献回答',
                   'multi_agent_unavailable':'当前模型或文献数量不满足多 Agent 条件'}
        labels['out_of_scope'] = '非科研任务范围提示'
        reasons['explicit_non_research_topic'] = '明确的非学术任务，无需检索'
        stages.append({'name':'意图识别与任务路由','attempt':1,'duration_ms':None,'status':'ok',
            'summary':labels.get(routing['route'],routing['route']),
            'details':[{'label':'策略版本','value':routing['version']},
                       {'label':'调度原因','value':reasons.get(routing['reason'],routing['reason'])}]})
    for recovery in result.get('context_recovery',[]):
        stages.append({'name':'工具上下文精简','attempt':1,'duration_ms':None,'status':'ok',
            'summary':'保留全部原文证据与引用编号，移除模型输入中重复的机器定位信息。',
            'details':[{'label':'输入估算变化（非计费 Token）','value':str(recovery['original_input_estimate'])+' → '+str(recovery['projected_input_estimate'])}]})
    multi = result.get('multi_agent')
    if multi:
        review = next((r for r in reversed(multi.get('verification', [])) if r.get('version') == 'claim-coverage-v1'), None)
        if review:
            full = sum(r['status']=='answered' for r in review['requirements'])
            checked = sum(u['status']=='supported' for u in review['units'])
            stages.append({'name':'逐项核验与完整性', 'attempt':1, 'duration_ms':None,
                'status':'ok' if review['supported'] else 'degraded',
                'summary':f"有依据段落 {checked}/{len(review['units'])}；完整回答要求 {full}/{len(review['requirements'])}。",
                'details':[{'label':'交付状态','value':multi.get('answer_status','unknown')}]})
        labels = {'plan':'任务规划', 'worker':'论文 Agent', 'synthesize':'合并证据', 'verify':'证据核验', 'repair':'修订答案',
                  'rewrite':'问题改写', 'targeted_retrieval':'定向补证'}
        for event in multi.get('events', []):
            if event['status'] == 'running':
                continue
            stages.append({'name':labels.get(event['stage'], event['stage']), 'attempt':1,
                'duration_ms':None, 'status':'ok' if event['status'] in ('completed','reused') else 'error',
                'summary':event.get('task_id') or event['status'], 'details':[]})
    rewrite = result.get('query_rewrite')
    for call in result.get('retrieval_settings',{}).get('body_searches',[]):
        rerank = call.get('reranking')
        if rerank:
            stages.append({'name':'Cross-Encoder 重排序','attempt':1,'duration_ms':rerank.get('duration_ms'),
                'status':'ok' if rerank['status']=='applied' else 'degraded',
                'summary':f"候选 {rerank['candidate_count']}；状态 {rerank['status']}。",'details':[]})
    if rewrite and rewrite.get('status') != 'skipped':
        labels = {'rewritten': '已生成检索提问', 'unchanged': '保留原始提问',
                  'fallback': '改写未采用，使用原始提问'}
        details = [{'label': '原始提问', 'value': rewrite['original_query']},
                   {'label': '检索提问', 'value': rewrite['retrieval_query']}]
        if rewrite.get('sparse_query_en'):
            details.append({'label': 'BM25 英文查询', 'value': rewrite['sparse_query_en']})
        stages.append({'name': '提问改写', 'attempt': rewrite['model_attempts'], 'duration_ms': None,
                       'status': 'error' if rewrite['status'] == 'fallback' else 'ok',
                       'summary': labels.get(rewrite['status'], rewrite['status']), 'details': details})
    for call in result.get('tool_calls', []):
        name = {'get_paper_outline': '查询文档目录', 'search_research_paper': '检索原文证据',
                'get_document_profile': '读取文档信息', 'read_section': '读取章节原文',
                'read_pages': '按页读取原文', 'expand_context': '扩展相邻片段',
                'search_in_section': '章节内混合检索',
                'locate_formula': '定位公式原文', 'locate_table': '定位表格原文',
                'search_multiple_documents': '逐篇检索文献',
                'search_conversation_history': '检索历史会话',
                'document_reading': '文献精读与章节定位',
                'deterministic_retrieval': '检索原文证据'}.get(call['tool_name'], call['tool_name'])
        details = []
        if 'remaining_tool_calls' in call:
            details.append({'label':'剩余工具预算','value':str(call['remaining_tool_calls'])})
        if call.get('new_sources'):
            details.append({'label':'新增原文片段','value':str(call['new_sources'])})
        if call['tool_name'] == 'search_conversation_history':
            details.append({'label':'匹配历史回合','value':str(call.get('matched_turns',0))})
        if call['tool_name'] == 'document_reading':
            details.append({'label':'阅读范围','value':('第 '+call['section_number']+' 节' if call.get('section_number') else '文档概述')})
            details.append({'label':'原文片段','value':str(call.get('chunk_count', 0))})
        stages.append({'name': name, 'attempt': 1, 'duration_ms': None,
                       'status': 'ok' if call['status'] == 'completed' else 'error',
                       'summary': '工具已完成。' if call['status'] == 'completed' else '工具未取得可用结果。',
                       'details': details})
    selections = result.get('context_selections', [])
    if selections:
        latest = selections[-1]
        stages.append({'name': '上下文预算', 'attempt': 1, 'duration_ms': None, 'status': 'ok',
                       'summary': '按预算选择完整历史回合，保持工具消息配对。', 'details': [
                           {'label': '输入估算', 'value': str(latest['input_estimate'])},
                           {'label': '输入预算', 'value': str(latest['input_budget'])},
                           {'label': '移出本次输入的历史回合', 'value': str(latest['dropped_turns'])}]})
    if result.get('memory_stats', {}).get('enabled'):
        stats = result['memory_stats']
        if 'history_bytes_before' in stats:
            backend = {'local_embedding_and_lexical':'本地语义与关键词', 'lexical_and_recency':'关键词与时间',
                       'recency':'最近话题', 'not_needed':'无需历史检索'}
            stages.append({'name':'记忆筛选与上下文压缩','attempt':1,'duration_ms':None,'status':'ok',
                'summary':f"保留 {stats['history_turns_after']}/{stats['history_turns_before']} 轮相关历史，记录 {stats['facts']} 条原文索引。",
                'details':[{'label':'历史上下文大小（UTF-8 字节，非计费 Token）',
                            'value':f"{stats['history_bytes_before']:,} → {stats['history_bytes_after']:,}"},
                           {'label':'归档用户问题','value':str(stats['archive_questions'])},
                           {'label':'筛选策略','value':backend.get(stats['selection_backend'],stats['selection_backend'])}]})
        else:
            stages.append({'name':'科研记忆', 'attempt':1, 'duration_ms':None, 'status':'ok',
                'summary':f"保存 {stats['facts']} 条原文依据、{stats['questions']} 条用户问题。",
                'details':[{'label':'规划记忆视图大小（字节）','value':str(stats['plan_projection_bytes'])}]})
    return {'status': 'ok', 'duration_ms': round(seconds*1000) if seconds else None, 'stages': stages}


def session_metrics(history):
    results = [row['result'] for row in history if row['status'] == 'completed']
    untracked=sum(row['status'] in ('failed','cancelled','interrupted') for row in history)
    empty_total=0 if not results and not untracked else None
    usages = [usage_summary(result) for result in results]
    known = [u for u in usages if u['total_tokens'] is not None]
    text_history = [{'role': role, 'content': row['question'] if role == 'user' else row['result']['answer']}
                    for row in history if row['status'] == 'completed' for role in ('user','assistant')]
    estimate = ByteTokenEstimator().count(text_history) if text_history else 0
    return {'usage': {'input_tokens': sum(u['input_tokens'] for u in known) if known else empty_total,
                      'output_tokens': sum(u['output_tokens'] for u in known) if known else empty_total,
                      'total_tokens': sum(u['total_tokens'] for u in known) if known else empty_total,
                      'call_count': sum(u['call_count'] for u in usages),
                      'unreported_calls': sum(u['call_count']-u['reported_calls'] for u in usages),
                      'untracked_turns': untracked,'completed_turns':len(results)},
            'context': {'estimated_tokens': estimate, 'history_tokens': estimate,
                        'recent_messages': len(text_history), 'memory_tokens': 0,
                        'memory_mode': 'sliding_window', 'memory_budget': None}}
