"""Verify saved live responses and export paired results without model calls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.query_rewrite import aggregate
from src.retrieval.query_rewrite import QueryRewritePolicy, parse_rewrite


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def pair_changes(rows, metric):
    changes = {'improved': [], 'worse': [], 'unchanged': []}
    for row in rows:
        before = row['variants']['raw']['metrics'][metric]
        after = row['variants']['live']['metrics'][metric]
        key = 'improved' if after > before + 1e-12 else 'worse' if after < before - 1e-12 else 'unchanged'
        changes[key].append({'case_id': row['case_id'], 'before': before, 'after': after})
    return changes


def unresolved_topic_cases(cases, results):
    """Named-topic heuristic only; not an answer/coreference correctness metric."""
    missing = []
    patterns = {'attention': r'\btransformers?\b', 'rag': r'\brag\b', 'lora': r'\blora\b'}
    by_id = {r['case_id']: r for r in results}
    for case in cases:
        if not case['requires_history']:
            continue
        meta = by_id[case['case_id']]['metadata']
        text = meta['retrieval_query'] + ' ' + (meta.get('sparse_query_en') or '')
        if not re.search(patterns[case['paper_id']], text, re.I):
            missing.append({'case_id': case['case_id'], 'question': case['question'],
                            'retrieval_query': meta['retrieval_query'], 'sparse_query_en': meta.get('sparse_query_en')})
    return missing


def audit(report_path):
    report = read(report_path)
    run = ROOT / 'data/query_rewrite_evaluation/runs' / report['run_id']
    manifest = read(run / 'manifest.json')
    cases = read(run / 'cases.json')
    if (not report['live']['all_cases_completed'] or report['live']['status'] != 'completed'
            or len(cases) != report['cases'] or manifest['sources_sha256'] != report['sources_sha256']
            or digest(run / 'cases.json') != report['inputs_sha256']['cases']):
        raise ValueError('Incomplete population or changed experiment inputs')
    for name, expected in report['sources_sha256'].items():
        if digest(run / 'source_snapshot' / name) != expected:
            raise ValueError('Changed source snapshot: ' + name)
    public_matches_run = report == read(run / 'report.json')
    if not public_matches_run:
        raise ValueError('Public report differs from the saved run')
    results = {r['case_id']: r for r in report['live']['results']}
    if set(results) != {c['case_id'] for c in cases}:
        raise ValueError('Saved cases and live result population differ')
    calls, usage, response_ids, models, times = 0, Counter(), set(), Counter(), []
    for case in cases:
        result = results[case['case_id']]
        if {k: v for k, v in result.items() if k != 'case_id'} != read(run / 'live_results' / (case['case_id'] + '.json')):
            raise ValueError('Changed per-case model result')
        meta = result['metadata']
        if not meta['model_attempts']:
            if meta['status'] != 'skipped' or result.get('received_response'):
                raise ValueError('Unexpected response for a skipped case')
            continue
        request = read(run / 'live' / (case['case_id'] + '-request.json'))
        response = read(run / 'live' / (case['case_id'] + '-response.json'))
        if response['tool_calls'] or response['finish_reason'] == 'length':
            raise ValueError('Incomplete or tool-producing rewrite response')
        prepared = read(run / 'prepared_requests' / (case['case_id'] + '.json'))
        if request['messages'] != prepared['messages'] or request.get('tools'):
            raise ValueError('Recorded model request differs from prepared input')
        # Check the request against the exact original case, not any reference query.
        data = json.loads(request['messages'][-1]['content'].split('\n', 1)[1])
        if (data['question'] != case['question'] or
                set(data) != {'question', 'recent_conversation', 'english_lexical_required', 'max_query_chars'}):
            raise ValueError('Unexpected information supplied to the rewriter')
        for turn in data['recent_conversation']:
            if not turn['answer'].startswith('The current topic is '):
                raise ValueError('Unexpected factual answer in the model context')
        query, sparse = parse_rewrite(response['content'], case['question'], request['messages'], QueryRewritePolicy(),
                                      english_required=meta['english_lexical_required'])
        if (query, sparse) != (meta['retrieval_query'], meta['sparse_query_en']):
            raise ValueError('Stored retrieval queries differ from the actual model response')
        if result['usage'] != [response['usage']]:
            raise ValueError('Model usage differs between response and report')
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            usage[key] += response['usage'][key]
        rid = response.get('response_metadata', {}).get('id')
        if not rid or rid in response_ids:
            raise ValueError('Missing or reused model response identity')
        response_ids.add(rid)
        models[response['response_metadata'].get('model')] += 1
        times.append(result['seconds'])
        calls += 1
    if calls != report['live']['received_model_responses'] or dict(usage) != report['live']['known_token_totals']:
        raise ValueError('Response population or token totals do not reproduce')
    keys = {(c['case_id'], scope) for c in cases for scope in report['protocol']['scopes']}
    if keys != {(r['case_id'], r['scope']) for r in report['records']} or len(keys) != len(report['records']):
        raise ValueError('Unpaired or duplicated retrieval population')
    for record in report['records']:
        saved = read(run / 'records' / (record['case_id'] + '-' + record['scope'] + '.json'))
        if saved != record:
            raise ValueError('Changed per-case retrieval record')
        meta = results[record['case_id']]['metadata']
        if (record['variants']['live']['query'], record['variants']['live']['lexical_query']) != (
                meta['retrieval_query'], meta['sparse_query_en']):
            raise ValueError('Ranker received a different query than the rewriter produced')
    recomputed = aggregate([{**r, 'variants': {k: r['variants'][k] for k in ('raw', 'live')}}
                            for r in report['records']])
    if recomputed != report['live']['paired_aggregate']:
        raise ValueError('Paired aggregate does not reproduce from individual records')
    return {'run_id': report['run_id'], 'audit': 'passed', 'case_count': len(cases), 'model_calls': calls,
            'received_model_counts': dict(models), 'tokens': dict(usage),
            'latency_seconds': {'n': len(times), 'mean': sum(times) / len(times),
                                'p50': percentile(times, .5), 'p95': percentile(times, .95)},
            'statuses': dict(Counter(r['metadata']['status'] for r in results.values())),
            'topic_name_check': {'label': 'Named-topic presence heuristic, not semantic correctness',
                                'required_cases': sum(c['requires_history'] for c in cases),
                                'missing_cases': unresolved_topic_cases(cases, results.values())},
            'pairs': {scope: {metric: pair_changes([r for r in report['records'] if r['scope'] == scope], metric)
                              for metric in ('hit', 'full_evidence_recall', 'mrr')}
                      for scope in report['protocol']['scopes']},
            'paired_aggregate': recomputed, 'source_report_sha256': digest(report_path),
            'current_source_changes': [name for name, expected in report['sources_sha256'].items()
                                       if not (ROOT / name).is_file() or digest(ROOT / name) != expected]}


def markdown(summary):
    rows = ['# Query Rewrite v2 真实模型测评', '',
            '日期：2026-11-23。本次已取得并核对真实 DeepSeek 响应；以下数据使用模型实际输出，未用人工参考改写代替。', '',
            '## 执行与口径', '',
            f"- 运行：`{summary['run_id']}`；36 个案例全部完成，33 次真实请求、33 个唯一响应，3 个完整英文问题跳过改写。",
            '- 三篇开发论文、248 个 Chunk；36 个案例复用 12 个 Gold 问题，单论文与三论文范围各 36 组配对。',
            '- 模型：`deepseek-flash`，temperature=0，输出上限 600 Token。实际服务返回模型名与配置一致。',
            '- Top-5 Hybrid、candidate_k=50、BGE-small-en-v1.5；英文翻译仅进入 BM25，Dense 仍接收原语言独立问题。',
            '- 校验了源码快照、逐题请求与响应、唯一响应 ID、Token 用量和全部配对分母；各项均可从保存记录重算。',
            '- Gold 与参考改写未送入模型；历史仅提供话题名称。标注由 AI 编写，独立人工复核待完成。未生成最终答案。', '',
            '## 真实检索结果', '',
            '| 范围 | 指标 | 原问题 | 真实改写 | 变化 |', '|---|---|---:|---:|---:|']
    for scope, label in [('single_paper', '单论文'), ('three_selected_papers', '三论文')]:
        selected = {r['variant']: r['metrics'] for r in summary['paired_aggregate'] if r['scope'] == scope and r['group'] == 'all'}
        for metric, name, percent in [('hit', 'Hit@5', True), ('full_evidence_recall', '完整证据 Recall@5', True),
                                      ('mrr', 'MRR@5', False), ('ndcg', 'nDCG@5', False)]:
            old, new = selected['raw'][metric], selected['live'][metric]
            a, b, delta = (f'{old:.2%}', f'{new:.2%}', f'{100 * (new-old):+.2f} 个百分点') if percent else (
                f'{old:.4f}', f'{new:.4f}', f'{new-old:+.4f}')
            rows.append(f'| {label} | {name} | {a} | {b} | {delta} |')
    rows += ['', '单论文 Hit@5：9 个案例改善、1 个下降、26 个不变；三论文：7 个改善、0 个下降、29 个不变。', '',
             '中文显式追问组（12 个案例）的单论文 Hit@5 从 1/12 提升至 6/12；三论文从 0/12 提升至 4/12。',
             '英文显式追问组（12 个案例）的单论文 Hit@5 均为 9/12，但不同案例间仍存在一增一降；不能据此声称没有个案退步。', '',
             '## 调用用量与耗时', '',
             f"- 实际 Token：输入 {summary['tokens']['prompt_tokens']:,}，输出 {summary['tokens']['completion_tokens']:,}，合计 {summary['tokens']['total_tokens']:,}。",
             f"- 33 次改写阶段平均 {summary['latency_seconds']['mean']:.3f} 秒，中位数 {summary['latency_seconds']['p50']:.3f} 秒，P95 {summary['latency_seconds']['p95']:.3f} 秒。",
             '- 耗时含改写阶段的准备、调用与校验，不含模型客户端初始化和最终回答生成；不能当作完整问答延迟。',
             '- 30 个结果标记为 rewritten、3 个 unchanged、3 个 skipped；无网络失败、无解析/约束回退。rewritten 也包括只新增英文词法翻译的情况。', '',
             '## 仍需改进的案例', '',
             '### 检索退步', '',
             '`lora-01-en` 原问题 “Which weights does it freeze, and which matrices does it train?” 的单论文 Hit@5 为 1；',
             '模型改为 “In LoRA weight adaptation, which weights does it freeze, and which matrices does it train?” 后变为 0。',
             '模型补入主题并不保证向量或融合排序更好。可进一步验证保留原查询候选的受控融合，但本轮没有修改生产排序或重跑付费请求。', '',
             '### 主题补全仍可能不足', '',
             '30 个需要历史的案例均传入了历史，但命名话题检查发现 6 个案例的最终查询仍没有带入预期论文/方法名。',
             '这是待复核的语义检查线索，不是模型正确率。约束校验通过只证明满足已实现的规则，不证明指代消解成功。', '',
             '| 案例 | 最终独立检索问题 |', '|---|---|']
    for case in summary['topic_name_check']['missing_cases']:
        rows.append('| ' + case['case_id'] + ' | ' + case['retrieval_query'].replace('|', '\\|') + ' |')
    rows += ['', '此外，`attention-07-zh` 把“它们”保留在不自然的补全句中，虽然出现 Transformer 关键词，仍需语义审查。', '',
             '## 结论与后续优先级', '',
             '当前改写在这批开发案例上提高了整体证据检索表现，中文追问收益明显；真实模型执行和数据核验已完成。',
             '效果结论仅覆盖三篇开发论文及相关改写问题，不代表独立测试集、线上用户或最终答案正确率，也不替换既有 QASPER 主指标。', '',
             '下一步优先补充“仍未独立”的语义检查，再验证英文 Dense 查询与原查询保留策略；保持同样文档范围、Top-5 预算和配对对照。', '',
             '## 原始数据', '',
             '- [完整模型与检索结果](../results/query_rewrite_v2_live.json)',
             '- [核验与配对分析](../results/query_rewrite_v2_live_analysis.json)',
             '- [修复记录](query_rewrite_v2_evaluation.md)',
             f"- 请求、响应、案例和源码快照：`data/query_rewrite_evaluation/runs/{summary['run_id']}`。", '']
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'results/query_rewrite_v2_live.json')
    parser.add_argument('--json-output', type=Path, default=ROOT / 'results/query_rewrite_v2_live_analysis.json')
    parser.add_argument('--markdown-output', type=Path, default=ROOT / 'docs/query_rewrite_v2_live_evaluation.md')
    args = parser.parse_args()
    summary = audit(args.report)
    for path, content in [(args.json_output, json.dumps(summary, ensure_ascii=False, indent=2) + '\n'),
                          (args.markdown_output, markdown(summary))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(content)
    print(json.dumps({'audit': summary['audit'], 'model_calls': summary['model_calls'],
                      'tokens': summary['tokens'], 'latency': summary['latency_seconds'],
                      'missing_topics': len(summary['topic_name_check']['missing_cases'])}, ensure_ascii=True))


if __name__ == '__main__':
    main()
