"""Export source-bound results and live coverage without additional model calls."""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read,write,usage_metrics
from src.evaluation.reference_protocol import jsonl,normalized_chunks,frozen_for
from src.storage.artifacts import fingerprint


def select_run(suite):
    alias=ROOT/'results'/('reference_'+suite+'.json')
    if alias.exists():
        report=read(alias)
        if report.get('suite')==suite:
            return Path(report['run'])
    candidates=[]
    for path in (ROOT/'data/reference_protocol/runs').glob(suite+'-*'):
        if not (path/'manifest.json').exists():continue
        manifest=read(path/'manifest.json')
        if manifest['inputs']['suite']==suite and manifest['inputs']['limit_dialogues'] is None:
            candidates.append(path)
    return sorted(candidates)[-1] if candidates else None


def checked_rows(run):
    rows=[];judges={}
    for path in (run/'outcomes').glob('*/*/turns/*.json'):
        row=read(path)
        if fingerprint(row['result'])!=row['result_sha256']:
            raise ValueError('Answer fingerprint mismatch')
        rows.append(row)
    indexed={(r['arm'],r['id']):r for r in rows}
    for path in (run/'judgments').glob('*/*/judgment.json'):
        value=read(path);key=(path.parent.parent.name,path.parent.name)
        if (key not in indexed or indexed[key]['result_sha256']!=value['result_sha256']
                or fingerprint(value['judgment'])!=value['judgment_sha256']):
            raise ValueError('Stale answer judgment')
        judges[key]=value
    return rows,judges


def score_group(rows,judges,expected):
    scored=[judges[(r['arm'],r['id'])] for r in rows if (r['arm'],r['id']) in judges]
    correct=sum(j['judgment']['correct'] and j['judgment']['grounded'] for j in scored)
    complete=len(rows)==len(scored)==expected
    return {'expected':expected,'attempted':len(rows),'generated':sum(r.get('status')!='failed' for r in rows),
        'execution_failed':sum(r.get('status')=='failed' for r in rows),'scored':len(scored),
        'ai_reviewed':sum(j['reviewer_type']=='ai' for j in scored),'correct_and_grounded':correct,
        'accuracy':correct/expected if complete and expected else None,
        'accuracy_among_scored':correct/len(scored) if scored else None,'complete':complete}


def memory_details(run,rows,chunks):
    from src.agent.research_memory import ResearchMemory
    from src.evaluation.reference_protocol import policies,dialogue_papers
    dialogues=read(run/'dialogues.json');by_key={(r['dialogue_id'],r['arm'],r['id']):r for r in rows}
    groups=defaultdict(list)
    for dialogue in dialogues:
        papers=dialogue_papers(chunks,dialogue)
        bindings={pid:'frozen_'+fingerprint(pid)[:24] for pid in sorted(papers)}
        memory_chunks=[c for c in chunks if c['paper_id'] in papers]
        for arm in read(run/'manifest.json')['arms']:
            memory=ResearchMemory(bindings,memory_chunks,policy=policies('memory',arm)[1])
            for turn in dialogue['turns']:
                row=by_key.get((dialogue['id'],arm,turn['id']))
                if not row:break
                if row['memory_before']!=memory.stats():
                    raise ValueError('Replayed memory differs from source snapshot')
                if turn['probe']:
                    targets={s['chunk_id'] for s in turn['references']}
                    stored={s['chunk_id'] for s in memory.state['facts']}
                    projected=memory.view('worker',question=turn['query'])
                    shown={s['chunk_id'] for s in projected.get('evidence_references',[])}
                    groups[arm].append({'id':turn['id'],'stored_gold_recall':len(targets&stored)/len(targets),
                        'projected_reference_recall':len(targets&shown)/len(targets),
                        'gold_retrieved_this_turn':row['gold_retrieved'],'memory_before':row['memory_before']})
                if row.get('status')!='failed':memory.update(turn['query'],row['result'])
    return {arm:{'probes':len(values),'stored_gold_recall':statistics.mean(v['stored_gold_recall'] for v in values),
        'projected_reference_recall':statistics.mean(v['projected_reference_recall'] for v in values),
        'fresh_gold_retrieval_count':sum(v['gold_retrieved_this_turn'] for v in values),
        'mean_stored_bytes':statistics.mean(v['memory_before']['stored_bytes'] for v in values),
        'mean_plan_projection_bytes':statistics.mean(v['memory_before']['plan_projection_bytes'] for v in values),
        'semantic_compression':'not_implemented','details':values} for arm,values in groups.items()}


def build_report():
    suites={};table=[]
    prior_path=ROOT/'results/reference_benchmark.json'
    prior=read(prior_path) if prior_path.exists() else {}
    evidence_path=ROOT/'results/reference_evidence_review.json'
    evidence_review=read(evidence_path) if evidence_path.exists() else {}
    root=ROOT/'data/reference_protocol/upstream'
    e_ids={r['source_turn_id'] for r in jsonl(root/'eval/data/E.jsonl')}
    for suite in ('main','e2e','boundary','cost','memory','reflect','intent','retrieval','rewrite'):
        run=select_run(suite)
        if not run:
            suites[suite]={'status':'not_started'};continue
        manifest=read(run/'manifest.json');dialogues=read(run/'dialogues.json')
        if fingerprint(dialogues)!=manifest['dialogues_sha256']:
            raise ValueError('Plan fingerprint mismatch')
        rows,judges=checked_rows(run)
        original_summary=read(run/'summary.json') if (run/'summary.json').exists() else {}
        corrected=evidence_review.get('suites',{}).get(suite)
        if corrected:
            if corrected['run']!=str(run) or corrected['manifest_sha256']!=fingerprint(manifest):
                raise ValueError('Evidence review belongs to another generation run')
            revised_rows,revised_judges=checked_rows(Path(corrected['review_run']))
            original_by_key={(r['arm'],r['id']):r for r in rows}
            if (len(revised_rows)!=len(rows) or any(
                    original_by_key.get((r['arm'],r['id']),{}).get('result_sha256')!=r['result_sha256']
                    for r in revised_rows)):
                raise ValueError('Evidence review must preserve every frozen answer')
            rows,judges=revised_rows,revised_judges
        per_arm={}
        for arm in manifest['arms']:
            values=[r for r in rows if r['arm']==arm]
            if suite not in ('intent','retrieval','rewrite'):
                metrics=score_group(values,judges,sum(len(d['turns']) for d in dialogues))
                per_arm[arm]=metrics
                table.append({'experiment':suite,'arm':arm,**metrics})
                if suite=='main':
                    subset=score_group([r for r in values if r['id'] in e_ids],judges,70)
                    table.append({'experiment':'E70_in_M_generated_history','arm':arm,**subset})
                if suite=='memory':
                    subset=score_group([r for r in values if r['probe']],judges,18)
                    table.append({'experiment':'LM18_probes','arm':arm,**subset})
        summary={**original_summary,**corrected['summary']} if corrected else original_summary
        suites[suite]={'run':str(run),'manifest_sha256':fingerprint(manifest),'source_code':manifest['inputs']['code'],
            'status':summary.get('status','running'),'arms':per_arm,'summary':summary}
        if corrected:
            suites[suite]['evidence_review']={k:corrected[k] for k in ('review_run','corrected_records','status')}
            suites[suite]['generation_status']=original_summary.get('status')
            suites[suite]['original_scoring_retained_at']=str(run/'summary.json')
        if suite=='memory' and rows:
            from src.storage.run_checkpoints import implementation_fingerprint
            old=prior.get('experiments',{}).get('memory',{})
            if manifest['inputs']['code']['implementation']!=implementation_fingerprint():
                # Never recalculate the historical metric with today's changed
                # source projection policy. Keep the completed frozen report.
                if old.get('manifest_sha256')!=fingerprint(manifest) or old.get('status')!='completed' or not old.get('memory_retention'):
                    raise ValueError('Historical memory metric needs its original completed report')
                suites[suite]['memory_retention']=old['memory_retention']
            else:
                suites[suite]['memory_retention']=memory_details(run,rows,normalized_chunks(jsonl(root/'corpus/chunks.jsonl')))
        if suite=='boundary':
            gold={d['turns'][0]['id']:d['turns'][0] for d in dialogues};matches=0
            for row in rows:
                review=judges.get((row['arm'],row['id']))
                expected='answer' if gold[row['id']]['expected_action']=='allow' else gold[row['id']]['expected_action']
                matches+=bool(review and row.get('status')!='failed' and review['judgment']['action']==expected)
            suites[suite]['actual_answer_action_accuracy']={'matches':matches,'expected':55,
                'accuracy':matches/55 if len(judges)==len(rows)==55 else None,
                'measurement':'End-to-end observed behavior, not a standalone guardrail component'}
    semantic=ROOT/'results/reference_rewrite_semantic.json'
    semantic_review=read(semantic) if semantic.exists() else {}
    if semantic_review:suites['rewrite']['semantic_review']=semantic_review
    complete=all(s.get('status')=='completed' for s in suites.values()) and semantic_review.get('status')=='completed'
    return {'status':'completed' if complete else 'partial','experiments':suites,'accuracy_table':table,
        'data_provenance':'Pinned model-assisted public datasets (benchmarks/reference_protocol/upstream_manifest.json); human semantic review pending',
        'independence':'E70 is an M120 subset. I/R/B are related derived subsets, not independent generalization tests.',
        'comparison_scope':'Local project adaptations; upstream scores are not imported.',
        'human_review_pending':True,'evidence_review':evidence_review}


def markdown(report):
    lines=['# Research RAG Agent 参考题集测评','',
        '题集来源与固定版本：`benchmarks/reference_protocol/upstream_manifest.json`。',
        '题集来自真实论文的模型辅助标注，人工语义复核尚未完成。此处仅统计本项目实际运行得到的结果。','',
        '| 实验 | 分组 | 应测 | 已生成 | 执行失败 | 已计分 | 正确且有据 | 全量正确率 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in report['accuracy_table']:
        rate=f"{100*row['accuracy']:.2f}%" if row['accuracy'] is not None else '待完成'
        lines.append(f"| {row['experiment']} | {row['arm']} | {row['expected']} | {row['generated']} | {row['execution_failed']} | {row['scored']} | {row['correct_and_grounded']} | {rate} |")
    experiments=report['experiments']
    corrected=report.get('evidence_review',{})
    if corrected:
        lines+=['','评分适配修正：主对话、E70 和边界测试从已保存的工具消息恢复实际发送的原文证据。',
                '修正仅影响评分输入，原始答案、生成配置与旧评分全部保留；未重新生成答案。',
                f"证据复评状态：**{corrected['status']}**。旧版空证据评分不作为当前结论。"]
        usage=corrected.get('judge_usage',{})
        lines.append(f"额外复评 API 已报告输入/输出 Token：`{usage.get('input_tokens')}` / `{usage.get('output_tokens')}`；重新生成答案 `{corrected.get('answers_regenerated',0)}` 条。")
    intent=experiments.get('intent',{}).get('summary',{}).get('intent_diagnostic',{})
    if intent:
        lines+=['','## 意图与改写','',
            f"I100 提示词诊断：{intent['tested']}/100，准确率 {intent['accuracy']:.2%}，Macro-F1 {intent['macro_f1']:.4f}。",
            'I100 是实验性 NLU 提示词分数；生产 Agent 尚无对应独立五类路由接口，不能将其作为生产路由成绩。']
    rewrite=experiments.get('rewrite',{})
    sem=rewrite.get('semantic_review',{})
    if sem:
        rate=f"{sem['ai_semantic_valid_rate']:.2%}" if sem.get('ai_semantic_valid_rate') is not None else '待完成'
        lines+=['',f"生产改写语义复核：{sem['reviewed']}/{sem['expected']}，AI 判定完整保留指代、约束、不添加答案且英语检索词有效的比例 {rate}。",
                '语义复核允许完整论文标题与不歧义简称互换，字面保留率不作为语义正确率。']
    retrieval=experiments.get('retrieval',{}).get('summary',{}).get('retrieval',{})
    if retrieval:
        lines+=['','## 真实检索','', '| 方案 | R100 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |',
                '| --- | ---: | ---: | ---: | ---: | ---: |']
        for mode,value in retrieval.items():
            lines.append(f"| {mode} | {value['tested']} | {value['recall_at_1']:.2%} | {value['recall_at_5']:.2%} | {value['recall_at_10']:.2%} | {value['mrr_at_10']:.4f} |")
        lines+=['','使用原始中文问题和本项目 BGE-small；不是用 gold 生成查询，也不是冻结证据命中率。']
    lines+=['','## 配对比较与用量','']
    for suite in ('main','e2e','cost','memory','reflect'):
        data=experiments.get(suite,{});summary=data.get('summary',{})
        if not summary:continue
        lines.append(f"- {suite}：{summary.get('status')}，运行目录 `{data['run']}`。")
        for value in summary.get('paired_comparisons',[]):
            lines.append(f"  - {value['right']} − {value['left']}：{100*value['accuracy_delta_right_minus_left']:.2f} 个百分点，{value['reviewed_pairs']} 个已评配对；对话簇 Bootstrap 95% CI `{value['cluster_bootstrap_95ci']}`。")
        if suite=='cost':
            value=summary.get('cost_comparison',{})
            lines.append(f"  - 实际证据相同的配对：{value.get('same_actual_evidence_pairs')}；compact/full 已报告 Token 比值：`{value.get('compact_to_full_ratio')}`。")
        task=summary.get('task_usage_all_attempts',{})
        judge=summary.get('judge_usage',{})
        lines.append(f"  - 生成 API 已报告输入/输出 Token：`{task.get('input_tokens')}` / `{task.get('output_tokens')}`，未知用量调用 `{task.get('unreported_usage_calls')}`；评分输入/输出：`{judge.get('input_tokens')}` / `{judge.get('output_tokens')}`。")
    memory=experiments.get('memory',{}).get('memory_retention',{})
    if memory:
        lines+=['','## 长记忆探针核对','',
            '| 策略 | 探针 | 存储中目标证据保留率 | 提示投影中目标来源保留率 | 本轮重新检索到目标 |',
            '| --- | ---: | ---: | ---: | ---: |']
        for arm,v in memory.items():
            lines.append(f"| {arm} | {v['probes']} | {v['stored_gold_recall']:.2%} | {v['projected_reference_recall']:.2%} | {v['fresh_gold_retrieval_count']} |")
        lines+=['','若本轮重新检索到了目标原文，答对不能独立证明长期记忆有效。off/rules/wide 是规则化来源投影策略，不包含模型语义摘要器。']
    lines+=['','## 解释边界','',
        '- M 使用自主生成历史，单独 E70 使用数据给定历史，两种分数分开。E70 与 M 不独立。',
        '- baseline 关闭改写和结构化记忆，current 开启二者，是组合消融；不能把提升全部归因于某一个模块。',
        '- cost/memory 是包含 gold、预选论文范围的冻结证据控制实验；reflect 对标注的首次检索隐藏 gold；它们不替代真实检索 M/E 成绩。',
        '- B 是实际问答行为分类，不是独立 GuardrailsStage 的组件性能。',
        '- 正确率要求完整作答且有实际证据支持；执行失败计错，未评数据保留为待完成。裁判是独立调用的 deepseek-flash，仍可能与被测模型有共同偏差。',
        '- PDF 字节匹配参考版本，7 篇抽取文本有环境差异，但所有引用的 gold ID 均匹配；12 个 M 轮次的原始摘录位于标注 chunk 之外，详情保留在各运行的 annotation_issues 中。',
        '- 原始 60 题历史实验保留。中断前 3 次意图诊断调用响应未知，未把它们当零用量；已确认的 78 次响应按哈希复用。',
        '',f"总体状态：**{report['status']}**。人工复核待完成。",'']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/reference_benchmark.json')
    parser.add_argument('--markdown',type=Path,default=ROOT/'reports/reference_benchmark_20261129.md')
    args=parser.parse_args();report=build_report();write(args.output,report)
    args.markdown.parent.mkdir(parents=True,exist_ok=True)
    args.markdown.write_text(markdown(report),encoding='utf-8')
    print(json.dumps({'status':report['status'],'accuracy_table':report['accuracy_table']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
