"""Scope, budgets, deterministic merging and task-specific tool-batch execution."""

import json

from src.agent.context_window import validate_turn
from src.agent.multi_research import PaperWorker
from src.llm.provider import Completion,ToolCall
from src.retrieval.evidence_selection import order_task_calls,select_evidence
from src.retrieval.query_rewrite import QueryRewritePolicy
from src.generation.strict_context_builder import build_strict_context
from tests.chat_helpers import FakeProvider
from tests.test_multidoc import collection


def fixture_candidates():
    chunks=[];tasks=[]
    for did in ('a','b'):
        chunks.extend([{'paper_id':did,'chunk_id':did+'-intro','text':'Introduction background motivation.', 'section_name':'Introduction'},
                       {'paper_id':did,'chunk_id':did+'-answer','text':'Training throughput tokens per second measured on GPU.', 'section_name':'Results'},
                       {'paper_id':did,'chunk_id':did+'-noise','text':'Acknowledgments unrelated details.', 'section_name':'Acknowledgments'}])
        tasks.append({'task_id':'task-'+did,'document_id':did,'focus':'training throughput GPU',
                      'sources':[{'paper_id':did,'chunk_id':c['chunk_id']} for c in chunks if c['paper_id']==did]})
    return chunks,tasks


def test_query_relevant_evidence_is_selected_and_documents_covered():
    chunks,tasks=fixture_candidates()
    selected=select_evidence('Compare training throughput GPU',['a','b'],tasks,chunks,max_chars=1200)
    ids={c['chunk_id'] for c in selected['chunks']}
    assert {'a-answer','b-answer'}<=ids
    assert {c['paper_id'] for c in selected['chunks']}=={'a','b'}
    context,sources=build_strict_context(selected['chunks'],max_chars=1200)
    assert len(sources)<=5 and len(context)<=1200
    assert len(sources)==len(selected['chunks'])


def test_selection_ignores_outside_sources_and_is_independent_of_completion_order():
    chunks,tasks=fixture_candidates()
    chunks.append({'paper_id':'outside','chunk_id':'secret','text':'training throughput GPU secret'})
    tasks[0]['sources'].append({'paper_id':'outside','chunk_id':'secret'})
    first=select_evidence('training throughput GPU',['a','b'],tasks,chunks,max_chars=1200)
    second=select_evidence('training throughput GPU',['a','b'],list(reversed(tasks)),chunks,max_chars=1200)
    assert [c['chunk_id'] for c in first['chunks']]==[c['chunk_id'] for c in second['chunks']]
    assert 'secret' not in {c['chunk_id'] for c in first['chunks']}


def test_coverage_seed_can_use_shorter_evidence_to_fit_all_papers():
    chunks=[];tasks=[]
    for did in ('a','b','c','d','e'):
        chunks.extend([{'paper_id':did,'chunk_id':did+'-long','text':'training throughput GPU '*45},
                       {'paper_id':did,'chunk_id':did+'-short','text':'GPU throughput.'}])
        tasks.append({'task_id':did,'document_id':did,'focus':'training throughput GPU',
                      'sources':[{'paper_id':did,'chunk_id':did+'-long'},{'paper_id':did,'chunk_id':did+'-short'}]})
    chosen=select_evidence('training throughput GPU',[*'abcde'],tasks,chunks,max_chars=650)
    assert {c['paper_id'] for c in chosen['chunks']}==set('abcde')
    assert len(build_strict_context(chosen['chunks'],max_chars=650)[0])<=650


def test_task_order_prefers_the_assigned_question_and_never_prefers_a_foreign_scope():
    calls=[ToolCall('wrong-topic','search_research_paper',json.dumps({'paper_id':'lora','question':'Transformer base BLEU scores'})),
           ToolCall('correct','search_research_paper',json.dumps({'paper_id':'lora','question':'GPT-3 LoRA training throughput'})),
           ToolCall('outside','search_research_paper',json.dumps({'paper_id':'secret','question':'GPT-3 LoRA training throughput'}))]
    ordered=order_task_calls(calls,'lora','GPT-3 LoRA training throughput')
    assert ordered[0].id=='correct' and ordered[-1].id=='outside'
    assert len(ordered)==len(calls)


def test_oversized_papers_do_not_reduce_the_quota_for_usable_evidence():
    chunks=[{'paper_id':'usable','chunk_id':str(i),'text':'GPU throughput.'} for i in range(5)]
    chunks.append({'paper_id':'oversized','chunk_id':'large','text':'GPU '*1000})
    tasks=[{'document_id':did,'sources':[c for c in chunks if c['paper_id']==did]} for did in ('usable','oversized')]
    result=select_evidence('GPU throughput',['usable','oversized'],tasks,chunks,max_chars=1000)
    assert len(result['chunks'])==5
    assert {c['paper_id'] for c in result['chunks']}=={'usable'}


def test_native_prefetch_uses_the_task_and_consumes_the_single_search_budget(collection,monkeypatch):
    r=collection
    member=r.retriever.document_retrievers[r.ids[1]]
    redundant=ToolCall('extra','search_research_paper',json.dumps({'paper_id':member.paper_id,'question':'unrelated'}))
    provider=FakeProvider(r.config,[Completion(tool_calls=(redundant,)),Completion('Control group [1].')])
    provider.supports_required_tools=False
    worker=PaperWorker(provider,member,body_search_only=True,query_rewrite_policy=QueryRewritePolicy(enabled=False))
    worker.task_focus='control group experiment'
    requested=[]
    search=worker.search.run
    def observed(query,paper_id):
        requested.append(query)
        return search(query,paper_id)
    monkeypatch.setattr(worker.search,'run',observed)
    result=worker.run(json.dumps({'assigned_subquestion':worker.task_focus,'original_question_constraints':'Compare papers'}))
    assert requested==['control group experiment']
    assert result['tool_calls'][1]['error_code']=='tool_budget_exceeded'
    assert provider.requests[0]['tools'] is None
    validate_turn(result['messages'])


def test_worker_executes_one_relevant_body_call_and_pairs_every_tool_id(collection,monkeypatch):
    r=collection
    member=r.retriever.document_retrievers[r.ids[1]]
    calls=(ToolCall('wrong-topic','search_research_paper',json.dumps({'paper_id':member.paper_id,'question':'Transformer base BLEU'})),
           ToolCall('correct','search_research_paper',json.dumps({'paper_id':member.paper_id,'question':'control group experiment'})))
    provider=FakeProvider(r.config,[Completion(tool_calls=calls),Completion('Control group evidence [1].')])
    worker=PaperWorker(provider,member,body_search_only=True,query_rewrite_policy=QueryRewritePolicy(enabled=False))
    worker.task_focus='control group experiment'
    requested=[]
    search=worker.search.run
    def observed(query,paper_id):
        requested.append(query)
        return search(query,paper_id)
    monkeypatch.setattr(worker.search,'run',observed)
    result=worker.run('Assigned subquestion: control group experiment')
    assert requested==['control group experiment']
    assert len(provider.requests)==2
    validate_turn(result['messages'])
    assert {m['tool_call_id'] for m in result['messages'] if m['role']=='tool'}=={'wrong-topic','correct'}
    assistant=next(m for m in result['messages'] if m.get('tool_calls'))
    assert [c['id'] for c in assistant['tool_calls']]==['wrong-topic','correct']
    assert result['tool_calls'][0]['tool_call_id']=='correct'
    assert result['tool_calls'][1]['error_code']=='tool_budget_exceeded'
    assert len(result['registered_sources'])>0 and worker.search_queries[0]['question']=='control group experiment'
