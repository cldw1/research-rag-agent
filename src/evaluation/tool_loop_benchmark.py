"""Controlled tool-loop benchmark. Scripted replay is not model evaluation."""
import json
import re
import time
from pathlib import Path

from src.agent.research_agent import ResearchAgent
from src.llm.provider import Completion, ModelError, ToolCall
from src.retrieval.query_rewrite import QueryRewritePolicy


ARMS = {'legacy2': (False, False), 'expanded11_fixed': (True, False), 'expanded11_adaptive': (True, True)}
OPTIMIZED_ARM = 'expanded11_evidence_first'


def prepare_corpus(dataset, directory, model, counter, profile):
    """Use actual parser, storage and local embeddings on synthetic documents."""
    from src.ingestion.structured_chunker import ChunkConfig
    from src.storage.document_store import LocalDocumentStore
    import pymupdf
    directory = Path(directory)
    sources = directory / 'sources'
    sources.mkdir(exist_ok=True)
    store = LocalDocumentStore(directory / 'library')
    ids = {}
    try:
        for key, spec in dataset['documents'].items():
            path = sources / spec['filename']
            if not path.exists():
                if 'markdown' in spec:
                    path.write_bytes(spec['markdown'].encode('utf-8'))
                else:
                    with pymupdf.open() as pdf:
                        pdf.set_metadata({'title':spec['title'],'author':spec['author']})
                        for text in spec['pages']:
                            page = pdf.new_page()
                            page.insert_text((50,60),text,fontsize=12)
                        path.write_bytes(pdf.tobytes(no_new_id=True))
            doc = store.ingest(path.read_bytes(),path.name).document
            store.build_index(doc.document_id,model,profile,counter,ChunkConfig(strategy='structure'))
            ids[key] = doc.document_id
        return store, ids
    except Exception:
        store.close()
        raise


def planned_calls(case, arm):
    if arm != 'legacy2':
        return case['plan']
    if case['plan'][0][0] == 'get_paper_outline' and not case['gold']:
        return case['plan'][:1]
    return [['search_research_paper', 'scope', {'question':case['question']}]]


class ScriptedProvider:
    """Replay annotated actions, never a measured LLM selection or answer."""
    def __init__(self,config,case,arm,ids,scope_id):
        self.config, self.case, self.ids, self.scope_id = config,case,ids,scope_id
        self.plan = planned_calls(case,arm)
        self.index = 0
        self.responses = []

    def complete(self,messages,*,tools=None,tool_choice=None):
        if tools and tool_choice != 'none' and self.index < len(self.plan):
            name, target, args = self.plan[self.index]
            args = dict(args)
            if args.get('chunk_id') == '$anchor':
                payload = json.loads(next(m['content'] for m in reversed(messages) if m['role']=='tool'))
                args['chunk_id'] = (payload.get('matched_anchor_ids') or ['missing'])[0]
            self.index += 1
            response = Completion(tool_calls=(ToolCall(f'plan-{self.index}',name,json.dumps({
                'paper_id':self.scope_id if target=='scope' else self.ids[target], **args})),))
        else:
            citations = set()
            for message in messages:
                if message['role']=='tool':
                    payload = json.loads(message['content'])
                    citations.update(s['citation'] for s in payload.get('sources',[]))
            response = Completion('Scripted replay, not a model answer. ' + ' '.join(f'[{n}]' for n in sorted(citations)))
        self.responses.append(response)
        return response


def _normalize(text):
    return re.sub(r'\s+',' ',text).strip().casefold()


def _covered(gold, sources, chunks, ids):
    texts = [(s['paper_id'],chunks.get((s['paper_id'],s['chunk_id']),'') ) for s in sources]
    return [any(did==ids[key] and _normalize(anchor) in _normalize(text) for did,text in texts)
            for key,anchor in gold]


def score_case(case, arm, result, error, responses, retriever, ids, *, live, seconds):
    calls = [c for response in responses for c in response.tool_calls]
    trace = result.get('tool_calls',[]) if result else []
    preferred = [step[0] for step in case['plan']]
    expected_failures = set(case.get('expected_failed_steps',[]))
    cursor = 0
    for entry in trace:
        if cursor == len(preferred):
            break
        expected_status = 'failed' if cursor in expected_failures else 'completed'
        if entry['tool_name']==preferred[cursor] and entry['status']==expected_status:
            cursor += 1
    chunks = {(c['paper_id'],c['chunk_id']):c['text'] for c in retriever.chunks}
    registered = result.get('registered_sources',[]) if result else []
    cited = result.get('cited_sources',[]) if result else []
    gold = case['gold']
    coverage = _covered(gold,registered,chunks,ids)
    cited_coverage = _covered(gold,cited,chunks,ids)
    answer = result.get('answer','') if result else ''
    literal = re.sub(r'\[\d+(?:\s*[,，-]\s*\d+)*\]','',answer)
    literal = literal.replace('\\(','').replace('\\)','').replace('\\[','').replace('\\]','').replace('$','')
    literal_match = bool(result and all(re.search(pattern,literal,re.I) for pattern in case['answer_patterns'])) if live else None
    usage = [c.usage for c in responses]
    totals = {k:sum(u[k] for u in usage) if usage and all(type(u.get(k)) is int for u in usage) else None
              for k in ('prompt_tokens','completion_tokens','total_tokens')}
    return {'case_id':case['id'],'category':case['category'],'arm':arm,'status':'completed' if result else 'failed',
            'error_code':error,'first_tool':calls[0].name if calls else None,
            'first_preferred_match':bool(calls and calls[0].name==preferred[0]),
            'preferred_available':arm!='legacy2' or preferred[0] in ('get_paper_outline','search_research_paper'),
            'preferred_steps':len(preferred),'matched_steps':cursor,'preferred_path_completed':cursor==len(preferred),
            'gold_anchor_count':len(gold),'retrieved_gold_anchors':sum(coverage),'cited_gold_anchors':sum(cited_coverage),
            'all_gold_retrieved':all(coverage) if gold else None,
            'all_gold_cited':all(cited_coverage) if gold else None,
            'answer_literal_match':literal_match,
            'grounded_literal_match':bool(literal_match and (not gold or all(cited_coverage)) and not result.get('invalid_citations') and not result.get('truncated')) if live else None,
            'tool_requests':len(calls),'completed_tools':sum(t['status']=='completed' for t in trace) if result else None,
            'duplicate_rejections':sum(t.get('error_code')=='duplicate_tool_call' for t in trace),
            'budget':result.get('tool_budget') if result else None,'response_count':len(responses),
            'schedule':result.get('tool_schedule') if result else None,
            'token_totals':totals,'usage_reported_responses':sum(bool(u) for u in usage),
            'seconds':round(seconds,3),'answer':answer if live else None,'trace':trace,
            'cited_sources':cited if live else [],'invalid_citations':result.get('invalid_citations',[]) if result else []}


def run_case(case,arm,provider,retriever,ids,*,live):
    extended,adaptive = (True,True) if arm==OPTIMIZED_ARM else ARMS[arm]
    history = [[{'role':'user','content':q},{'role':'assistant','content':a}] for q,a in case.get('history',[])]
    agent = ResearchAgent(provider,retriever,document_reading=extended,adaptive_tool_budget=adaptive,
        deterministic_reading=False,citation_guard=True,query_rewrite_policy=QueryRewritePolicy(enabled=False),
        history_archive=list(enumerate(history,1)),
        tool_schedule='evidence_first_v2' if arm==OPTIMIZED_ARM else 'legacy')
    start=time.perf_counter()
    result,error=None,None
    try:
        # Same visible recent turn for every arm. Only expanded arms have the
        # read-only archive tool. No gold answers are sent to the live model.
        result=agent.run(case['question'],history[-1:])
    except ModelError as exc:
        # API failures must remain resumable, not scored as model quality.
        if getattr(exc,'http_status',None) is not None or exc.code in (
                'target_unavailable','connection_failed','request_timeout','timeout','provider_error','authentication_failed','rate_limited','benchmark_budget'):
            raise
        error=exc.code
    return score_case(case,arm,result,error,provider.responses,retriever,ids,live=live,seconds=time.perf_counter()-start)


def summarize(records, expected, *, live, arm_names=None):
    arms={}
    for arm in arm_names if arm_names is not None else ARMS:
        rows=[r for r in records if r['arm']==arm]
        n=len(rows)
        anchored=[r for r in rows if r['gold_anchor_count']]
        available=[r for r in rows if r['preferred_available']]
        chains=[r for r in rows if r['preferred_steps']>1]
        def mean(field, subset=rows):
            return round(sum(float(r[field] or 0) for r in subset)/len(subset),4) if subset else None
        tokens={k:sum(r['token_totals'][k] for r in rows) if rows and all(r['token_totals'][k] is not None for r in rows) else None
                for k in ('prompt_tokens','completion_tokens','total_tokens')}
        arms[arm]={'evaluated':n,'completed':sum(r['status']=='completed' for r in rows),
            'preferred_tool_available_cases':len(available),'preferred_first_tool_rate':mean('first_preferred_match'),
            'preferred_first_tool_rate_when_available':mean('first_preferred_match',available),
            'preferred_path_rate':mean('preferred_path_completed'),'multi_step_cases':len(chains),
            'multi_step_path_rate':mean('preferred_path_completed',chains),
            'gold_evidence_cases':len(anchored),'all_gold_retrieved_rate':mean('all_gold_retrieved',anchored),
            'all_gold_cited_rate':mean('all_gold_cited',anchored),
            'answer_literal_match_rate':mean('answer_literal_match') if live else None,
            'grounded_literal_match_rate':mean('grounded_literal_match') if live else None,
            'mean_tool_requests':mean('tool_requests'),'mean_response_count':mean('response_count'),
            'token_totals':tokens,'duplicate_rejections':sum(r['duplicate_rejections'] for r in rows)}
        if arm==OPTIMIZED_ARM:
            counts=[v for r in rows for v in (r.get('schedule') or {}).get('exposed_tool_counts',[])]
            arms[arm]['mean_exposed_tool_definitions']=round(sum(counts)/len(counts),4) if counts else None
            arms[arm]['rejected_unselected_calls']=sum((r.get('schedule') or {}).get('rejected_unselected',0) for r in rows)
    return {'mode':'live_model' if live else 'scripted_replay','expected_episodes':expected,
            'evaluated_episodes':len(records),'status':'complete' if len(records)==expected else 'partial',
            'tool_selection_definition':'measured first action vs preferred plan (alternatives may be valid)' if live else 'scripted action conformance only, not measured selection accuracy',
            'answer_accuracy_definition':'literal gold proxy with separate cited-anchor coverage; not human-reviewed' if live else 'not measured in scripted replay',
            'arms':arms}
