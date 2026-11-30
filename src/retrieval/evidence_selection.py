"""Label-free, query-aware selection of complete scoped evidence blocks.

Frozen v1 rule: 0.55 task coverage + 0.30 question coverage + 0.15 rank prior;
seed paper coverage, then add novel evidence within a whole-block budget.
No reference answers, question IDs, gold locators, model calls or embeddings.
"""

import json
import math
import re
from collections import Counter

from src.generation.strict_context_builder import build_strict_context


VERSION = 'query-coverage-v1'
STOP = frozenset('a an the of to in on for and or with is are was were be been this that these those '
                 'paper papers study studies report reported describe explain compare comparison what which '
                 'how does do from as by it its their they them each using used use based separately'.split())


def terms(text):
    return set(re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*|[\u3400-\u9fff]",str(text).lower()))-STOP


def query_similarity(query, focus):
    a,b=terms(query),terms(focus)
    if not a or not b:
        return 0.
    return len(a & b)/len(b)+.25*len(a & b)/len(a)


def order_task_calls(calls, document_id, focus):
    def priority(pair):
        position,call=pair
        try:
            arguments=json.loads(call.arguments)
            if (call.name!='search_research_paper' or set(arguments)!={'paper_id','question'}
                    or arguments['paper_id']!=document_id or not isinstance(arguments['question'],str)
                    or not arguments['question'].strip() or len(arguments['question'])>2000):
                raise ValueError('Invalid scoped body call')
            return -query_similarity(arguments['question'],focus),position
        except (ValueError,TypeError,KeyError):
            return math.inf,position
    return [call for _,call in sorted(enumerate(calls),key=priority)]


def collect_candidates(document_ids,tasks,chunks):
    lookup={(c['paper_id'],c['chunk_id']):c for c in chunks}
    records=[]
    for did in document_ids:
        seen=set()
        for task in reversed(tasks):
            if task['document_id']!=did:
                continue
            metadata={m['chunk_id']:m for m in task.get('evidence_ranking',[]) if isinstance(m,dict) and 'chunk_id' in m}
            for position,source in enumerate(task['sources'],1):
                key=(source['paper_id'],source['chunk_id'])
                if key[0]!=did or key not in lookup or key in seen:
                    continue
                seen.add(key)
                meta=metadata.get(key[1],{})
                rank=meta.get('rank',position)
                if type(rank) is not int or rank<1:
                    rank=position
                records.append({'chunk':lookup[key],'focus':task.get('focus',''), 'rank':rank,
                                'source_role':meta.get('source_role','unknown'),'task_id':task.get('task_id',did)})
    return records[:128]


def select_evidence(question,document_ids,tasks,chunks,*,max_chars,max_chunks=5,strategy=VERSION):
    if strategy not in (VERSION,'round_robin') or not 1<=max_chunks<=5 or max_chars<1:
        raise ValueError('Invalid evidence-selection policy')
    candidates=collect_candidates(document_ids,tasks,chunks)
    if not candidates:
        return {'chunks':[],'trace':{'version':strategy,'candidate_count':0,'selected':[]}}
    tokens=[terms(c['chunk'].get('text','')+' '+c['chunk'].get('section_name','')) for c in candidates]
    frequency=Counter(t for token_set in tokens for t in token_set)
    idf=lambda t:math.log(1+(len(tokens)+1)/(frequency.get(t,0)+1))
    def coverage(query,token_set):
        wanted=terms(query)
        denominator=sum(idf(t) for t in wanted)
        return sum(idf(t) for t in wanted & token_set)/denominator if denominator else 0.
    scores=[.55*coverage(c['focus'] or question,tokens[i])+.30*coverage(question,tokens[i])+.15/c['rank']
            for i,c in enumerate(candidates)]
    def context(indices):
        return build_strict_context([candidates[i]['chunk'] for i in indices],max_chars=max_chars)
    def fits(indices):
        return len(context(indices)[1])==len(indices)
    def size(indices):
        return len(context(indices)[0])
    if strategy=='round_robin' or not terms(question):
        buckets=[[i for i,c in enumerate(candidates) if c['chunk']['paper_id']==did] for did in document_ids]
        ordered=[bucket[k] for k in range(max_chunks) for bucket in buckets if k<len(bucket)][:max_chunks]
        _,sources=context(ordered)
        selected=[i for i in ordered if candidates[i]['chunk']['chunk_id'] in {s['chunk_id'] for s in sources}]
    else:
        # Keep both high-relevance and short paths. Retaining the shortest path
        # preserves feasible paper coverage even when a top chunk is too large.
        beams=[[]]
        for did in document_ids:
            options=[i for i,c in enumerate(candidates) if c['chunk']['paper_id']==did and fits([i])]
            expanded=[b+[i] for b in beams for i in options if len(b)<max_chunks and fits(b+[i])]
            if not expanded:
                continue
            quality=sorted(expanded,key=lambda b:(-sum(scores[i] for i in b),size(b),b))[:6]
            compact=sorted(expanded,key=lambda b:(size(b),-sum(scores[i] for i in b),b))[:6]
            beams=list({tuple(b):b for b in quality+compact}.values())
        selected=max(beams,key=lambda b:(len(b),sum(scores[i] for i in b),-size(b)))
        available={c['chunk']['paper_id'] for i,c in enumerate(candidates) if fits([i])}
        quota=math.ceil(max_chunks/len(available)) if available else max_chunks
        while len(selected)<max_chunks:
            chosen_tokens=set().union(*(tokens[i] for i in selected)) if selected else set()
            counts=Counter(candidates[i]['chunk']['paper_id'] for i in selected)
            choices=[]
            for i,c in enumerate(candidates):
                if i in selected or counts[c['chunk']['paper_id']]>=quota or not fits(selected+[i]):
                    continue
                similarity=max((len(tokens[i]&tokens[j])/max(1,len(tokens[i]|tokens[j]))
                                for j in selected if candidates[j]['chunk']['paper_id']==c['chunk']['paper_id']),default=0.)
                novelty=coverage(question,tokens[i]-chosen_tokens)
                choices.append((scores[i]+.15*novelty-.10*similarity,-i,i))
            if not choices:
                break
            selected.append(max(choices)[2])
    chosen=[candidates[i]['chunk'] for i in selected]
    return {'chunks':chosen,'trace':{'version':strategy,'candidate_count':len(candidates),'context_chars':size(selected),
        'selected':[{'document_id':candidates[i]['chunk']['paper_id'],'chunk_id':candidates[i]['chunk']['chunk_id'],
                     'task_id':candidates[i]['task_id'],'source_rank':candidates[i]['rank'],
                     'source_role':candidates[i]['source_role'],'score':round(scores[i],6)} for i in selected]}}
