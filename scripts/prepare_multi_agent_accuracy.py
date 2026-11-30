"""Freeze 60 development questions; keep the seven reserved test papers untouched."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read,write
from src.evaluation.multidoc_qa import resolve_cases
from src.evaluation.pdf_benchmark import sha256,verify_candidate_release


def expanded_spec(original,dataset):
    questions=[{**q,'evaluation_group':'original_development'} for q in original['questions']]
    lookup={q['question_id']:q for q in dataset['questions']}
    pairs={tuple(sorted(q['source_question_ids'])) for q in questions}
    names={'attention':'Transformer (Attention Is All You Need)','rag':'Retrieval-Augmented Generation (RAG)','lora':'LoRA'}
    def add(ids,category):
        key=tuple(sorted(ids))
        if key in pairs:
            return False
        pairs.add(key)
        targets=[lookup[i] for i in ids]
        question='Answer both paper-specific questions using their respective source papers. '+ ' '.join(
            f"{names[t['paper_id']]}: {t['question']}" for t in targets)
        question+=' Keep paper identities, numerical units and experimental conditions separate. State explicitly when a requested quantity is not reported.'
        questions.append({'question_id':f"accuracy-{len(questions)-11:02d}",'question':question,
            'source_question_ids':ids,'review_status':'pending','evaluation_group':'expanded_development',
            'category':category,'comparison_note':'Reference points are source-bound AI annotations; no causal cross-paper ranking.'})
        return True
    for a,b,offset in [('attention','rag',0),('attention','lora',3),('rag','lora',6)]:
        added=0
        order = [0,1,2,3,4,5,6,7,8,9,12,13,10,11] if (a,b)==('attention','rag') else range(14)
        for i in order:
            ids=[f'{a}-{i+1:02d}',f'{b}-{(i+offset)%14+1:02d}']
            if add(ids,'paired_answerable'):
                added+=1
            if added==12:
                break
        if added!=12:
            raise ValueError('Insufficient distinct positive comparisons')
    added=0
    for positive,missing in [('attention','rag'),('rag','attention'),('attention','lora'),('lora','attention'),('rag','lora'),('lora','rag')]:
        for i in (1,3):
            if add([f'{positive}-{i:02d}',f'{missing}-15'],'mixed_missing_information'):
                added+=1
            if added==10:
                break
        if added==10:
            break
    add(['attention-15','lora-15'],'both_unanswerable')
    add(['rag-15','lora-15'],'both_unanswerable')
    if len(questions)!=60:
        raise ValueError('Expected 12 existing plus 48 new development questions')
    return {'schema_version':'multidoc-questions-v1','scope':'Expanded development evaluation on the same three papers, not an independent held-out test',
        'frozen_before_new_generation':True,'annotation_policy':'AI-authored source locators; independent human review pending',
        'reserved_test_papers_used':False,'questions':questions}


def main():
    verify_candidate_release(ROOT/'benchmarks/pdf_qa')
    baseline=ROOT/'data/pdf_benchmark/runs/20261115T165227Z-1bd0349b'
    spec=expanded_spec(read(ROOT/'benchmarks/multidoc_qa/questions.json'),read(baseline/'dataset.json'))
    resolve_cases(spec,read(baseline/'dataset.json'))
    path=ROOT/'benchmarks/multidoc_qa/accuracy_development_60_v2.json'
    if path.exists() and read(path)!=spec:
        raise ValueError('An existing frozen accuracy population differs')
    if not path.exists():
        write(path,spec)
    print(json.dumps({'spec':str(path),'sha256':sha256(path.read_bytes()),'questions':len(spec['questions']),
        'groups':dict(Counter(q['evaluation_group'] for q in spec['questions'])),
        'categories':dict(Counter(q.get('category','original_development') for q in spec['questions']))},indent=2))


if __name__=='__main__':
    main()
