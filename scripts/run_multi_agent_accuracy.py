"""One entry point for 60 development questions, A/D generation and source judging.

Without --execute this only freezes a new run. Paid requests require --execute.
Completed outcomes and reviews are reused; unconfirmed requests need an explicit flag.
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.multi_agent import read,write


def reuse_completed_generation(run, output):
    """Validate frozen outputs; a review fix must not rerun paid generation."""
    manifest=read(run/'manifest.json');cases=read(run/'cases.json')
    expected=[run/'records'/(c['question_id']+'-'+v+'.json') for c in cases for v in manifest['inputs']['variants']]
    if not expected or any(not p.exists() or read(p)['status']!='completed' for p in expected):
        return False
    from src.evaluation.multi_agent_review import make_pack
    from src.evaluation.multi_agent import summarize
    pack,audit=make_pack(run,ROOT/'data/pdf_benchmark/sources')
    if len(pack)!=len(expected) or audit['pending_outputs']:
        raise ValueError('Frozen generation population is incomplete')
    for name,digest in read(run/'source_snapshot_hashes.json').items():
        if hashlib.sha256((run/'source_snapshot'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Original generation source snapshot changed')
    summary=summarize([read(p) for p in expected])
    summary.update(run=str(run),expected_cases=len(expected),completed_cases=len(pack),status='completed',
        source_identity=manifest['identity'],generation_reused_without_execution=True,
        gold_annotation_policy='AI-authored; independent human review pending')
    write(output,summary)
    return True


def prepare_generation(args,generation):
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_multi_agent_accuracy.py')],check=True,cwd=ROOT)
    command=[sys.executable,str(ROOT/'scripts/run_multi_agent_benchmark.py'),
        '--spec',str(ROOT/'benchmarks/multidoc_qa/accuracy_development_60_v2.json'),
        '--variants','A','D','--limit','60','--output',str(generation),
        '--verification-mode',getattr(args,'verification_mode','claims-v1')]
    if getattr(args,'rerank',False):command+=['--rerank']
    if args.resume:
        command+=['--resume',str(args.resume)]
    for flag in ('retry_unknown','retry_failed'):
        if getattr(args,flag):command+=['--'+flag.replace('_','-')]
    subprocess.run(command,check=True,cwd=ROOT)
    generated=read(generation);run=ROOT/generated['run']
    # Freeze the exact implementation before issuing any paid requests.
    snapshots={}
    paths=sorted((ROOT/'src').rglob('*.py'))+sorted(ROOT.glob('requirements*.txt'))+[
        ROOT/'scripts'/name for name in ('run_multi_agent_benchmark.py','run_multi_agent_accuracy.py',
                                       'review_multi_agent_answers.py','prepare_multi_agent_accuracy.py')]
    for path in paths:
        relative=path.relative_to(ROOT);target=run/'source_snapshot'/relative
        content=path.read_bytes()
        if target.exists() and target.read_bytes()!=content:
            raise ValueError('Frozen implementation changed')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(content)
        snapshots[str(relative)]=hashlib.sha256(content).hexdigest()
    write(run/'source_snapshot_hashes.json',snapshots)
    if args.execute:
        execute_command=command+['--execute']
        if not args.resume:execute_command+=['--resume',str(run)]
        subprocess.run(execute_command,check=True,cwd=ROOT)
        generated=read(generation)
    return generated,run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--retry-unknown',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--retry-invalid',action='store_true')
    parser.add_argument('--skip-judge',action='store_true')
    parser.add_argument('--verification-mode',choices=['legacy','claims-v1'],default='claims-v1')
    parser.add_argument('--rerank',action='store_true')
    parser.add_argument('--prefix',type=Path,default=ROOT/'results/multi_agent_accuracy_60_quality_upgrade')
    args=parser.parse_args()
    generation=Path(str(args.prefix)+'_generation.json')
    quality=Path(str(args.prefix)+'_quality.json')
    if args.resume and reuse_completed_generation(args.resume,generation):
        generated,run=read(generation),args.resume
        print('Reused all completed generation outcomes; generation model calls: 0',flush=True)
    else:
        generated,run=prepare_generation(args,generation)
    workflow={'generation_run':str(run),'questions':60,'variants':['A','D'],'expected_answers':120,
        'generation_status':generated['status'],'generation_summary':str(generation),
        'answer_quality_status':'pending','human_accuracy':None,
        'resume_arguments':['--resume',str(run),'--execute']}
    if args.execute and generated['status']=='completed' and not args.skip_judge:
        judge=[sys.executable,str(ROOT/'scripts/review_multi_agent_answers.py'),'--run',str(run),
            '--execute','--output',str(quality)]
        if args.retry_unknown:judge+=['--retry-unknown']
        if args.retry_invalid:judge+=['--retry-invalid']
        write(Path(str(args.prefix)+'_workflow.json'),workflow)
        outcome=subprocess.run(judge,check=False,cwd=ROOT)
        if getattr(outcome,'returncode',0):
            workflow.update(answer_quality_status='failed',review_exit_code=outcome.returncode)
        else:
            result=read(quality)
            workflow['answer_quality_status']='complete_ai_human_pending' if result['variants'] and all(
                v['reviewed_answers']==v['completed_answers'] for v in result['variants'].values()) else 'partial'
            workflow['answer_quality_summary']=str(quality)
    write(Path(str(args.prefix)+'_workflow.json'),workflow)
    print(workflow,flush=True)
    return 1 if workflow['answer_quality_status']=='failed' else 0


if __name__=='__main__':
    raise SystemExit(main())
