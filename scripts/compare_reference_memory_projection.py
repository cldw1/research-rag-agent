"""Replay stored long-memory state to measure projection coverage, no API calls."""

import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.evaluation.multi_agent import read,write
from src.evaluation.reference_protocol import jsonl,normalized_chunks
from src.storage.run_checkpoints import implementation_fingerprint
from scripts.summarize_reference_benchmark import checked_rows,memory_details


def main():
    historical=read(ROOT/'results/reference_benchmark.json')['experiments']['memory']
    if historical['status']!='completed':
        raise ValueError('A completed frozen memory experiment is required')
    run=Path(historical['run'])
    rows,_=checked_rows(run)
    chunks=normalized_chunks(jsonl(ROOT/'data/reference_protocol/upstream/corpus/chunks.jsonl'))
    current=memory_details(run,rows,chunks)
    report={'status':'completed','source_run':str(run),'source':implementation_fingerprint(),
            'measurement':'Replay identical stored answers/state; only prompt projection changes. Not new answer accuracy.',
            'previous':historical['memory_retention'],'current':current,'paid_model_calls':0}
    write(ROOT/'results/reference_memory_projection_v2.json',report)
    for arm,result in current.items():
        old=historical['memory_retention'][arm]['projected_reference_recall']
        print(f'{arm}: projection target recall {old:.2%} -> {result["projected_reference_recall"]:.2%}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
