"""Compare global retrieval on the pinned R100 corpus without paid model calls."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.evaluation.multi_agent import read, write
from src.evaluation.reference_protocol import build_retriever, jsonl, normalized_chunks, run_retrieval
from src.embedding import MODEL_NAME, MULTILINGUAL_MODEL
from src.retrieval.cross_encoder import MODEL_REVISIONS, RerankPolicy
from src.storage.artifacts import fingerprint
from src.storage.run_checkpoints import implementation_fingerprint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding',choices=['small','m3'],default='small')
    parser.add_argument('--reranker',choices=['none','minilm','base'],default='none')
    parser.add_argument('--download-models',action='store_true',help='Allow public model weights to be downloaded')
    args=parser.parse_args()
    data=ROOT/'data/reference_protocol/upstream'
    rows=jsonl(data/'eval/data/R.jsonl')
    chunks=normalized_chunks(jsonl(data/'corpus/chunks.jsonl'))
    model=MODEL_NAME if args.embedding=='small' else MULTILINGUAL_MODEL
    cache=ROOT/'data/reference_protocol'/('embedding_cache' if args.embedding=='small' else 'embedding_cache_m3')
    policy=None
    if args.reranker!='none':
        name='BAAI/bge-reranker-base' if args.reranker=='base' else 'cross-encoder/ms-marco-MiniLM-L6-v2'
        policy=RerankPolicy(enabled=True,model_name=name,candidate_k=40,fallback=False)
        if args.download_models:
            from sentence_transformers import CrossEncoder
            downloaded=CrossEncoder(name,device='cpu',max_length=512,revision=MODEL_REVISIONS[name],
                cache_folder=str(ROOT/'models/reranker_cache'),trust_remote_code=False)
            del downloaded
    identity={'source':implementation_fingerprint(),'script':fingerprint(Path(__file__).read_text(encoding='utf-8')),
              'embedding_model':model,'reranker':args.reranker,'dataset':fingerprint(rows),
              'corpus':fingerprint(chunks),'query_policy':'original query, no gold or reference answer in retrieval'}
    directory=ROOT/'data/reference_protocol/retrieval_v2'/fingerprint(identity)[:16]
    print('Index: '+str(cache),flush=True)
    retriever=build_retriever(chunks,cache,model_name=model,local_files_only=not args.download_models)
    modes=('dense','hybrid') if policy is None else ('dense','hybrid','hybrid_rerank')
    print('Evaluating R100 '+str(modes),flush=True)
    metrics=run_retrieval(rows,retriever,directory,modes=modes,rerank_policy=policy)
    old=read(ROOT/'results/reference_retrieval.json')['retrieval']
    report={'status':'completed','identity':identity,'metrics':metrics,'historical_baseline':old,
            'run':str(directory),'paid_model_calls':0}
    name='reference_retrieval_v2_'+args.embedding+'_'+args.reranker+'.json'
    write(directory/'summary.json',report)
    write(ROOT/'results'/name,report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
