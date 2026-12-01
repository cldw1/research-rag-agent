"""Prepare or verify the selected local retrieval model caches without generation calls."""

import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.embedding import load_embedding_resources
from src.retrieval.profiles import PRESETS, resolve_device, device_status
from src.retrieval.cross_encoder import MODEL_REVISIONS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset',choices=PRESETS,default='quality')
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--download',action='store_true',help='Explicitly allow public weight downloads')
    args=parser.parse_args()
    profile=PRESETS[args.preset]
    device=resolve_device(args.device)
    model,_,identity=load_embedding_resources(model_name=profile.embedding_model,device=device,local_files_only=not args.download)
    vectors=model.encode(['research methods'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    del model
    result={'device':device,**device_status(),'embedding':identity.to_dict(),'embedding_shape':list(vectors.shape)}
    if profile.rerank:
        from sentence_transformers import CrossEncoder
        scorer=CrossEncoder(profile.reranker_model,device=device,max_length=512,revision=MODEL_REVISIONS[profile.reranker_model],
                           cache_folder=str(ROOT/'models/reranker_cache'),local_files_only=not args.download,trust_remote_code=False)
        scores=scorer.predict([('research methods','This study compares methods.')],show_progress_bar=False)
        result['reranker']={'model':profile.reranker_model,'score_count':len(scores)}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
