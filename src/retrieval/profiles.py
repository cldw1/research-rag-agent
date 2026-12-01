"""Local retrieval settings independent of generation providers and credentials."""

from dataclasses import asdict, dataclass
from functools import lru_cache

from src.embedding import MODEL_NAME, MULTILINGUAL_MODEL, EMBEDDING_MODELS
from src.retrieval.cross_encoder import RerankPolicy


@lru_cache(maxsize=1)
def device_status():
    try:
        import torch
        available = bool(torch.cuda.is_available())
        return {'cuda_available': available, 'cuda_name': torch.cuda.get_device_name(0) if available else None}
    except (ImportError, RuntimeError, OSError):
        return {'cuda_available': False, 'cuda_name': None}


def resolve_device(device):
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Invalid local retrieval device')
    if device == 'cpu':
        return 'cpu'
    available = device_status()['cuda_available']
    if device == 'cuda' and not available:
        raise ValueError('当前 PyTorch 环境不支持 CUDA，请选择自动或 CPU')
    return 'cuda' if available else 'cpu'


@dataclass(frozen=True)
class RetrievalProfile:
    embedding_model: str = MODEL_NAME
    rerank: bool = False
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L6-v2'
    candidate_k: int = 30
    device: str = 'auto'

    def __post_init__(self):
        if self.embedding_model not in EMBEDDING_MODELS or self.device not in ('auto','cpu','cuda'):
            raise ValueError('Invalid retrieval configuration')
        self.rerank_policy('cpu')

    def rerank_policy(self, device):
        return RerankPolicy(enabled=self.rerank, model_name=self.reranker_model,
                            candidate_k=self.candidate_k, device=device)

    def to_dict(self):
        return asdict(self)


PRESETS = {
    'fast': RetrievalProfile(MODEL_NAME, False),
    'balanced': RetrievalProfile(MULTILINGUAL_MODEL, True, 'cross-encoder/ms-marco-MiniLM-L6-v2', 20),
    'quality': RetrievalProfile(MULTILINGUAL_MODEL, True, 'BAAI/bge-reranker-base', 40),
}
