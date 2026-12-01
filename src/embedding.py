"""One local embedding resource configuration, separate from generation models."""

from pathlib import Path
import os

from src.ingestion.structured_chunker import ModelTokenCounter
from src.storage.embedding_profile import EmbeddingProfile


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MULTILINGUAL_MODEL = "BAAI/bge-m3"
EMBEDDING_MODELS = (MODEL_NAME, MULTILINGUAL_MODEL)


def load_embedding_resources(*, local_files_only=False, model_name=None, device='cpu'):
    from sentence_transformers import SentenceTransformer

    model_name = model_name or os.environ.get('RAG_EMBEDDING_MODEL') or MODEL_NAME
    if model_name not in EMBEDDING_MODELS:
        raise ValueError('Unsupported embedding model; select BGE-small or BGE-M3')
    root = Path(__file__).resolve().parents[1]
    from src.retrieval.profiles import resolve_device
    model = SentenceTransformer(model_name, device=resolve_device(device), cache_folder=str(root / "models" / "embedding_cache"),
                               local_files_only=local_files_only, trust_remote_code=False)
    # Keep CPU memory bounded even though BGE-M3 supports 8192 tokens.
    if model_name == MULTILINGUAL_MODEL:
        model.max_seq_length = min(model.max_seq_length, 1024)
    model.rag_embedding_name = model_name
    counter = ModelTokenCounter(model.tokenizer, model_name)
    profile = EmbeddingProfile.from_model(model, counter, model_name)
    return model, counter, profile


def semantic_query_text(model, query, lexical_query=None):
    """Match the embedding family's query contract; translations are retrieval hints only."""
    from src.retrieval.uploaded_pdf_retriever import QUERY_PREFIX
    if getattr(model, 'rag_embedding_name', MODEL_NAME) == MULTILINGUAL_MODEL:
        return query
    return QUERY_PREFIX + (lexical_query or query)
