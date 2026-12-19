"""Embeddings. Default: BAAI/bge-small-en-v1.5 via fastembed (ONNX, runs locally on CPU, 384-dim).

Resume text never leaves the server for search. `hash` backend is a deterministic stand-in
for tests / offline demos (no semantic meaning - do not use for real ranking).
"""
import hashlib
from functools import lru_cache

import numpy as np

from app.config import get_settings

# bge models recommend this prefix on the *query* side for retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    model_version: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder(Embedder):
    def __init__(self, model_name: str, dim: int):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir=get_settings().model_cache_dir)
        self.model_version = model_name
        self.dim = dim

    @staticmethod
    def _norm(v) -> list[float]:
        v = np.asarray(v, dtype=np.float32)
        return (v / (np.linalg.norm(v) or 1.0)).tolist()

    def embed_documents(self, texts):
        return [self._norm(v) for v in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text):
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_version.lower() else ""
        return self._norm(next(iter(self._model.embed([prefix + text]))))


class HashEmbedder(Embedder):
    """Bag-of-words hashed into `dim` buckets, L2-normalised. Deterministic, offline."""

    def __init__(self, dim: int):
        self.dim = dim
        self.model_version = f"hash-bow-{dim}"

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            tok = "".join(ch for ch in tok if ch.isalnum())
            if tok:
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    if s.embedding_backend == "hash":
        return HashEmbedder(s.embedding_dim)
    return FastEmbedder(s.embedding_model, s.embedding_dim)
