"""Embedders. Extension point: anything with encode_docs/encode_query returning L2-normalized rows."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from grounded_rag.text import tokens

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str

    def encode_docs(self, texts: list[str]) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Free, local, CPU-friendly. Default: BAAI/bge-small-en-v1.5 (33M params)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model, device="cpu")
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32).astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_docs([self.query_prefix + text])[0]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. No downloads; used by tests and CI."""

    def __init__(self, dim: int = 512):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def make_embedder(kind: str, model: str) -> Embedder:
    if kind == "st":
        return SentenceTransformerEmbedder(model)
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown embedder: {kind!r} (use 'st' or 'hash')")
