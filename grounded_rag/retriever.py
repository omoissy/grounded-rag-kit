"""Retriever: BM25, dense, or hybrid (reciprocal rank fusion), with an optional cross-encoder rerank.

The index is plain files (chunks.json + vectors.npy), so there is no database to run.
Extension point: replace search(), or swap the numpy dot product for FAISS on big corpora.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from grounded_rag.chunker import Chunk
from grounded_rag.embed import Embedder
from grounded_rag.text import tokens

MODES = ("bm25", "dense", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    score: float  # final ranking score (RRF, BM25, cosine or reranker logit)
    dense: float  # cosine similarity to the query (a confidence feature)
    bm25: float
    rerank: float | None = None


def rrf(rankings: list[np.ndarray], n: int, k: int = 60) -> np.ndarray:
    fused = np.zeros(n)
    for order in rankings:
        fused[order] += 1.0 / (k + np.arange(1, len(order) + 1))
    return fused


class HybridRetriever:
    def __init__(self, embedder: Embedder, mode: str = "hybrid", reranker=None, candidates: int = 20):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.embedder, self.mode, self.reranker, self.candidates = embedder, mode, reranker, candidates
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 1), dtype=np.float32)
        self.bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk], vectors: np.ndarray | None = None) -> None:
        if not chunks:
            raise ValueError("No chunks to index. Add PDF, MD or TXT files to your docs folder.")
        self.chunks = chunks
        self.vectors = vectors if vectors is not None else self.embedder.encode_docs([c.text for c in chunks])
        self.bm25 = BM25Okapi([tokens(c.text) or ["_"] for c in chunks])

    def first_stage(self, query: str, expansion: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Scores for every chunk: (ranking score, dense cosine, bm25). expansion = HyDE text."""
        if self.bm25 is None:
            raise RuntimeError("Index is empty: call build() or load() first.")
        qv = self.embedder.encode_query(query)
        if expansion:
            qv = qv + self.embedder.encode_docs([expansion])[0]
            qv = qv / (np.linalg.norm(qv) or 1.0)
        dense = self.vectors @ qv
        lexical = self.bm25.get_scores(tokens(f"{query} {expansion}") or ["_"])
        if self.mode == "dense":
            return dense, dense, lexical
        if self.mode == "bm25":
            return lexical, dense, lexical
        return rrf([np.argsort(-dense), np.argsort(-lexical)], len(self.chunks)), dense, lexical

    def search(self, query: str, k: int = 4, expansion: str = "") -> list[Hit]:
        score, dense, lexical = self.first_stage(query, expansion)
        n = max(k, self.candidates) if self.reranker else k
        top = np.argsort(-score, kind="stable")[:n]
        hits = [Hit(self.chunks[i], float(score[i]), float(dense[i]), float(lexical[i])) for i in top]
        if self.reranker:
            for h, s in zip(hits, self.reranker.score(query, [h.chunk.text for h in hits]), strict=True):
                h.rerank = h.score = s
            hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def save(self, index_dir: str | Path, meta: dict) -> None:
        d = Path(index_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        (d / "meta.json").write_text(json.dumps(meta, indent=2))

    def load(self, index_dir: str | Path) -> dict:
        d = Path(index_dir)
        self.build(
            [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())], np.load(d / "vectors.npy")
        )
        return json.loads((d / "meta.json").read_text())
