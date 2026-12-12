"""Chunkers: split loaded sections into retrievable chunks. Every chunk keeps its section's locator.

Strategies (compared in docs/REPORT.md):
  fixed      overlapping word windows
  recursive  pack whole sentences up to the size limit, carrying the last sentence as overlap
  semantic   pack sentences, but also break where adjacent-sentence embedding similarity drops

Extension point: add a function with the same signature and register it in STRATEGIES.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from grounded_rag.loader import Section
from grounded_rag.text import sentences


@dataclass
class Chunk:
    id: str
    source: str
    locator: str
    text: str


def fixed_chunks(sec: Section, size: int, overlap: int, **_) -> list[str]:
    words = sec.text.split()
    step = size - overlap
    return [" ".join(words[s : s + size]) for s in range(0, max(len(words) - overlap, 1), step)]


def _pack(sents: list[str], size: int, breaks: set[int] | None = None) -> list[str]:
    out, cur, n = [], [], 0
    for i, s in enumerate(sents):
        w = len(s.split())
        if cur and (n + w > size or (breaks and i in breaks)):
            out.append(" ".join(cur))
            cur, n = ([cur[-1]], len(cur[-1].split())) if not (breaks and i in breaks) else ([], 0)
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def recursive_chunks(sec: Section, size: int, overlap: int, **_) -> list[str]:
    sents = [p for s in sentences(sec.text) for p in (fixed_chunks(Section("", "", s), size, overlap))]
    return _pack(sents, size)


def semantic_chunks(sec: Section, size: int, overlap: int, embedder=None, **_) -> list[str]:
    sents = sentences(sec.text)
    if embedder is None or len(sents) < 3:
        return recursive_chunks(sec, size, overlap)
    v = embedder.encode_docs(sents)
    sims = (v[:-1] * v[1:]).sum(axis=1)
    cut = float(np.percentile(sims, 20))  # bottom 20% of adjacent similarities = topic shifts
    breaks = {i + 1 for i, s in enumerate(sims) if s <= cut}
    return _pack(sents, size, breaks)


STRATEGIES: dict[str, Callable[..., list[str]]] = {
    "fixed": fixed_chunks,
    "recursive": recursive_chunks,
    "semantic": semantic_chunks,
}


def chunk_sections(
    sections: list[Section], size: int = 120, overlap: int = 30, strategy: str = "fixed", embedder=None
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunker {strategy!r}; choose from {sorted(STRATEGIES)}")
    chunks: list[Chunk] = []
    for sec in sections:
        for n, text in enumerate(STRATEGIES[strategy](sec, size, overlap, embedder=embedder)):
            chunks.append(Chunk(f"{sec.source}#{sec.locator}#{n}", sec.source, sec.locator, text))
    return chunks
