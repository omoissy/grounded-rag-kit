"""Retrieval arms shared by the BEIR and OSHA studies: bm25 | dense | hybrid, + rerank, + hyde."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from grounded_rag.retriever import HybridRetriever


def parse_arm(arm: str) -> dict:
    parts = arm.split("+")
    return {"mode": parts[0], "rerank": "rerank" in parts, "hyde": "hyde" in parts}


class HydeCache:
    """Hypothetical passages are cached per (model, query) so reruns are exact and cheap."""

    def __init__(self, path: Path, generator):
        self.path, self.gen = path, generator
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def get(self, qid: str, text: str) -> str:
        key = f"{self.gen.name}::{qid}"
        if key not in self.data:
            t0 = time.perf_counter()
            hypo = self.gen.hypothetical(text)
            self.data[key] = {"text": hypo, "ms": round((time.perf_counter() - t0) * 1000, 1)}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1))
        return self.data[key]["text"]

    def latencies(self) -> list[float]:
        return [v["ms"] for k, v in self.data.items() if k.startswith(f"{self.gen.name}::")]


def rank(
    retriever: HybridRetriever,
    arm: str,
    queries: dict[str, str],
    depth: int,
    reranker=None,
    candidates: int = 50,
    hyde: HydeCache | None = None,
) -> tuple[dict[str, list[str]], list[float]]:
    """Return ({qid: ranked chunk ids}, per-query latency ms, excluding the cached HyDE generation)."""
    spec = parse_arm(arm)
    retriever.mode = spec["mode"]
    ids = [c.id for c in retriever.chunks]
    run, lat = {}, []
    for qid in sorted(queries):
        expansion = hyde.get(qid, queries[qid]) if spec["hyde"] else ""
        t0 = time.perf_counter()
        score, _, _ = retriever.first_stage(queries[qid], expansion)
        order = list(np.argsort(-score, kind="stable")[:depth])
        if spec["rerank"]:
            head = order[:candidates]
            s = reranker.score(queries[qid], [retriever.chunks[i].text for i in head])
            order = [head[i] for i in np.argsort(-np.asarray(s), kind="stable")] + order[candidates:]
        lat.append((time.perf_counter() - t0) * 1000)
        run[qid] = [ids[i] for i in order]
    return run, lat
