"""Standard IR metrics per query: nDCG@k (graded, BEIR-style), Recall@k, MRR@k."""

from __future__ import annotations

import math


def ndcg_at_k(ranked: list[str], qrel: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** qrel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], qrel: dict[str, int], k: int) -> float:
    rel = {d for d, g in qrel.items() if g > 0}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def mrr_at_k(ranked: list[str], qrel: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if qrel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def per_query(
    run: dict[str, list[str]], qrels: dict[str, dict[str, int]], ks=(5, 10, 100)
) -> dict[str, list[float]]:
    qids = sorted(run)
    out = {
        "ndcg@10": [ndcg_at_k(run[q], qrels[q], 10) for q in qids],
        "mrr@10": [mrr_at_k(run[q], qrels[q]) for q in qids],
    }
    for k in ks:
        out[f"recall@{k}"] = [recall_at_k(run[q], qrels[q], k) for q in qids]
    return out
