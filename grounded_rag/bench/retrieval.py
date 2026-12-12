"""Retrieval studies: BEIR (public qrels) and the OSHA set (fact-level qrels), plus the chunking study."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from grounded_rag.bench.arms import HydeCache, parse_arm, rank
from grounded_rag.bench.ir import per_query
from grounded_rag.bench.stats import bootstrap_ci, holm, paired_test
from grounded_rag.chunker import Chunk, chunk_sections
from grounded_rag.evaluate import load_questions
from grounded_rag.loader import load_dir
from grounded_rag.retriever import HybridRetriever
from grounded_rag.text import normalize

METRICS = ("ndcg@10", "recall@5", "recall@10", "recall@100", "mrr@10")


# ---------- data ----------
def ensure_beir(name: str, url: str, sha256: str, cache: Path) -> Path:
    root = cache / name
    if not (root / "corpus.jsonl").exists():
        req = urllib.request.Request(url, headers={"User-Agent": "grounded-rag-kit-bench"})
        blob = urllib.request.urlopen(req, timeout=300).read()
        got = hashlib.sha256(blob).hexdigest()
        if got != sha256:
            raise RuntimeError(f"{name}: sha256 {got} != expected {sha256}")
        zipfile.ZipFile(io.BytesIO(blob)).extractall(cache)
    return root


def load_beir(root: Path, split: str):
    corpus = {}
    for line in (root / "corpus.jsonl").open():
        d = json.loads(line)
        corpus[d["_id"]] = f"{d.get('title', '')}. {d['text']}".strip(". ")
    queries = {json.loads(x)["_id"]: json.loads(x)["text"] for x in (root / "queries.jsonl").open()}
    qrels: dict[str, dict[str, int]] = {}
    for i, line in enumerate((root / "qrels" / f"{split}.tsv").open()):
        if i == 0 and line.startswith("query-id"):
            continue
        q, d, s = line.strip().split("\t")
        if int(s) > 0:
            qrels.setdefault(q, {})[d] = int(s)
    return corpus, {q: queries[q] for q in qrels}, qrels


# ---------- shared ----------
def summarize(pq: dict[str, dict[str, float]], qids: list[str], boot: int, seed: int) -> dict:
    out = {}
    for m in METRICS:
        mean, lo, hi = bootstrap_ci([pq[m][q] for q in qids], boot, seed)
        out[m] = {"mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
    out["n"] = len(qids)
    return out


def to_dicts(run: dict[str, list[str]], qrels) -> dict[str, dict[str, float]]:
    qids = sorted(run)
    vals = per_query(run, qrels)
    return {m: dict(zip(qids, vals[m], strict=True)) for m in METRICS}


def compare(per: dict, pairs: list[list[str]], qids_for, boot: int, perm: int, seed: int, metric="ndcg@10"):
    rows = []
    for a, b in pairs:
        if a not in per or b not in per:
            continue
        qids = sorted(set(qids_for(a)) & set(qids_for(b)))
        t = paired_test(
            [per[a][metric][q] for q in qids], [per[b][metric][q] for q in qids], perm, boot, seed
        )
        rows.append(
            {
                "a": a,
                "b": b,
                "metric": metric,
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()},
            }
        )
    for r, p in zip(rows, holm([r["p"] for r in rows]), strict=True):
        r["p_holm"] = round(p, 4)
    return rows


def latency_summary(ms: list[float]) -> dict:
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
        "n": len(ms),
    }


def run_arms(retriever, queries, qrels, arms, reranker, candidates, hyde, hyde_qids, depth=100):
    per, lat, qsets = {}, {}, {}
    for arm in arms:
        qs = {q: queries[q] for q in (hyde_qids if parse_arm(arm)["hyde"] else sorted(queries))}
        print(f"    arm {arm}: {len(qs)} queries", flush=True)
        run, ms = rank(retriever, arm, qs, depth, reranker, candidates, hyde)
        per[arm], lat[arm], qsets[arm] = to_dicts(run, qrels), latency_summary(ms), sorted(qs)
    return per, lat, qsets


# ---------- BEIR ----------
def beir_study(bc: dict, ctx) -> dict:
    root = ensure_beir(bc["dataset"], bc["url"], bc["sha256"], ctx.cache)
    corpus, queries, qrels = load_beir(root, bc["split"])
    rng = np.random.default_rng(ctx.seed)
    qids = sorted(queries)
    if bc.get("max_queries"):
        qids = sorted(rng.choice(qids, bc["max_queries"], replace=False).tolist())
    queries = {q: queries[q] for q in qids}
    hyde_qids = sorted(
        np.random.default_rng(ctx.seed)
        .choice(qids, min(bc["hyde_subset"], len(qids)), replace=False)
        .tolist()
    )
    chunks = [Chunk(d, d, "abstract", t) for d, t in corpus.items()]
    vec_path = ctx.cache / f"{bc['dataset']}_{ctx.embedder.name.replace('/', '_')}.npy"
    if vec_path.exists():
        vectors = np.load(vec_path)
    else:
        vectors = ctx.embedder.encode_docs([c.text for c in chunks])
        np.save(vec_path, vectors)
    retriever = HybridRetriever(ctx.embedder)
    retriever.build(chunks, vectors)
    hyde = (
        HydeCache(ctx.cache / f"hyde_{bc['dataset']}.json", ctx.generator(ctx.base.llm_model))
        if any("hyde" in a for a in bc["arms"])
        else None
    )
    per, lat, qsets = run_arms(
        retriever, queries, qrels, bc["arms"], ctx.reranker, bc["rerank_candidates"], hyde, hyde_qids
    )
    summary = {a: summarize(per[a], qsets[a], ctx.boot, ctx.seed) for a in per}
    subset = {a: summarize(per[a], hyde_qids, ctx.boot, ctx.seed) for a in per}
    return {
        "dataset": bc["dataset"],
        "split": bc["split"],
        "n_docs": len(corpus),
        "n_queries": len(qids),
        "hyde_subset": len(hyde_qids),
        "hyde_qids": hyde_qids,
        "summary": summary,
        "summary_hyde_subset": subset,
        "comparisons": compare(per, bc["compare"], lambda a: qsets[a], ctx.boot, ctx.perm, ctx.seed),
        "latency": lat,
        "hyde_generation": latency_summary(hyde.latencies()) if hyde else None,
        "per_query": per,
    }


# ---------- OSHA ----------
def osha_qrels(questions: list[dict], chunks: list[Chunk]) -> dict[str, dict[str, int]]:
    """A chunk is relevant if it comes from an expected source file and contains a key fact.
    If no chunk qualifies (fact split across chunks), every chunk of the expected source counts."""
    qrels = {}
    for q in questions:
        alts = [normalize(a) for g in q["key_facts"] for a in g]
        src = [c for c in chunks if c.source in q["sources"]]
        rel = {c.id: 1 for c in src if any(a in normalize(c.text) for a in alts)}
        qrels[q["id"]] = rel or {c.id: 1 for c in src}
    return qrels


def osha_retrieval_study(oc: dict, ctx) -> dict:
    qs = [q for q in load_questions(oc["questions"], "all") if q["answerable"]]
    cfg = ctx.base
    chunks = chunk_sections(
        load_dir(cfg.docs_dir), cfg.chunk_words, cfg.chunk_overlap, cfg.chunker, ctx.embedder
    )
    retriever = HybridRetriever(ctx.embedder)
    retriever.build(chunks)
    qrels = osha_qrels(qs, chunks)
    queries = {q["id"]: q["question"] for q in qs}
    split = {q["id"]: q["split"] for q in qs}
    hyde = HydeCache(ctx.cache / "hyde_osha.json", ctx.generator(cfg.llm_model))
    per, lat, qsets = run_arms(
        retriever,
        queries,
        qrels,
        oc["retrieval_arms"],
        ctx.reranker,
        cfg.rerank_candidates,
        hyde,
        sorted(queries),
        depth=len(chunks),
    )
    by_split = {
        s: {a: summarize(per[a], [q for q in qsets[a] if split[q] == s], ctx.boot, ctx.seed) for a in per}
        for s in ("dev", "test")
    }
    test_ids = [q for q in sorted(queries) if split[q] == "test"]
    return {
        "n_chunks": len(chunks),
        "chunker": f"{cfg.chunker}-{cfg.chunk_words}",
        "summary": by_split,
        "comparisons_test": compare(per, oc["compare"], lambda a: test_ids, ctx.boot, ctx.perm, ctx.seed),
        "latency": lat,
        "hyde_generation": latency_summary(hyde.latencies()),
        "per_query": per,
    }


def chunking_study(oc: dict, ctx) -> dict:
    qs = [q for q in load_questions(oc["questions"], "all") if q["answerable"]]
    queries = {q["id"]: q["question"] for q in qs}
    split = {q["id"]: q["split"] for q in qs}
    sections = load_dir(ctx.base.docs_dir)
    rows = []
    for strategy in oc["chunking"]["strategies"]:
        for size in oc["chunking"]["sizes"]:
            overlap = size // 4
            chunks = chunk_sections(sections, size, overlap, strategy, ctx.embedder)
            r = HybridRetriever(ctx.embedder)
            r.build(chunks)
            qrels = osha_qrels(qs, chunks)
            run, _ = rank(r, "hybrid", queries, len(chunks))
            per = to_dicts(run, qrels)
            row = {
                "strategy": strategy,
                "size": size,
                "overlap": overlap,
                "n_chunks": len(chunks),
                "mean_words": round(float(np.mean([len(c.text.split()) for c in chunks])), 1),
            }
            for s in ("dev", "test"):
                row[s] = summarize(per, [q for q in sorted(queries) if split[q] == s], ctx.boot, ctx.seed)
            rows.append(row)
            print(
                f"    chunking {strategy}-{size}: dev nDCG@10 {row['dev']['ndcg@10']['mean']:.3f}", flush=True
            )
    best = max(rows, key=lambda r: (r["dev"]["ndcg@10"]["mean"], r["dev"]["recall@5"]["mean"]))
    return {
        "rows": rows,
        "selected_on_dev": {"strategy": best["strategy"], "size": best["size"]},
        "note": "Recall uses fact-level qrels; chunks of different sizes see different qrels, so compare nDCG/MRR with care.",
    }
