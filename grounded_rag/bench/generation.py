"""Generation study on the OSHA set: correctness, NLI groundedness, citation precision/recall, per arm."""

from __future__ import annotations

import json

import numpy as np

from grounded_rag.bench.stats import bootstrap_ci, holm, paired_test
from grounded_rag.evaluate import answer_row, load_questions
from grounded_rag.guardrail import PRIOR, Guardrail
from grounded_rag.pipeline import RAG


def run_arm(arm: dict, questions: list[dict], ctx) -> list[dict]:
    """Answer every dev+test question with one arm. Rows are cached, so an interrupted bench resumes."""
    path = ctx.cache / f"gen_{arm['name']}.jsonl"
    done = (
        {json.loads(x)["id"]: json.loads(x) for x in path.read_text().splitlines()} if path.exists() else {}
    )
    overrides = {k: v for k, v in arm.items() if k != "name"}
    cfg = ctx.base.replace(**overrides, index_dir=str(ctx.cache / f"index_{arm['name']}"))
    gen = ctx.generator(cfg.llm_model, cfg.llm_dtype) if cfg.generator == "hf" else None
    rag = RAG(
        cfg,
        embedder=ctx.embedder,
        generator=gen,
        guardrail=Guardrail(PRIOR),
        reranker=ctx.reranker if cfg.reranker else None,
        verifier=ctx.verifier,
    )
    rag.retriever.reranker = ctx.reranker if cfg.reranker else None
    rag.index()
    with path.open("a") as fh:
        for q in questions:
            if q["id"] in done:
                continue
            row = answer_row(q, rag.ask(q["question"]))
            done[q["id"]] = row
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                f"    {arm['name']:<18} {q['id']:<20} {'ok ' if row['raw_correct'] else '-- '}"
                f"{row['spans'].get('ask', 0) / 1000:5.1f}s",
                flush=True,
            )
    return [done[q["id"]] for q in questions]


def arm_metrics(rows: list[dict], ctx) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    spoke = [r for r in ans if not r["features"]["model_abstained"]]
    ver = [r for r in spoke if r["verification"]]

    def ci(vals):
        m, lo, hi = bootstrap_ci(vals, ctx.boot, ctx.seed)
        return {"mean": round(m, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": len(vals)}

    return {
        "answer_correctness": ci([r["raw_correct"] for r in ans]),
        "citation_file_accuracy": ci(
            [bool({c["source"] for c in r["citations"]} & set(r.get("sources", []))) for r in spoke]
        )
        if spoke and "sources" in spoke[0]
        else None,
        "groundedness": ci([r["verification"]["groundedness"] for r in ver]),
        "citation_precision": ci([r["verification"]["citation_precision"] for r in ver]),
        "citation_recall": ci([r["verification"]["citation_recall"] for r in ver]),
        "model_abstain_on_unanswerable": ci([r["features"]["model_abstained"] for r in una]),
        "model_abstain_on_answerable": ci([r["features"]["model_abstained"] for r in ans]),
        "latency_ms": {
            k: {"p50": round(float(np.percentile(v, 50)), 1), "p95": round(float(np.percentile(v, 95)), 1)}
            for k in ("retrieve", "generate", "verify", "ask")
            if (v := [r["spans"][k] for r in rows if k in r["spans"]])
        },
    }


def generation_study(oc: dict, ctx) -> dict:
    questions = load_questions(oc["questions"], "all")
    src = {q["id"]: q["sources"] for q in questions}
    rows_by_arm = {}
    for arm in oc["generation_arms"]:
        print(f"  generation arm {arm['name']}", flush=True)
        rows = run_arm(arm, questions, ctx)
        for r in rows:
            r["sources"] = src[r["id"]]
        rows_by_arm[arm["name"]] = rows
    test = {a: [r for r in rows if r["split"] == "test"] for a, rows in rows_by_arm.items()}
    comps = []
    for a, b in oc["generation_compare"]:
        ra = [r["raw_correct"] for r in test[a] if r["answerable"]]
        rb = [r["raw_correct"] for r in test[b] if r["answerable"]]
        t = paired_test(ra, rb, ctx.perm, ctx.boot, ctx.seed)
        comps.append(
            {"a": a, "b": b, "metric": "answer_correctness", **{k: round(v, 4) for k, v in t.items()}}
        )
    for c, p in zip(comps, holm([c["p"] for c in comps]), strict=True):
        c["p_holm"] = round(p, 4)
    return {
        "arms": {
            arm["name"]: {"config": arm, "test": arm_metrics(test[arm["name"]], ctx)}
            for arm in oc["generation_arms"]
        },
        "comparisons_test": comps,
        "rows": rows_by_arm,
    }
