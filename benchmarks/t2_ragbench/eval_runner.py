"""End-to-end 6-arm financial table RAG benchmark runner for G4KMU/t2-ragbench.

Runs:
  1. Retrieval benchmark across all 6 arms (bm25, dense, hybrid, hybrid_rerank,
     late_interaction, vectorless_tree) with bootstrap 95% CIs and paired
     permutation + McNemar significance tests (Holm-Bonferroni adjusted).
  2. Grounded generation + NLI/citation verification + financial numeric verification +
     abstention calibration on answerable & unanswerable table questions using
     free open local models (Qwen2.5-0.5B-Instruct + DeBERTa-v3 NLI).
  3. Exports reproducible artifacts to results/t2_ragbench/ and site/t2_ragbench.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.t2_ragbench.loader import BenchmarkQuestion, FinancialDocument, load_t2_ragbench
from benchmarks.t2_ragbench.retrievers import ARM_NAMES, RetrievalHit, SixArmRetrieverSuite
from benchmarks.t2_ragbench.stats import compare_arms, holm, summarize_metric
from benchmarks.t2_ragbench.verifier import (
    abstention_metrics,
    check_table_intact,
    numeric_grounding,
    numeric_match,
)
from grounded_rag.chunker import Chunk
from grounded_rag.generator import HFGenerator
from grounded_rag.guardrail import Guardrail, lexical_support, model_abstained
from grounded_rag.nli import NLIVerifier
from grounded_rag.retriever import Hit

KEY_PAIRS: list[tuple[str, str]] = [
    ("vectorless_tree", "dense"),
    ("vectorless_tree", "bm25"),
    ("vectorless_tree", "hybrid"),
    ("vectorless_tree", "hybrid_rerank"),
    ("vectorless_tree", "late_interaction"),
    ("hybrid_rerank", "dense"),
    ("late_interaction", "dense"),
    ("hybrid", "bm25"),
]

GEN_ARMS: tuple[str, ...] = ("dense", "hybrid_rerank", "vectorless_tree")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _to_pipeline_hits(hits: list[RetrievalHit]) -> list[Hit]:
    out: list[Hit] = []
    for h in hits:
        ch = Chunk(
            id=h.passage.passage_id,
            source=h.passage.doc_id,
            locator=h.passage.locator,
            text=h.passage.text,
        )
        out.append(Hit(chunk=ch, score=h.score, dense=h.score, bm25=0.0))
    return out


def _extract_cited_indices(answer: str, n_ctx: int) -> list[int]:
    found = [int(m) for m in re.findall(r"\[(\d+)\]", answer or "")]
    return sorted({i for i in found if 1 <= i <= n_ctx})


def _precompute_token_cache(suite: SixArmRetrieverSuite) -> float:
    t0 = time.perf_counter()
    for p in suite.passages:
        suite._get_doc_tokens(p)
    return round(time.perf_counter() - t0, 2)


def evaluate_retrieval(
    suite: SixArmRetrieverSuite,
    questions: list[BenchmarkQuestion],
    doc_map: dict[str, FinancialDocument],
    k: int = 5,
    n_boot: int = 1000,
    n_perm: int = 5000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    per_arm_records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_NAMES}
    per_question_rows: list[dict[str, Any]] = []

    for q in questions:
        gold_doc = doc_map[q.doc_id]
        q_row: dict[str, Any] = {
            "question_id": q.question_id,
            "subset": q.subset,
            "doc_id": q.doc_id,
            "company_name": q.company_name,
            "report_year": q.report_year,
            "question": q.question,
            "answerable": True,
            "program_answer": q.program_answer,
            "original_answer": q.original_answer,
            "arms": {},
        }
        for arm in ARM_NAMES:
            t0 = time.perf_counter()
            hits = suite.search(arm, q.question, k=k)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            doc_ids = [h.passage.doc_id for h in hits]
            texts = [h.passage.text for h in hits]
            r1 = 1.0 if (doc_ids[:1] and q.doc_id in doc_ids[:1]) else 0.0
            r3 = 1.0 if q.doc_id in doc_ids[:3] else 0.0
            r5 = 1.0 if q.doc_id in doc_ids[:5] else 0.0
            mrr5 = 0.0
            for rank_i, did in enumerate(doc_ids[:5], 1):
                if did == q.doc_id:
                    mrr5 = 1.0 / rank_i
                    break
            ti1 = 1.0 if check_table_intact(texts[:1], gold_doc) else 0.0
            ti5 = 1.0 if check_table_intact(texts[:5], gold_doc) else 0.0

            rec = {
                "question_id": q.question_id,
                "subset": q.subset,
                "recall_at_1": r1,
                "recall_at_3": r3,
                "recall_at_5": r5,
                "mrr_at_5": round(mrr5, 4),
                "table_intact_at_1": ti1,
                "table_intact_at_5": ti5,
                "latency_ms": round(latency_ms, 2),
                "top_doc_ids": doc_ids,
                "top_hit_locator": hits[0].passage.locator if hits else "",
                "top_hit_kind": hits[0].passage.kind if hits else "",
                "top_hit_score": hits[0].score if hits else 0.0,
                "top_hit_snippet": (hits[0].passage.text[:480] if hits else ""),
            }
            per_arm_records[arm].append(rec)
            q_row["arms"][arm] = rec
        per_question_rows.append(q_row)

    # Summarize per-arm metrics with 95% bootstrap CIs
    arm_summary: dict[str, Any] = {}
    for arm in ARM_NAMES:
        recs = per_arm_records[arm]
        latencies = [r["latency_ms"] for r in recs]
        subsets_out: dict[str, Any] = {}
        for sub in sorted({r["subset"] for r in recs}):
            srecs = [r for r in recs if r["subset"] == sub]
            subsets_out[sub] = {
                "n": len(srecs),
                "recall_at_1": summarize_metric([r["recall_at_1"] for r in srecs], n_boot=n_boot, seed=seed),
                "recall_at_5": summarize_metric([r["recall_at_5"] for r in srecs], n_boot=n_boot, seed=seed),
                "mrr_at_5": summarize_metric([r["mrr_at_5"] for r in srecs], n_boot=n_boot, seed=seed),
                "table_intact_at_5": summarize_metric(
                    [r["table_intact_at_5"] for r in srecs], n_boot=n_boot, seed=seed
                ),
            }
        arm_summary[arm] = {
            "n": len(recs),
            "recall_at_1": summarize_metric([r["recall_at_1"] for r in recs], n_boot=n_boot, seed=seed),
            "recall_at_3": summarize_metric([r["recall_at_3"] for r in recs], n_boot=n_boot, seed=seed),
            "recall_at_5": summarize_metric([r["recall_at_5"] for r in recs], n_boot=n_boot, seed=seed),
            "mrr_at_5": summarize_metric([r["mrr_at_5"] for r in recs], n_boot=n_boot, seed=seed),
            "table_intact_at_1": summarize_metric(
                [r["table_intact_at_1"] for r in recs], n_boot=n_boot, seed=seed
            ),
            "table_intact_at_5": summarize_metric(
                [r["table_intact_at_5"] for r in recs], n_boot=n_boot, seed=seed
            ),
            "latency_p50_ms": round(float(np.median(latencies)), 2),
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "by_subset": subsets_out,
        }

    # Paired significance tests (Holm-Bonferroni adjusted per metric family)
    paired_out: dict[str, list[dict[str, Any]]] = {}
    for metric_name, is_binary in (
        ("recall_at_1", True),
        ("recall_at_5", True),
        ("mrr_at_5", False),
        ("table_intact_at_5", True),
    ):
        rows: list[dict[str, Any]] = []
        for a, b in KEY_PAIRS:
            sa = [r[metric_name] for r in per_arm_records[a]]
            sb = [r[metric_name] for r in per_arm_records[b]]
            rows.append(compare_arms(a, b, sa, sb, binary=is_binary, n_perm=n_perm, n_boot=n_boot, seed=seed))
        adj_perm = holm([r["p_perm"] for r in rows])
        for r, ap in zip(rows, adj_perm, strict=True):
            r["p_perm_holm"] = round(ap, 6)
        if is_binary:
            adj_mc = holm([r["p_mcnemar"] for r in rows])
            for r, am in zip(rows, adj_mc, strict=True):
                r["p_mcnemar_holm"] = round(am, 6)
        paired_out[metric_name] = rows

    return arm_summary, per_question_rows, paired_out


def evaluate_generation_and_verification(
    suite: SixArmRetrieverSuite,
    answerable: list[BenchmarkQuestion],
    unanswerable: list[BenchmarkQuestion],
    doc_map: dict[str, FinancialDocument],
    arms: tuple[str, ...] = GEN_ARMS,
    gen_per_subset: int = 10,
    llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    calibration_path: str = "configs/calibration.json",
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Run grounded generation + NLI + numeric verification + abstention calibration on free CPU models."""
    # Stratified sample of answerable questions (gen_per_subset per subset) + all unanswerable
    selected_ans: list[BenchmarkQuestion] = []
    for sub in ("FinQA", "ConvFinQA", "TAT-DQA"):
        sub_qs = [q for q in answerable if q.subset == sub][:gen_per_subset]
        selected_ans.extend(sub_qs)
    eval_qs = selected_ans + list(unanswerable)

    generator = HFGenerator(model=llm_model, max_new_tokens=96, num_threads=4, dtype="float32")
    nli = NLIVerifier(model=nli_model)
    guardrail = Guardrail.from_file(calibration_path)

    gen_summary: dict[str, Any] = {}
    gen_records_by_arm: dict[str, list[dict[str, Any]]] = {}

    for arm in arms:
        records: list[dict[str, Any]] = []
        for q in eval_qs:
            t0 = time.perf_counter()
            hits = suite.search(arm, q.question, k=3)
            # Keep context bounded for 0.5B CPU generation while preserving whole top table
            trimmed_hits: list[RetrievalHit] = []
            for h in hits:
                max_chars = 1600 if h.passage.kind == "table" else 900
                p = h.passage
                if len(p.text) > max_chars:
                    from benchmarks.t2_ragbench.retrievers import Passage

                    p = Passage(p.passage_id, p.doc_id, p.locator, p.text[:max_chars], p.kind)
                trimmed_hits.append(RetrievalHit(p, h.score, h.rank))

            pipe_hits = _to_pipeline_hits(trimmed_hits)
            raw_answer = generator.generate(q.question, pipe_hits)
            contexts = [h.passage.text for h in trimmed_hits]
            cited = _extract_cited_indices(raw_answer, len(contexts)) or ([1] if contexts else [])
            abstained_by_model = model_abstained(raw_answer)

            if abstained_by_model:
                nli_res = {
                    "groundedness": 0.0,
                    "citation_recall": 0.0,
                    "citation_precision": 0.0,
                    "claims": [],
                }
                lex = 0.0
                num_grd = 0.0
            else:
                nli_res = nli.verify(raw_answer, contexts, cited)
                cited_ctx = [contexts[i - 1] for i in cited if 1 <= i <= len(contexts)] or contexts[:1]
                lex = lexical_support(raw_answer, cited_ctx)
                num_grd = numeric_grounding(raw_answer, cited_ctx)

            # Compute normalized retrieval signal for the guardrail
            if arm == "dense":
                ret_sig = max(0.0, min(1.0, hits[0].score if hits else 0.0))
                rer_sig = 0.5
            elif arm == "hybrid_rerank":
                # Also measure dense cosine of top hit so guardrail scale matches calibration
                q_vec = suite.embedder.encode_query(q.question)
                top_vec = (
                    suite.embedder.encode_docs([hits[0].passage.text])[0] if hits else np.zeros_like(q_vec)
                )
                ret_sig = max(0.0, min(1.0, float(q_vec @ top_vec)))
                rer_sig = max(0.0, min(1.0, hits[0].score if hits else 0.5))
            else:
                # vectorless_tree: score is already normalized in [0, ~1.14]
                ret_sig = max(0.0, min(1.0, hits[0].score if hits else 0.0))
                rer_sig = 0.5

            features = {
                "retrieval": round(ret_sig, 4),
                "rerank": round(rer_sig, 4),
                "grounded": round(float(nli_res["groundedness"]), 4),
                "lexical": round(float(lex), 4),
                "model_abstained": abstained_by_model,
            }
            verdict = guardrail.check(features)
            total_s = round(time.perf_counter() - t0, 2)

            num_ok = (
                numeric_match(raw_answer, q.program_answer, q.original_answer)
                if (q.answerable and not verdict.abstain)
                else False
            )
            gold_doc = doc_map.get(q.doc_id)
            t_intact = check_table_intact([h.passage.text for h in hits], gold_doc) if gold_doc else False

            records.append(
                {
                    "question_id": q.question_id,
                    "subset": q.subset,
                    "question": q.question,
                    "answerable": q.answerable,
                    "gold_doc_id": q.doc_id,
                    "retrieved_gold_in_top3": q.doc_id in [h.passage.doc_id for h in hits],
                    "table_intact_top3": t_intact,
                    "program_answer": q.program_answer,
                    "original_answer": q.original_answer,
                    "raw_answer": raw_answer,
                    "abstained": verdict.abstain,
                    "confidence": verdict.confidence,
                    "reasons": verdict.reasons,
                    "numeric_match": num_ok,
                    "numeric_grounding": num_grd,
                    "nli_groundedness": nli_res["groundedness"],
                    "citation_recall": nli_res["citation_recall"],
                    "citation_precision": nli_res["citation_precision"],
                    "latency_s": total_s,
                    "top_passage_locator": hits[0].passage.locator if hits else "",
                    "top_passage_kind": hits[0].passage.kind if hits else "",
                    "top_passage_snippet": hits[0].passage.text[:900] if hits else "",
                }
            )

        ans_recs = [r for r in records if r["answerable"]]
        answered_ans = [r for r in ans_recs if not r["abstained"]]
        abst = abstention_metrics(records)
        gen_summary[arm] = {
            "n_answerable": len(ans_recs),
            "n_unanswerable": len(records) - len(ans_recs),
            "n_answered": len(answered_ans),
            "numeric_accuracy_all": summarize_metric(
                [1.0 if r["numeric_match"] else 0.0 for r in ans_recs], n_boot=n_boot, seed=seed
            ),
            "numeric_accuracy_when_answered": round(
                float(np.mean([1.0 if r["numeric_match"] else 0.0 for r in answered_ans])), 4
            )
            if answered_ans
            else 0.0,
            "numeric_grounding_when_answered": round(
                float(np.mean([r["numeric_grounding"] for r in answered_ans])), 4
            )
            if answered_ans
            else 0.0,
            "nli_groundedness_when_answered": round(
                float(np.mean([r["nli_groundedness"] for r in answered_ans])), 4
            )
            if answered_ans
            else 0.0,
            "citation_precision_when_answered": round(
                float(np.mean([r["citation_precision"] for r in answered_ans])), 4
            )
            if answered_ans
            else 0.0,
            "citation_recall_when_answered": round(
                float(np.mean([r["citation_recall"] for r in answered_ans])), 4
            )
            if answered_ans
            else 0.0,
            "abstention": abst,
            "latency_p50_s": round(float(np.median([r["latency_s"] for r in records])), 2),
        }
        gen_records_by_arm[arm] = records

    return gen_summary, gen_records_by_arm


def build_site_payload(
    summary: dict[str, Any],
    paired_tests: dict[str, Any],
    gen_records_by_arm: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Build a compact JSON payload for site/t2_ragbench.json (phone-friendly arm inspector)."""
    # Pick up to 12 diverse real questions (3 FinQA, 3 ConvFinQA, 3 TAT-DQA, 3 unanswerable)
    # prioritizing questions where arms show interesting contrast (e.g., broken table vs intact table)
    arms_avail = list(gen_records_by_arm.keys())
    if not arms_avail:
        return {"summary": summary, "paired_tests": paired_tests, "inspector_items": []}

    by_qid: dict[str, dict[str, dict[str, Any]]] = {}
    for arm, recs in gen_records_by_arm.items():
        for r in recs:
            by_qid.setdefault(r["question_id"], {})[arm] = r

    selected_qids: list[str] = []
    for sub in ("FinQA", "ConvFinQA", "TAT-DQA"):
        cands = [
            qid
            for qid, amap in by_qid.items()
            if amap[arms_avail[0]]["answerable"] and amap[arms_avail[0]]["subset"] == sub
        ]
        # Prefer cases where vectorless_tree has intact table and dense doesn't
        cands.sort(
            key=lambda qid: (
                int(by_qid[qid].get("vectorless_tree", {}).get("table_intact_top3", False))
                - int(by_qid[qid].get("dense", {}).get("table_intact_top3", False)),
                int(by_qid[qid].get("vectorless_tree", {}).get("numeric_match", False)),
            ),
            reverse=True,
        )
        selected_qids.extend(cands[:3])

    unans_cands = [qid for qid, amap in by_qid.items() if not amap[arms_avail[0]]["answerable"]]
    unans_cands.sort(
        key=lambda qid: sum(int(by_qid[qid][a]["abstained"]) for a in arms_avail),
        reverse=True,
    )
    selected_qids.extend(unans_cands[:3])

    inspector_items: list[dict[str, Any]] = []
    for qid in selected_qids:
        base_r = by_qid[qid][arms_avail[0]]
        inspector_items.append(
            {
                "question_id": qid,
                "subset": base_r["subset"],
                "question": base_r["question"],
                "answerable": base_r["answerable"],
                "gold_answer": base_r["program_answer"] or base_r["original_answer"],
                "arms": {
                    arm: {
                        "retrieved_gold": by_qid[qid][arm]["retrieved_gold_in_top3"],
                        "table_intact": by_qid[qid][arm]["table_intact_top3"],
                        "answer": by_qid[qid][arm]["raw_answer"],
                        "abstained": by_qid[qid][arm]["abstained"],
                        "confidence": by_qid[qid][arm]["confidence"],
                        "reasons": by_qid[qid][arm]["reasons"],
                        "numeric_match": by_qid[qid][arm]["numeric_match"],
                        "numeric_grounding": by_qid[qid][arm]["numeric_grounding"],
                        "nli_groundedness": by_qid[qid][arm]["nli_groundedness"],
                        "locator": by_qid[qid][arm]["top_passage_locator"],
                        "kind": by_qid[qid][arm]["top_passage_kind"],
                        "snippet": by_qid[qid][arm]["top_passage_snippet"],
                    }
                    for arm in arms_avail
                },
            }
        )

    return {
        "generated_utc": summary["generated_utc"],
        "dataset": summary["dataset"],
        "models": summary["models"],
        "retrieval": summary["retrieval"],
        "generation_verification": summary["generation_verification"],
        "paired_tests": paired_tests,
        "inspector_items": inspector_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 6-arm financial table RAG benchmark on G4KMU/t2-ragbench."
    )
    parser.add_argument(
        "--per-subset", type=int, default=30, help="Answerable questions per subset (FinQA/ConvFinQA/TAT-DQA)"
    )
    parser.add_argument(
        "--unanswerable-per-subset", type=int, default=5, help="Unanswerable questions per subset"
    )
    parser.add_argument(
        "--distractors-per-subset", type=int, default=20, help="Extra distractor docs per subset"
    )
    parser.add_argument(
        "--gen-per-subset",
        type=int,
        default=10,
        help="Answerable questions per subset for LLM+NLI verification",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=5000)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/t2_ragbench")
    parser.add_argument("--site-out", type=str, default="site/t2_ragbench.json")
    args = parser.parse_args()

    print("[1/4] Loading stratified G4KMU/t2-ragbench slice...")
    sl = load_t2_ragbench(
        per_subset=args.per_subset,
        unanswerable_per_subset=args.unanswerable_per_subset,
        distractors_per_subset=args.distractors_per_subset,
        seed=args.seed,
    )
    doc_map = {d.doc_id: d for d in sl.documents}
    print(
        f"      Loaded {len(sl.documents)} corpus docs, {len(sl.questions)} answerable qs, "
        f"{len(sl.unanswerable_questions)} unanswerable qs (slice_hash={sl.manifest['slice_hash']})."
    )

    print("[2/4] Building 6-arm retrieval suite (free open CPU models)...")
    suite = SixArmRetrieverSuite(sl.documents)
    tok_precomp_s = _precompute_token_cache(suite)
    print(
        f"      Indexed {len(suite.passages)} chunks + {len(suite.tree.all_leaves)} tree leaves "
        f"in {suite.index_time_s}s (+{tok_precomp_s}s token precompute)."
    )

    print("[3/4] Running 6-arm retrieval benchmark + bootstrap CIs + paired significance tests...")
    ret_summary, per_q_rows, paired_tests = evaluate_retrieval(
        suite, sl.questions, doc_map, k=5, n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed
    )

    gen_summary: dict[str, Any] = {}
    gen_records: dict[str, list[dict[str, Any]]] = {}
    if not args.skip_generation:
        print(
            f"[4/4] Running grounded generation + NLI + numeric verification + abstention "
            f"on {args.gen_per_subset * 3} answerable + {len(sl.unanswerable_questions)} unanswerable qs..."
        )
        gen_summary, gen_records = evaluate_generation_and_verification(
            suite,
            sl.questions,
            sl.unanswerable_questions,
            doc_map,
            gen_per_subset=args.gen_per_subset,
            n_boot=args.n_boot,
            seed=args.seed,
        )

    summary = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "hardware": f"{platform.processor() or platform.machine()} CPU only",
        "dataset": {
            "id": sl.dataset_id,
            "license": sl.dataset_license,
            "seed": sl.seed,
            "slice_hash": sl.manifest["slice_hash"],
            "n_corpus_docs": len(sl.documents),
            "n_chunks": len(suite.passages),
            "n_tree_leaves": len(suite.tree.all_leaves),
            "n_answerable_questions": len(sl.questions),
            "n_unanswerable_questions": len(sl.unanswerable_questions),
        },
        "models": {
            "embedder": suite.embedder.name,
            "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "late_interaction": suite.token_encoder.name,
            "vectorless_tree": "PageIndex-style hierarchical document/section/table tree (zero embeddings)",
            "generator": "Qwen/Qwen2.5-0.5B-Instruct",
            "nli_verifier": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        },
        "retrieval": ret_summary,
        "generation_verification": gen_summary,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "paired_tests.json").write_text(json.dumps(paired_tests, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as fh:
        for row in per_q_rows:
            fh.write(json.dumps(row) + "\n")

    site_payload = build_site_payload(summary, paired_tests, gen_records)
    site_out = Path(args.site_out)
    site_out.parent.mkdir(parents=True, exist_ok=True)
    site_out.write_text(json.dumps(site_payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== 6-ARM RETRIEVAL SUMMARY (90 questions) ===")
    for arm in ARM_NAMES:
        m = ret_summary[arm]
        print(
            f"{arm:18s} R@1={m['recall_at_1']['mean']:.3f} R@3={m['recall_at_3']['mean']:.3f} "
            f"R@5={m['recall_at_5']['mean']:.3f} MRR@5={m['mrr_at_5']['mean']:.3f} "
            f"TableIntact@5={m['table_intact_at_5']['mean']:.3f} p50={m['latency_p50_ms']:.1f}ms"
        )
    if gen_summary:
        print("\n=== GENERATION + VERIFICATION + ABSTENTION ===")
        for arm, gm in gen_summary.items():
            ab = gm["abstention"]
            print(
                f"{arm:18s} NumAcc(all)={gm['numeric_accuracy_all']['mean']:.3f} "
                f"NumAcc(ans)={gm['numeric_accuracy_when_answered']:.3f} "
                f"NumGrd={gm['numeric_grounding_when_answered']:.3f} "
                f"NLI={gm['nli_groundedness_when_answered']:.3f} "
                f"AbstP/R={ab['abstain_precision']:.3f}/{ab['abstain_recall']:.3f}"
            )


if __name__ == "__main__":
    main()
