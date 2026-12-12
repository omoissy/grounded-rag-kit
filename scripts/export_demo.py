"""Run the real default pipeline on a fixed list of questions and save site/demo.json.

python scripts/export_demo.py            # or: make demo-site
Nothing in the output is written by hand: answers, citations, confidence, abstain flags and latencies all come
from RAG.ask(). The question list is fixed below (not chosen after seeing answers). The page shows every result.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

from grounded_rag.config import Config
from grounded_rag.evaluate import environment
from grounded_rag.pipeline import RAG

QUESTIONS = [
    ("Who is allowed to remove a lockout/tagout device?", True),
    ("In what order should the atmosphere of a permit space be tested?", True),
    ("What are the initial symptoms of carbon monoxide poisoning?", True),
    ("What is the OSHA permissible exposure limit for carbon monoxide?", True),
    ("Is hydrogen sulfide heavier or lighter than air?", True),
    ("What is the best way to control amputations caused by stationary machinery?", True),
    ("How many areas must lockout/tagout training cover at minimum?", True),
    ("At what concentration is hydrogen sulfide immediately dangerous to life and health?", True),
    ("What is the OSHA permissible exposure limit for benzene?", False),
    ("What is the OSHA action level for airborne lead?", False),
    ("At what depth does a trench require a protective system?", False),
    ("How often must respirator fit testing be repeated?", False),
]


def headline_metrics(path: str = "reports/eval.json") -> list[dict]:
    """The four numbers shown on the page, copied from reports/eval.json (no recomputation)."""
    m = json.loads(Path(path).read_text())["metrics"]
    n = m["n_answerable"]
    return [
        {
            "value": f"{m['answer_correctness']:.0%}",
            "label": f"answer correctness ({round(m['answer_correctness'] * n)}/{n} answerable questions)",
        },
        {"value": f"{m['citation_accuracy']:.0%}", "label": "answers cite the right source file"},
        {
            "value": f"{m['abstain_precision']:.0%} / {m['abstain_recall']:.0%}",
            "label": "abstain precision / recall on unanswerable questions",
        },
        {
            "value": f"{m['latency_p50_s']} s",
            "label": f"median time per answer on CPU (p95 {m['latency_p95_s']} s)",
        },
    ]


def main(out: str = "site/demo.json") -> int:
    cfg = Config.load()
    rag = RAG(cfg)
    rag.index()
    rag.ask("warm up")  # first call pays model load; keep it out of the recorded latencies
    items = []
    for q, answerable in QUESTIONS:
        a = rag.ask(q)
        print(
            f"{'ABSTAIN' if a.abstained else 'answer '} {a.confidence:.2f} {a.latency_s:5.2f}s  {q}",
            flush=True,
        )
        items.append(
            {
                "question": q,
                "answerable_in_corpus": answerable,
                "answer": a.text,
                "raw_model_answer": a.raw,
                "abstained": a.abstained,
                "needs_review": a.needs_review,
                "confidence": a.confidence,
                "reasons": a.reasons,
                "latency_s": a.latency_s,
                "citations": [c.__dict__ for c in a.citations],
            }
        )
    env = environment()
    doc = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": env["git_sha"],
        "models": {
            "generator": rag.generator.name,
            "embedder": rag.embedder.name,
            "reranker": cfg.reranker,
            "nli": cfg.nli_model,
        },
        "hardware": f"{env['cpu']}, {env['cpu_count']} vCPU, CPU only ({platform.system()})",
        "threshold": rag.guardrail.threshold,
        "items": items,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    (Path(out).parent / "metrics.json").write_text(json.dumps(headline_metrics(), indent=1) + "\n")
    print(f"wrote {out} ({len(items)} questions) and metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
