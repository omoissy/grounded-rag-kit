"""Quick end-to-end eval: correctness, citations, groundedness, abstention and latency.

Question file format (JSONL), one object per line:
  {"id": "co-pel", "split": "test", "question": "...", "answerable": true,
   "key_facts": [["50 ppm", "50 parts per million"]],   # every group must match (any alternative)
   "sources": ["carbon-monoxide.pdf"]}                   # a citation to any of these counts as correct
Unanswerable questions use "answerable": false and empty key_facts/sources.
The full study with ablations, CIs and calibration lives in grounded_rag/bench (make bench).
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from grounded_rag.pipeline import RAG, docs_fingerprint
from grounded_rag.text import normalize


def load_questions(path: str | Path, split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if split in (None, "all") or r.get("split", "test") == split]


def facts_match(answer: str, key_facts: list[list[str]]) -> bool:
    text = f" {normalize(answer)} "
    return all(any(f" {normalize(alt)} " in text or normalize(alt) in text for alt in g) for g in key_facts)


def _ratio(num: float, den: int) -> float | None:
    return round(num / den, 3) if den else None


def score(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]
    abstained = [r for r in rows if r["abstained"]]
    lat = sorted(r["latency_s"] for r in rows)
    verified = [r for r in rows if not r["abstained"] and r.get("verification")]
    return {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(una),
        "answer_correctness": _ratio(sum(r["correct"] for r in ans), len(ans)),
        "citation_accuracy": _ratio(sum(r["citation_ok"] for r in answered), len(answered)),
        "groundedness": _ratio(sum(r["verification"]["groundedness"] for r in verified), len(verified)),
        "citation_precision": _ratio(
            sum(r["verification"]["citation_precision"] for r in verified), len(verified)
        ),
        "citation_recall": _ratio(sum(r["verification"]["citation_recall"] for r in verified), len(verified)),
        "abstain_precision": _ratio(sum(not r["answerable"] for r in abstained), len(abstained)),
        "abstain_recall": _ratio(sum(r["abstained"] for r in una), len(una)),
        "false_abstain_rate": _ratio(len(ans) - len(answered), len(ans)),
        "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2) if lat else None,
    }


def environment() -> dict:
    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, timeout=5, check=False
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    cpu = platform.processor()
    try:
        cpu = next(
            ln.split(":", 1)[1].strip()
            for ln in Path("/proc/cpuinfo").read_text().splitlines()
            if ln.startswith("model name")
        )
    except (OSError, StopIteration):
        pass
    import torch

    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }


def answer_row(q: dict, a) -> dict:
    sources = {c.source for c in a.citations}
    return {
        "id": q["id"],
        "split": q.get("split", "test"),
        "question": q["question"],
        "answerable": q["answerable"],
        "answer": a.text,
        "raw": a.raw,
        "abstained": a.abstained,
        "needs_review": a.needs_review,
        "confidence": a.confidence,
        "features": a.features,
        "reasons": a.reasons,
        "latency_s": a.latency_s,
        "spans": {s["name"]: s["ms"] for s in a.trace.get("spans", [])},
        "citations": [c.__dict__ for c in a.citations],
        "retrieved": a.retrieved,
        "verification": {k: v for k, v in a.verification.items() if k != "claims"},
        "raw_correct": bool(q["answerable"] and facts_match(a.raw, q["key_facts"])),
        "correct": bool(q["answerable"] and not a.abstained and facts_match(a.raw, q["key_facts"])),
        "citation_ok": bool(q["answerable"] and not a.abstained and sources & set(q["sources"])),
    }


def run_eval(
    rag: RAG,
    questions_path: str | Path,
    out_dir: str | Path = "reports",
    name: str = "eval",
    label: str = "",
    split: str | None = "test",
    verbose: bool = True,
) -> dict:
    questions = load_questions(questions_path, split)
    rag.index()
    rows = []
    for q in questions:
        rows.append(answer_row(q, rag.ask(q["question"])))
        if verbose:
            r = rows[-1]
            print(
                f"  {q['id']:<22} {'ABSTAIN' if r['abstained'] else 'answer '} "
                f"{'ok ' if r['correct'] else '-- '} conf={r['confidence']:.2f} {r['latency_s']:6.2f}s",
                flush=True,
            )
    report = {
        "label": label,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": score(rows),
        "config": rag.cfg.to_dict(),
        "models": {
            "embedder": rag.embedder.name,
            "generator": rag.generator.name,
            "reranker": rag.cfg.reranker or None,
            "nli": rag.cfg.nli_model if rag.cfg.verify else None,
        },
        "questions_file": str(questions_path),
        "split": split,
        "docs_fingerprint": docs_fingerprint(rag.cfg.docs_dir),
        "environment": environment(),
        "rows": rows,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(report, indent=2))
    (out / f"{name}.md").write_text(to_markdown(report))
    return report


def to_markdown(report: dict) -> str:
    m = report["metrics"]

    def pct(v):
        return "n/a" if v is None else f"{v:.0%}"

    env = report["environment"]
    lines = [
        f"# Eval report{': ' + report['label'] if report['label'] else ''}",
        "",
        f"- Generator `{report['models']['generator']}`, embedder `{report['models']['embedder']}`, "
        f"reranker `{report['models']['reranker']}`, NLI `{report['models']['nli']}`",
        f"- Hardware: {env['cpu']} ({env['cpu_count']} vCPU, {env['torch_threads']} torch threads), CPU only",
        f"- Questions: {m['n_questions']} ({m['n_answerable']} answerable, {m['n_unanswerable']} unanswerable), split `{report['split']}`",
        f"- Commit `{(env['git_sha'] or 'n/a')[:7]}`{' (dirty)' if env['git_dirty'] else ''}, run {report['created_utc']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer correctness (key facts, answerable) | {pct(m['answer_correctness'])} |",
        f"| Citation accuracy (answered cite the right file) | {pct(m['citation_accuracy'])} |",
        f"| Groundedness (NLI, answered) | {pct(m['groundedness'])} |",
        f"| Citation precision / recall (NLI) | {pct(m['citation_precision'])} / {pct(m['citation_recall'])} |",
        f"| Abstain precision / recall (unanswerable) | {pct(m['abstain_precision'])} / {pct(m['abstain_recall'])} |",
        f"| False abstain rate (answerable withheld) | {pct(m['false_abstain_rate'])} |",
        f"| Latency p50 / p95 | {m['latency_p50_s']} s / {m['latency_p95_s']} s |",
    ]
    return "\n".join(lines) + "\n"
