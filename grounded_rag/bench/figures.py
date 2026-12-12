"""Matplotlib figures for docs/REPORT.md (written to docs/figures/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _bar_ci(ax, labels, stats, title, color="#2563eb"):
    means = [s["mean"] for s in stats]
    err = [
        [m - s["ci_low"] for m, s in zip(means, stats, strict=True)],
        [s["ci_high"] - m for m, s in zip(means, stats, strict=True)],
    ]
    ax.barh(labels, means, xerr=err, color=color, alpha=0.85, capsize=3)
    ax.invert_yaxis()
    ax.set_title(title)
    for i, (m, s) in enumerate(zip(means, stats, strict=True)):
        ax.text(s["ci_high"] + 0.01, i, f"{m:.3f}", va="center", fontsize=8)


def retrieval_ablation(beir: dict, osha: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    arms = [a for a in beir["summary_hyde_subset"]]
    _bar_ci(
        axes[0],
        arms,
        [beir["summary_hyde_subset"][a]["ndcg@10"] for a in arms],
        f"BEIR {beir['dataset']} nDCG@10 (seeded {beir['hyde_subset']}-query subset, 95% CI)",
    )
    arms_o = list(osha["summary"]["test"])
    _bar_ci(
        axes[1],
        arms_o,
        [osha["summary"]["test"][a]["ndcg@10"] for a in arms_o],
        "OSHA test nDCG@10 (fact-level qrels, 95% CI)",
        color="#059669",
    )
    for ax in axes:
        ax.set_xlim(0, 1.15)
    fig.tight_layout()
    p = out / "retrieval_ablation.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chunking(study: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for strat in sorted({r["strategy"] for r in study["rows"]}):
        rows = sorted([r for r in study["rows"] if r["strategy"] == strat], key=lambda r: r["size"])
        xs = [r["size"] for r in rows]
        ys = [r["test"]["ndcg@10"]["mean"] for r in rows]
        lo = [r["test"]["ndcg@10"]["ci_low"] for r in rows]
        hi = [r["test"]["ndcg@10"]["ci_high"] for r in rows]
        ax.plot(xs, ys, marker="o", label=strat)
        ax.fill_between(xs, lo, hi, alpha=0.12)
    ax.set_xlabel("chunk size (words)")
    ax.set_ylabel("OSHA test nDCG@10")
    ax.set_title("Chunking strategy x size (hybrid retrieval)")
    ax.legend()
    fig.tight_layout()
    p = out / "chunking.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def risk_coverage(sel: dict, arms: list[str], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for arm in arms:
        c = sel[arm]["curves"]["calibrated"]
        ax.plot(
            [p["coverage"] for p in c],
            [p["risk"] for p in c],
            label=f"{arm} (AURC {sel[arm]['test']['calibrated']['aurc']:.3f})",
        )
    ax.set_xlabel("coverage (share of questions answered)")
    ax.set_ylabel("risk (share of answers that are wrong)")
    ax.set_title("Risk-coverage on OSHA test (calibrated confidence)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = out / "risk_coverage.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def reliability(sel: dict, arm: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.plot([0, 1], [0, 1], "--", color="#98a2b3", lw=1)
    for kind, color in (("prior", "#f59e0b"), ("calibrated", "#2563eb")):
        pts = sel[arm]["reliability"][kind]
        ax.plot(
            [p["conf"] for p in pts],
            [p["acc"] for p in pts],
            marker="o",
            color=color,
            label=f"{kind} (ECE {sel[arm]['test'][kind]['ece']:.3f})",
        )
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title(f"Reliability, {arm}, OSHA test")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = out / "reliability.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def latency(gen: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3))
    arms = [a for a in gen["arms"] if gen["arms"][a]["test"]["latency_ms"]]
    stages = ["retrieve", "generate", "verify"]
    left = [0.0] * len(arms)
    for st, color in zip(stages, ("#059669", "#2563eb", "#f59e0b"), strict=True):
        vals = [gen["arms"][a]["test"]["latency_ms"].get(st, {"p50": 0})["p50"] / 1000 for a in arms]
        ax.barh(arms, vals, left=left, color=color, label=st)
        left = [x + v for x, v in zip(left, vals, strict=True)]
    ax.invert_yaxis()
    ax.set_xlabel("p50 seconds per question (CPU)")
    ax.set_title("Where the time goes")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = out / "latency.png"
    fig.savefig(p)
    plt.close(fig)
    return p
