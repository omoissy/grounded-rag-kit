"""Statistical testing helpers for the 6-arm t2-ragbench study.

Reuses grounded_rag.bench.stats (bootstrap CIs, paired sign-flip permutation, Holm-Bonferroni)
and adds exact/continuity-corrected McNemar's test and win/tie/loss summaries using stdlib math.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from grounded_rag.bench.stats import bootstrap_ci, holm, paired_test


def _exact_two_sided_binom_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for H0: p = 0.5."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar_test(a_binary: list[int] | np.ndarray, b_binary: list[int] | np.ndarray) -> dict[str, Any]:
    """Paired McNemar test on binary outcomes (1 = success, 0 = failure).

    Uses exact two-sided binomial test when discordant count (b + c) < 25,
    and continuity-corrected 1-df chi-squared otherwise.
    """
    a = np.asarray(a_binary, dtype=int)
    b = np.asarray(b_binary, dtype=int)
    if len(a) != len(b):
        raise ValueError("Paired arrays must have equal length.")
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    both = int(np.sum((a == 1) & (b == 1)))
    neither = int(np.sum((a == 0) & (b == 0)))
    discordant = a_only + b_only
    if discordant == 0:
        p = 1.0
        method = "exact"
    elif discordant < 25:
        p = _exact_two_sided_binom_p(a_only, discordant)
        method = "exact"
    else:
        stat = (abs(a_only - b_only) - 1.0) ** 2 / discordant
        p = math.erfc(math.sqrt(max(0.0, stat) / 2.0))
        method = "chi2_cc"
    return {
        "a_wins": a_only,
        "b_wins": b_only,
        "ties": both + neither,
        "both_pass": both,
        "neither_pass": neither,
        "discordant": discordant,
        "p_mcnemar": round(float(p), 6),
        "method": method,
    }


def compare_arms(
    arm_a: str,
    arm_b: str,
    scores_a: list[float],
    scores_b: list[float],
    binary: bool = True,
    n_perm: int = 5000,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired permutation test, bootstrap CI on difference, win/tie/loss, and McNemar (if binary)."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    pt = paired_test(a, b, n_perm=n_perm, n_boot=n_boot, seed=seed)
    wins = int(np.sum(a > b + 1e-12))
    losses = int(np.sum(b > a + 1e-12))
    ties = int(len(a) - wins - losses)
    out: dict[str, Any] = {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "mean_a": round(float(a.mean()), 4) if len(a) else 0.0,
        "mean_b": round(float(b.mean()), 4) if len(b) else 0.0,
        "diff": round(float(pt["diff"]), 4),
        "ci_low": round(float(pt["ci_low"]), 4),
        "ci_high": round(float(pt["ci_high"]), 4),
        "p_perm": round(float(pt["p"]), 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n": int(len(a)),
    }
    if binary:
        mc = mcnemar_test((a >= 0.5).astype(int), (b >= 0.5).astype(int))
        out["p_mcnemar"] = mc["p_mcnemar"]
        out["mcnemar_method"] = mc["method"]
    return out


def summarize_metric(values: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    mean, lo, hi = bootstrap_ci(values, n=n_boot, seed=seed)
    if math.isnan(mean):
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    return {"mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


__all__ = ["bootstrap_ci", "compare_arms", "holm", "mcnemar_test", "paired_test", "summarize_metric"]
