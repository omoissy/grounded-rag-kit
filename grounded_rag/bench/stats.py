"""Seeded bootstrap CIs and paired significance tests (all per-query, so pairing is preserved)."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(x, n: int = 2000, seed: int = 13, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_test(a, b, n_perm: int = 10000, n_boot: int = 2000, seed: int = 13) -> dict:
    """Mean difference a-b with a bootstrap 95% CI and a two-sided sign-flip permutation p-value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    p = (np.sum(np.abs((flips * d).mean(axis=1)) >= observed - 1e-12) + 1) / (n_perm + 1)
    mean, lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"diff": mean, "ci_low": lo, "ci_high": hi, "p": float(p), "n": len(d)}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values for a family of comparisons."""
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return [float(x) for x in adj]


def fmt_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
