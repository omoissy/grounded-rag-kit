"""Selective answering: calibrate confidence on dev (Platt-style logistic), pick the threshold on dev,
report risk-coverage, ECE and abstention quality on test."""

from __future__ import annotations

import numpy as np

from grounded_rag.bench.stats import bootstrap_ci
from grounded_rag.guardrail import FEATURES, PRIOR, Guardrail


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 4000, lr: float = 0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * ((X.T @ (p - y)) / len(y) + l2 * w / len(y))
        b -= lr * float(np.mean(p - y))
    return w, b


def ece(conf: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            total += m.mean() * abs(conf[m].mean() - y[m].mean())
    return float(total)


def reliability(conf, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            out.append(
                {
                    "bin_mid": round((lo + hi) / 2, 2),
                    "conf": float(conf[m].mean()),
                    "acc": float(y[m].mean()),
                    "n": int(m.sum()),
                }
            )
    return out


def risk_coverage(conf: np.ndarray, y: np.ndarray) -> tuple[list[dict], float]:
    order = np.argsort(-conf, kind="stable")
    pts, errs = [], 0
    for i, idx in enumerate(order, 1):
        errs += 1 - y[idx]
        pts.append({"coverage": i / len(y), "risk": errs / i, "threshold": float(conf[idx])})
    aurc = float(np.mean([p["risk"] for p in pts]))
    return pts, aurc


def choose_threshold(conf: np.ndarray, y: np.ndarray, target_risk: float) -> tuple[float, str]:
    cands = sorted(set(np.round(conf, 6).tolist()) | {1.01})
    feasible = []
    for t in cands:
        ans = conf >= t
        if ans.any() and t > 0 and 1 - y[ans].mean() <= target_risk:
            feasible.append((ans.mean(), t))
    if feasible:
        cov, t = max(feasible, key=lambda x: (x[0], -x[1]))
        return float(t), f"max dev coverage with dev risk <= {target_risk}"
    acc = [(np.mean(np.where(conf >= t, y, 1 - y)), t) for t in cands]
    return float(max(acc)[1]), "no threshold met the risk target on dev; maximized dev decision accuracy"


def features_matrix(rows):
    X = np.array([[r["features"][f] for f in FEATURES] for r in rows], dtype=float)
    abst = np.array([r["features"]["model_abstained"] for r in rows], dtype=bool)
    y = np.array([r["raw_correct"] for r in rows], dtype=float)  # unanswerable -> always 0
    return X, abst, y


def evaluate_policy(conf, thr, rows, y, ctx) -> dict:
    answered = conf >= thr
    una = np.array([not r["answerable"] for r in rows])
    abst = ~answered

    def ci(v):
        m, lo, hi = bootstrap_ci(v, ctx.boot, ctx.seed)
        return {"mean": round(m, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": len(v)}

    return {
        "threshold": round(thr, 4),
        "coverage": ci(answered.astype(float)),
        "selective_risk": ci(1 - y[answered]) if answered.any() else None,
        "abstain_precision": round(float(una[abst].mean()), 4) if abst.any() else None,
        "abstain_recall": round(float(abst[una].mean()), 4) if una.any() else None,
        "false_abstain_rate": round(float(abst[~una].mean()), 4),
        "end_to_end_correct_answerable": ci((answered & (y == 1))[~una].astype(float)),
    }


def selective_study(gen: dict, sc: dict, ctx) -> dict:
    out = {}
    for arm, rows in gen["rows"].items():
        dev = [r for r in rows if r["split"] == "dev"]
        test = [r for r in rows if r["split"] == "test"]
        Xd, ad, yd = features_matrix(dev)
        Xt, at, yt = features_matrix(test)
        prior = Guardrail(PRIOR)
        conf_prior_t = np.array([prior.score({**r["features"]}) for r in test])
        conf_prior_d = np.array([prior.score({**r["features"]}) for r in dev])
        fit_rows = ~ad
        w, b = (
            fit_logistic(Xd[fit_rows], yd[fit_rows], sc.get("l2", 1.0))
            if fit_rows.sum() >= 4 and 0 < yd[fit_rows].mean() < 1
            else (np.zeros(len(FEATURES)), 0.0)
        )
        cal = {"weights": [round(float(x), 4) for x in w], "bias": round(float(b), 4)}
        cg = Guardrail(dict(cal, threshold=0.5))
        conf_cal_d = np.array([cg.score(r["features"]) for r in dev])
        conf_cal_t = np.array([cg.score(r["features"]) for r in test])
        thr, why = choose_threshold(conf_cal_d, yd, sc["target_risk"])
        thr_prior, why_prior = choose_threshold(conf_prior_d, yd, sc["target_risk"])
        rc_cal, aurc_cal = risk_coverage(conf_cal_t, yt)
        rc_prior, aurc_prior = risk_coverage(conf_prior_t, yt)
        rc_oracle, aurc_oracle = risk_coverage(yt + 1e-9 * np.arange(len(yt))[::-1], yt)
        out[arm] = {
            "calibration": {
                **cal,
                "threshold": round(thr, 4),
                "features": list(FEATURES),
                "fit_on": "dev",
                "n_dev": len(dev),
                "threshold_rule": why,
                "source": f"bench:{arm}",
            },
            "test": {
                "calibrated": {
                    **evaluate_policy(conf_cal_t, thr, test, yt, ctx),
                    "ece": round(ece(conf_cal_t, yt, sc["bins"]), 4),
                    "aurc": round(aurc_cal, 4),
                },
                "prior": {
                    **evaluate_policy(conf_prior_t, thr_prior, test, yt, ctx),
                    "ece": round(ece(conf_prior_t, yt, sc["bins"]), 4),
                    "aurc": round(aurc_prior, 4),
                    "threshold_rule": why_prior,
                },
                "no_guardrail": {"coverage": 1.0, "selective_risk": round(float(1 - yt.mean()), 4)},
                "oracle_aurc": round(aurc_oracle, 4),
            },
            "curves": {"calibrated": rc_cal, "prior": rc_prior},
            "reliability": {
                "calibrated": reliability(conf_cal_t, yt, sc["bins"]),
                "prior": reliability(conf_prior_t, yt, sc["bins"]),
            },
        }
    return out
