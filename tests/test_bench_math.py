import numpy as np

from grounded_rag.bench.ir import mrr_at_k, ndcg_at_k, recall_at_k
from grounded_rag.bench.selective import choose_threshold, ece, fit_logistic, risk_coverage
from grounded_rag.bench.stats import bootstrap_ci, holm, paired_test
from grounded_rag.chunker import chunk_sections
from grounded_rag.loader import Section


def test_ir_metrics_known_values():
    qrel = {"d1": 1, "d3": 1}
    assert ndcg_at_k(["d1", "d3", "d2"], qrel) == 1.0
    assert round(ndcg_at_k(["d2", "d1", "d3"], qrel), 4) == round(
        (1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)), 4
    )
    assert recall_at_k(["d2", "d1"], qrel, 2) == 0.5
    assert mrr_at_k(["d2", "d9", "d3"], qrel) == 1 / 3


def test_bootstrap_is_seeded_and_brackets_mean():
    x = np.r_[np.ones(30), np.zeros(10)]
    assert bootstrap_ci(x, seed=1) == bootstrap_ci(x, seed=1)
    m, lo, hi = bootstrap_ci(x, seed=1)
    assert lo < m == 0.75 < hi


def test_paired_test_detects_and_ignores():
    rng = np.random.default_rng(0)
    a = rng.random(60)
    assert paired_test(a + 0.2, a)["p"] < 0.01
    assert paired_test(a, a)["p"] == 1.0


def test_holm_is_monotone_and_capped():
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and max(adj) <= 1.0 and adj[1] >= adj[2]


def test_calibration_helpers():
    conf = np.array([0.9, 0.8, 0.3, 0.1])
    y = np.array([1, 1, 0, 0], dtype=float)
    pts, aurc = risk_coverage(conf, y)
    assert pts[1]["risk"] == 0 and aurc < 0.3
    assert ece(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0
    t, _ = choose_threshold(conf, y, 0.0)
    assert t == 0.8
    w, b = fit_logistic(conf[:, None], y)
    assert w[0] > 0


def test_chunk_strategies_cover_all_text():
    text = " ".join(f"Sentence number {i} talks about valves." for i in range(40))
    sec = Section("a.txt", "¶ 1", text)
    for strategy in ("fixed", "recursive", "semantic"):
        chunks = chunk_sections([sec], 30, 5, strategy)
        joined = " ".join(c.text for c in chunks)
        assert "number 0 " in joined and "number 39 " in joined
        assert max(len(c.text.split()) for c in chunks) <= 30 + 6


def test_split_claims_attaches_trailing_markers():
    from grounded_rag.nli import split_claims

    claims = split_claims("Compliance prevents 120 fatalities each year. [1] Test oxygen first [2].")
    assert claims == [("Compliance prevents 120 fatalities each year.", [1]), ("Test oxygen first.", [2])]
