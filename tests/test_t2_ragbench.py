"""Offline unit & smoke tests for the 6-arm financial table RAG benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.t2_ragbench.loader import build_document, parse_markdown_table
from benchmarks.t2_ragbench.retrievers import (
    ARM_NAMES,
    HashTokenEncoder,
    SixArmRetrieverSuite,
    VectorlessTreeRetriever,
    maxsim_score,
)
from benchmarks.t2_ragbench.stats import compare_arms, holm, mcnemar_test, summarize_metric
from benchmarks.t2_ragbench.verifier import (
    abstention_metrics,
    check_table_intact,
    extract_numbers,
    numeric_grounding,
    numeric_match,
    parse_numeric_value,
)
from grounded_rag.embed import HashEmbedder
from grounded_rag.text import tokens

ROOT = Path(__file__).parents[1]


class _StubReranker:
    """Deterministic lexical overlap reranker for offline unit tests."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(tokens(query))
        return [float(len(q & set(tokens(t)))) for t in texts]


def _make_sample_docs():
    big_table_rows = "\n".join(
        f"| {i} | segment line item {i} operating expense | $ {100 + i * 11} | $ {90 + i * 10} |"
        for i in range(1, 16)
    )
    table_a = (
        "| idx | Metric ($ millions) | 2019 | 2018 |\n"
        "|---:|:---|---:|---:|\n"
        "| 0 | Net cash from operating activities | $ 206588 | $ 181001 |\n" + big_table_rows
    )
    table_b = (
        "| Region | 2021 $ million | 2020 $ million |\n"
        "|---|---|---|\n"
        "| Americas | 196.9 | 184.6 |\n"
        "| Asia Pacific | 7.4 | 4.4 |\n"
        "| Europe | 42.1 | 39.8 |\n"
    )
    doc_a = build_document(
        {
            "context_id": "doc_acme_2019",
            "company_name": "Acme Payments Corp",
            "company_symbol": "ACME",
            "report_year": "2019",
            "company_sector": "Financials",
            "file_name": "acme_2019_p28.pdf",
            "page_number": "28",
            "pre_text": "Consolidated Statements of Cash Flows for Acme Payments Corp in fiscal 2019.",
            "table": table_a,
            "post_text": "Operating cash flow grew by $25,587 million in fiscal 2019.",
        },
        subset="FinQA",
    )
    doc_b = build_document(
        {
            "context_id": "doc_spirent_2021",
            "company_name": "Spirent Telecom",
            "company_symbol": "SPT",
            "report_year": "2021",
            "company_sector": "Telecommunications",
            "file_name": "spirent_2021.pdf",
            "context": f"3. Operating segments\n\n{table_b}\n\nAsia Pacific non-current assets increased in 2021.",
        },
        subset="TAT-DQA",
    )
    return [doc_a, doc_b]


def test_parse_markdown_table_extracts_headers_rows_units_and_years():
    docs = _make_sample_docs()
    tb = docs[0].tables[0]
    assert "2019" in tb.years and "2018" in tb.years
    assert "millions" in tb.units
    assert "Net cash from operating activities" in tb.row_labels
    assert len(tb.rows) == 16
    assert parse_markdown_table("not a table", "t0") is None


def test_all_six_retrievers_and_vectorless_table_integrity():
    docs = _make_sample_docs()
    suite = SixArmRetrieverSuite(
        docs,
        embedder=HashEmbedder(dim=256),
        reranker=_StubReranker(),
        token_encoder=HashTokenEncoder(dim=64),
        chunk_size=350,
        overlap=50,
    )
    query = "What was the net cash from operating activities for Acme Payments Corp in 2019?"
    for arm in ARM_NAMES:
        hits = suite.search(arm, query, k=3)
        assert len(hits) >= 1
        assert hits[0].rank == 1
        assert any(h.passage.doc_id == "doc_acme_2019" for h in hits)

    # Vectorless tree preserves the large 16-row table intact while 350-char chunking splits it
    tree_hits = suite.search("vectorless_tree", query, k=3)
    bm25_hits = suite.search("bm25", query, k=3)
    assert check_table_intact([h.passage.text for h in tree_hits], docs[0]) is True
    assert check_table_intact([h.passage.text for h in bm25_hits], docs[0]) is False


def test_vectorless_tree_routes_by_entity_and_year():
    docs = _make_sample_docs()
    tree = VectorlessTreeRetriever(docs)
    hits = tree.search(
        "What was the 2021 $ million figure for Americas and Asia Pacific at Spirent Telecom?", k=2
    )
    assert hits[0].passage.doc_id == "doc_spirent_2021"
    assert hits[0].passage.kind == "table"


def test_late_interaction_maxsim_properties():
    enc = HashTokenEncoder(dim=64)
    v1 = enc.encode_tokens("operating cash flow 2019")
    v2 = enc.encode_tokens("operating cash flow 2019")
    v3 = enc.encode_tokens("unrelated weather forecast")
    assert maxsim_score(v1, v2) > 0.99
    assert maxsim_score(v1, v2) > maxsim_score(v1, v3)


def test_numeric_verifier_and_abstention_metrics():
    assert parse_numeric_value("(2,913)") == -2913.0
    assert parse_numeric_value("['2019']") == 2019.0
    assert numeric_match("The tax rate was 10.34% [1].", "0.103448") is True
    assert numeric_match("Net cash was $206,588 [1].", "206588.0") is True
    assert numeric_match("Net cash was $999 [1].", "206588.0") is False
    assert extract_numbers("Revenue rose from $184.6 to $196.9 million.") == [184.6, 196.9]
    assert numeric_grounding("Revenue was 196.9 [1].", ["Americas | 196.9 | 184.6"]) == 1.0
    assert numeric_grounding("Revenue was 999.9 [1].", ["Americas | 196.9 | 184.6"]) == 0.0

    ab = abstention_metrics(
        [
            {"answerable": False, "abstained": True},
            {"answerable": False, "abstained": False},
            {"answerable": True, "abstained": True},
            {"answerable": True, "abstained": False},
        ]
    )
    assert ab["abstain_precision"] == 0.5
    assert ab["abstain_recall"] == 0.5
    assert ab["false_abstain_rate"] == 0.5


def test_paired_stats_and_mcnemar():
    a = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    b = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    mc = mcnemar_test(a, b)
    assert mc["a_wins"] == 8 and mc["b_wins"] == 0 and mc["p_mcnemar"] < 0.01
    cmp_res = compare_arms(
        "a", "b", [float(x) for x in a], [float(x) for x in b], binary=True, n_perm=500, n_boot=200
    )
    assert cmp_res["diff"] == 0.8
    assert cmp_res["wins"] == 8 and cmp_res["losses"] == 0
    assert cmp_res["p_perm"] < 0.05
    assert summarize_metric([1.0, 1.0, 0.0], n_boot=200)["mean"] == 0.6667
    assert holm([0.001, 0.04, 0.5])[0] == 0.003


def test_recorded_t2_ragbench_artifacts_are_complete_and_consistent():
    manifest = json.loads((ROOT / "benchmarks" / "t2_ragbench" / "manifest.json").read_text())
    summary = json.loads((ROOT / "results" / "t2_ragbench" / "summary.json").read_text())
    paired = json.loads((ROOT / "results" / "t2_ragbench" / "paired_tests.json").read_text())
    site_t2 = json.loads((ROOT / "site" / "t2_ragbench.json").read_text())

    assert manifest["dataset_id"] == "G4KMU/t2-ragbench"
    assert manifest["dataset_license"] == "CC-BY-4.0"
    assert set(summary["retrieval"].keys()) == set(ARM_NAMES)
    assert "table_intact_at_5" in paired and len(paired["table_intact_at_5"]) >= 5
    assert site_t2["dataset"]["slice_hash"] == manifest["slice_hash"]
    assert len(site_t2["inspector_items"]) >= 8
