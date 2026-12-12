import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
SITE = ROOT / "site"


def test_demo_json_is_complete_and_consistent():
    demo = json.loads((SITE / "demo.json").read_text())
    items = demo["items"]
    assert 10 <= len(items) <= 12
    assert sum(i["abstained"] for i in items) >= 3
    for i in items:
        assert i["question"] and i["citations"] and isinstance(i["confidence"], float)
        assert all(c["source"] and c["locator"] and c["snippet"] for c in i["citations"])
        low = i["confidence"] < demo["threshold"] or "model found no answer" in " ".join(i["reasons"])
        assert i["abstained"] == low


def test_site_metrics_match_eval_report():
    m = json.loads((ROOT / "reports" / "eval.json").read_text())["metrics"]
    values = " ".join(r["value"] + " " + r["label"] for r in json.loads((SITE / "metrics.json").read_text()))
    assert f"{m['answer_correctness']:.0%}" in values
    assert f"{m['abstain_precision']:.0%} / {m['abstain_recall']:.0%}" in values
    assert f"{m['latency_p50_s']} s" in values


def test_live_mode_is_off_by_default():
    assert 'API_URL: ""' in (SITE / "config.js").read_text()


def test_pages_workflow_deploys_site_folder():
    wf = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert (
        "upload-pages-artifact" in wf
        and "deploy-pages" in wf
        and "path: site" in wf
        and "workflow_dispatch" in wf
    )
