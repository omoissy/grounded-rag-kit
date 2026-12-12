import json
from pathlib import Path

from grounded_rag import RAG, Config
from grounded_rag.cli import main
from grounded_rag.evaluate import facts_match, run_eval, score

FIXTURES = Path(__file__).parent / "fixtures"


def test_answer_cites_source_and_snippet(rag):
    a = rag.ask("How long can the pump run dry?")
    assert not a.abstained and not a.needs_review
    assert "10 seconds" in a.text
    assert a.citations[0].source == "pump-sop.md"
    assert a.citations[0].locator == "§ Startup limits"
    assert "10 seconds" in a.citations[0].snippet


def test_answer_carries_trace_spans(rag):
    a = rag.ask("Who may operate a tagged valve?")
    names = [s["name"] for s in a.trace["spans"]]
    assert names[-1] == "ask" and "retrieve" in names and "generate" in names
    assert all(s["ms"] >= 0 for s in a.trace["spans"])


def test_unanswerable_abstains_and_shows_closest_evidence(rag):
    a = rag.ask("What is the boiler feedwater pH target?")
    assert a.abstained and a.needs_review
    assert a.text.startswith("Not enough evidence")
    assert a.citations


def test_index_is_reused_then_rebuilt_when_docs_change(fixture_cfg):
    n = RAG(fixture_cfg).index()
    assert RAG(fixture_cfg).index() == n
    Path(fixture_cfg.docs_dir, "extra.txt").write_text("Cooling tower fans are inspected weekly.\n")
    assert RAG(fixture_cfg).index() == n + 1


def test_index_rebuilt_when_chunker_changes(fixture_cfg):
    RAG(fixture_cfg).index()
    rag = RAG(fixture_cfg.replace(chunker="recursive"))
    rag.index()
    meta = json.loads((Path(fixture_cfg.index_dir) / "meta.json").read_text())
    assert meta["chunker"] == "recursive"


def test_config_yaml_env_and_unknown_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GRK_TOP_K", "7")
    monkeypatch.setenv("GRK_VERIFY", "false")
    cfg = Config.load(tmp_path / "none.yaml")
    assert cfg.top_k == 7 and cfg.verify is False
    bad = tmp_path / "bad.yaml"
    bad.write_text("nope: 1\n")
    try:
        Config.load(bad)
    except ValueError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError("unknown key accepted")


def test_facts_match_needs_every_group():
    assert facts_match(
        "Test oxygen, then combustible gases, then toxic gases.", [["oxygen"], ["combustible"], ["toxic"]]
    )
    assert not facts_match("Test oxygen first.", [["oxygen"], ["toxic"]])
    assert facts_match("about 50,000 injuries", [["50,000", "50000"]])


def test_score_math():
    base = {"verification": {}, "latency_s": 1.0}
    rows = [
        {**base, "answerable": True, "abstained": False, "correct": True, "citation_ok": True},
        {**base, "answerable": True, "abstained": True, "correct": False, "citation_ok": False},
        {**base, "answerable": False, "abstained": True, "correct": False, "citation_ok": False},
        {**base, "answerable": False, "abstained": False, "correct": False, "citation_ok": False},
    ]
    m = score(rows)
    assert m["answer_correctness"] == 0.5
    assert m["citation_accuracy"] == 1.0
    assert m["abstain_precision"] == 0.5 and m["abstain_recall"] == 0.5
    assert m["false_abstain_rate"] == 0.5


def test_fixture_eval_end_to_end(rag, tmp_path):
    rep = run_eval(
        rag, FIXTURES / "questions.jsonl", tmp_path, "fixture", "fixture-only", split="all", verbose=False
    )
    m = rep["metrics"]
    assert m["n_questions"] == 6
    assert m["answer_correctness"] == 1.0
    assert m["citation_accuracy"] == 1.0
    assert m["abstain_recall"] == 1.0 and m["abstain_precision"] == 1.0
    saved = json.loads((tmp_path / "fixture.json").read_text())
    assert saved["models"]["embedder"] == "hash-512" and saved["models"]["generator"] == "extractive"
    assert "| Answer correctness" in (tmp_path / "fixture.md").read_text()


def test_cli_ask(fixture_cfg, capsys):
    rc = main(
        [
            "--config",
            str(FIXTURES / "config.yaml"),
            "--docs",
            fixture_cfg.docs_dir,
            "--index-dir",
            fixture_cfg.index_dir,
            "ask",
            "Who may operate a tagged valve?",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "person named on the tag" in out and "valve-notes.txt" in out
