from pathlib import Path

import pytest

from grounded_rag.chunker import chunk_sections
from grounded_rag.loader import Section, load_dir

FIXTURES = Path(__file__).parent / "fixtures" / "docs"
SAMPLE_PDF = Path(__file__).parents[1] / "docs" / "lockout-tagout.pdf"


def test_markdown_sections_keep_heading_locators():
    secs = [s for s in load_dir(FIXTURES) if s.source == "pump-sop.md"]
    assert [s.locator for s in secs] == ["§ Before restart", "§ Startup limits", "§ Shutdown"]
    assert "10 seconds" in secs[1].text


def test_text_paragraph_locators():
    secs = [s for s in load_dir(FIXTURES) if s.source == "valve-notes.txt"]
    assert [s.locator for s in secs] == ["¶ 1", "¶ 2", "¶ 3"]


def test_ignores_sources_file_and_unknown_types(tmp_path):
    (tmp_path / "SOURCES.md").write_text("# Sources\nhttps://example.com")
    (tmp_path / "REPORT.md").write_text("# Report\nnot a corpus document")
    (tmp_path / "ISSUES.md").write_text("# Issues\nnot a corpus document")
    (tmp_path / "data.csv").write_text("a,b")
    (tmp_path / "note.txt").write_text("hello world")
    assert [s.source for s in load_dir(tmp_path)] == ["note.txt"]


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dir(tmp_path / "nope")


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample PDF not present")
def test_pdf_pages_are_citable():
    secs = [s for s in load_dir(SAMPLE_PDF.parent) if s.source == SAMPLE_PDF.name]
    assert secs[0].locator == "p. 1" and "1910.147" in secs[0].text


def test_chunker_overlap_and_ids():
    sec = Section("a.txt", "¶ 1", " ".join(f"w{i}" for i in range(250)))
    chunks = chunk_sections([sec], size=100, overlap=20)
    assert len(chunks) == 3
    assert chunks[1].text.split()[0] == "w80"  # 20-word overlap
    assert len({c.id for c in chunks}) == 3
    assert all(c.locator == "¶ 1" for c in chunks)


def test_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_sections([], size=10, overlap=10)
