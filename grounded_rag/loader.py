"""Loader: turn files in docs/ into sections that each carry a citable locator.

Extension point: add a reader to READERS for a new file type (e.g. ".html", ".docx").
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

# Project notes that live next to the sample corpus in docs/ are not corpus documents.
IGNORED_FILES = {"SOURCES.md", "README.md", "REPORT.md", "ISSUES.md"}


@dataclass
class Section:
    source: str  # file name, e.g. "OSHAFS3529.pdf"
    locator: str  # where in the file, e.g. "p. 2" or "§ Lockout steps"
    text: str


def _clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join hyphenated line breaks
    return re.sub(r"\s+", " ", text).strip()


def read_pdf(path: Path) -> Iterator[Section]:
    from pypdf import PdfReader

    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            yield Section(path.name, f"p. {i}", text)


def read_markdown(path: Path) -> Iterator[Section]:
    heading, buf = "top", []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if _clean("\n".join(buf)):
                yield Section(path.name, f"§ {heading}", _clean("\n".join(buf)))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if _clean("\n".join(buf)):
        yield Section(path.name, f"§ {heading}", _clean("\n".join(buf)))


def read_text(path: Path) -> Iterator[Section]:
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8"))
    for i, block in enumerate(blocks, start=1):
        if _clean(block):
            yield Section(path.name, f"¶ {i}", _clean(block))


READERS: dict[str, Callable[[Path], Iterator[Section]]] = {
    ".pdf": read_pdf,
    ".md": read_markdown,
    ".txt": read_text,
}


def load_dir(docs_dir: str | Path) -> list[Section]:
    root = Path(docs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Docs folder not found: {root}")
    sections: list[Section] = []
    for path in sorted(root.rglob("*")):
        reader = READERS.get(path.suffix.lower())
        if reader and path.is_file() and path.name not in IGNORED_FILES:
            sections.extend(reader(path))
    return sections
