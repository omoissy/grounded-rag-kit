"""Deterministic stratified loader for G4KMU/t2-ragbench (FinQA, ConvFinQA, TAT-DQA).

Preserves full markdown table structure, headers, row labels, units, and surrounding narrative
paragraphs so both standard chunked retrievers and structure-aware tree retrievers can be
benchmarked fairly on identical documents and questions.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DATASET_ID = "G4KMU/t2-ragbench"
DATASET_LICENSE = "CC-BY-4.0"
SUBSET_SPLITS: dict[str, str] = {
    "FinQA": "test",
    "ConvFinQA": "turn_0",
    "TAT-DQA": "test",
}

UNIT_RE = re.compile(
    r"\b(millions?|billions?|thousands?|percent|%|usd|\$|eur|gbp|per\s+share|basis\s+points?)\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass
class TableBlock:
    table_id: str
    headers: list[str]
    rows: list[list[str]]
    row_labels: list[str]
    units: list[str]
    years: list[str]
    raw_markdown: str


@dataclass
class SectionBlock:
    section_id: str
    heading: str
    kind: str  # "narrative" | "table"
    text: str
    table: TableBlock | None = None


@dataclass
class FinancialDocument:
    doc_id: str
    subset: str
    company_name: str
    company_symbol: str
    report_year: str
    company_sector: str
    file_name: str
    page_number: str
    title: str
    full_text: str
    sections: list[SectionBlock] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)


@dataclass
class BenchmarkQuestion:
    question_id: str
    subset: str
    doc_id: str
    question: str
    answerable: bool
    program_answer: str
    original_answer: str
    company_name: str
    report_year: str
    note: str = ""


@dataclass
class BenchmarkSlice:
    seed: int
    dataset_id: str
    dataset_license: str
    documents: list[FinancialDocument]
    questions: list[BenchmarkQuestion]
    unanswerable_questions: list[BenchmarkQuestion]
    manifest: dict[str, Any]


def _clean_cell(cell: str) -> str:
    return re.sub(r"\s+", " ", cell.strip())


def parse_markdown_table(raw_md: str, table_id: str) -> TableBlock | None:
    """Parse a markdown pipe table into headers, rows, row labels, units and years."""
    lines = [ln.strip() for ln in raw_md.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return None
    parsed_rows: list[list[str]] = []
    for ln in lines:
        inner = ln.strip("|")
        cells = [_clean_cell(c) for c in inner.split("|")]
        # Skip markdown separator rows like |---:|:---|
        if cells and all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells if c):
            continue
        if any(cells):
            parsed_rows.append(cells)
    if len(parsed_rows) < 2:
        return None
    headers = parsed_rows[0]
    data_rows = parsed_rows[1:]
    row_labels: list[str] = []
    for r in data_rows:
        # Often FinQA tables have an integer index col 0 (0, 1, 2) and the label in col 1
        label = ""
        for cell in r[:2]:
            if cell and not re.fullmatch(r"\d+", cell):
                label = cell
                break
        if label:
            row_labels.append(label)
    units = sorted({m.group(0).lower() for m in UNIT_RE.finditer(raw_md)})
    years = sorted({m.group(1) for m in YEAR_RE.finditer(raw_md)})
    return TableBlock(
        table_id=table_id,
        headers=headers,
        rows=data_rows,
        row_labels=row_labels,
        units=units,
        years=years,
        raw_markdown=raw_md.strip(),
    )


def extract_tables_and_sections(
    doc_id: str,
    context: str,
    explicit_table: str = "",
    pre_text: str = "",
    post_text: str = "",
) -> tuple[list[SectionBlock], list[TableBlock]]:
    """Split a financial document into structured narrative and intact table blocks."""
    sections: list[SectionBlock] = []
    tables: list[TableBlock] = []

    if explicit_table and "|" in explicit_table:
        pre = (pre_text or "").strip()
        post = (post_text or "").strip()
        if pre:
            heading = _infer_heading(pre, default="Pre-table Narrative")
            sections.append(SectionBlock(f"{doc_id}::pre", heading, "narrative", pre))
        tb = parse_markdown_table(explicit_table, f"{doc_id}::table_0")
        if tb is not None:
            tables.append(tb)
            cap = _infer_table_heading(tb, pre)
            sections.append(SectionBlock(f"{doc_id}::table_0", cap, "table", tb.raw_markdown, table=tb))
        else:
            sections.append(
                SectionBlock(f"{doc_id}::table_0", "Financial Table", "narrative", explicit_table.strip())
            )
        if post:
            heading = _infer_heading(post, default="Post-table Notes")
            sections.append(SectionBlock(f"{doc_id}::post", heading, "narrative", post))
        return sections, tables

    # Parse mixed context (e.g. TAT-DQA) into contiguous table and narrative blocks
    lines = (context or "").splitlines()
    buf: list[str] = []
    in_table = False
    sec_idx = 0
    tbl_idx = 0
    last_heading = "Financial Report Excerpt"

    def flush() -> None:
        nonlocal buf, sec_idx, tbl_idx, last_heading
        text = "\n".join(buf).strip()
        buf = []
        if not text:
            return
        if in_table:
            tb = parse_markdown_table(text, f"{doc_id}::table_{tbl_idx}")
            if tb is not None:
                tables.append(tb)
                sections.append(
                    SectionBlock(
                        f"{doc_id}::table_{tbl_idx}",
                        last_heading or _infer_table_heading(tb, ""),
                        "table",
                        tb.raw_markdown,
                        table=tb,
                    )
                )
                tbl_idx += 1
                return
        heading = _infer_heading(text, default=last_heading)
        last_heading = heading
        sections.append(SectionBlock(f"{doc_id}::sec_{sec_idx}", heading, "narrative", text))
        sec_idx += 1

    for ln in lines:
        is_pipe = ln.strip().startswith("|") and ln.count("|") >= 2
        if is_pipe != in_table:
            flush()
            in_table = is_pipe
        buf.append(ln)
    flush()
    return sections, tables


def _infer_heading(text: str, default: str = "Section") -> str:
    first = text.splitlines()[0].strip() if text else ""
    first = re.sub(r"^#+\s*", "", first)
    if 4 <= len(first) <= 90:
        return first
    return default


def _infer_table_heading(tb: TableBlock, pre_text: str) -> str:
    if pre_text:
        last_line = [ln.strip() for ln in pre_text.splitlines() if ln.strip()][-1]
        if 4 <= len(last_line) <= 90:
            return last_line
    hdr = " | ".join(h for h in tb.headers if h)[:80]
    return f"Table: {hdr}" if hdr else "Financial Table"


def build_document(row: dict[str, Any], subset: str) -> FinancialDocument:
    doc_id = str(row["context_id"])
    company = str(row.get("company_name") or "Unknown Company").replace("-", " ").strip()
    if company.islower():
        company = company.title()
    symbol = str(row.get("company_symbol") or "").strip()
    year = str(row.get("report_year") or "").strip()
    sector = str(row.get("company_sector") or "").strip()
    file_name = str(row.get("file_name") or "").strip()
    page_num = str(row.get("page_number") or "").strip()
    title = f"{company} ({year})" + (f" [{symbol}]" if symbol else "")

    sections, tables = extract_tables_and_sections(
        doc_id=doc_id,
        context=str(row.get("context") or ""),
        explicit_table=str(row.get("table") or ""),
        pre_text=str(row.get("pre_text") or ""),
        post_text=str(row.get("post_text") or ""),
    )
    parts = [s.text for s in sections if s.text]
    full_text = "\n\n".join(parts) if parts else str(row.get("context") or "")
    return FinancialDocument(
        doc_id=doc_id,
        subset=subset,
        company_name=company,
        company_symbol=symbol,
        report_year=year,
        company_sector=sector,
        file_name=file_name,
        page_number=page_num,
        title=title,
        full_text=full_text,
        sections=sections,
        tables=tables,
    )


def _is_usable_row(row: dict[str, Any], subset: str) -> bool:
    q = str(row.get("question") or "").strip()
    ans = str(row.get("program_answer") or row.get("original_answer") or "").strip()
    if len(q) < 15 or not ans:
        return False
    doc = build_document(row, subset)
    if not doc.tables:
        return False
    # Require a non-trivial financial table (at least 2 data rows and >= 200 chars)
    if max(len(t.rows) for t in doc.tables) < 2 or max(len(t.raw_markdown) for t in doc.tables) < 200:
        return False
    return True


def _serialize_slice(sl: BenchmarkSlice) -> dict[str, Any]:
    return {
        "seed": sl.seed,
        "dataset_id": sl.dataset_id,
        "dataset_license": sl.dataset_license,
        "documents": [asdict(d) for d in sl.documents],
        "questions": [asdict(q) for q in sl.questions],
        "unanswerable_questions": [asdict(q) for q in sl.unanswerable_questions],
        "manifest": sl.manifest,
    }


def _deserialize_slice(data: dict[str, Any]) -> BenchmarkSlice:
    docs: list[FinancialDocument] = []
    for d in data["documents"]:
        tables = [TableBlock(**t) for t in d.get("tables", [])]
        tbl_map = {t.table_id: t for t in tables}
        sections = [
            SectionBlock(
                section_id=s["section_id"],
                heading=s["heading"],
                kind=s["kind"],
                text=s["text"],
                table=tbl_map.get(s["table"]["table_id"]) if s.get("table") else None,
            )
            for s in d.get("sections", [])
        ]
        docs.append(
            FinancialDocument(
                doc_id=d["doc_id"],
                subset=d["subset"],
                company_name=d["company_name"],
                company_symbol=d["company_symbol"],
                report_year=d["report_year"],
                company_sector=d["company_sector"],
                file_name=d["file_name"],
                page_number=d["page_number"],
                title=d["title"],
                full_text=d["full_text"],
                sections=sections,
                tables=tables,
            )
        )
    return BenchmarkSlice(
        seed=data["seed"],
        dataset_id=data["dataset_id"],
        dataset_license=data["dataset_license"],
        documents=docs,
        questions=[BenchmarkQuestion(**q) for q in data["questions"]],
        unanswerable_questions=[BenchmarkQuestion(**q) for q in data["unanswerable_questions"]],
        manifest=data["manifest"],
    )


def load_t2_ragbench(
    per_subset: int = 30,
    unanswerable_per_subset: int = 5,
    distractors_per_subset: int = 20,
    seed: int = 42,
    manifest_path: str | Path = "benchmarks/t2_ragbench/manifest.json",
    cache_path: str | Path = ".bench_cache/t2_ragbench_slice.json",
    force_refresh: bool = False,
) -> BenchmarkSlice:
    """Load a deterministic stratified slice of G4KMU/t2-ragbench from Hugging Face."""
    cache = Path(cache_path)
    if cache.exists() and not force_refresh:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if (
            cached.get("seed") == seed
            and len(cached.get("questions", [])) == per_subset * len(SUBSET_SPLITS)
            and len(cached.get("unanswerable_questions", [])) == unanswerable_per_subset * len(SUBSET_SPLITS)
        ):
            return _deserialize_slice(cached)

    from datasets import load_dataset

    rng = random.Random(seed)
    documents: list[FinancialDocument] = []
    questions: list[BenchmarkQuestion] = []
    unanswerable: list[BenchmarkQuestion] = []
    seen_doc_ids: set[str] = set()
    manifest_subsets: dict[str, Any] = {}

    for subset, split in SUBSET_SPLITS.items():
        ds = load_dataset(DATASET_ID, subset, split=split)
        # Group usable rows by unique context_id so every question has a distinct gold doc
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for row in ds:
            cid = str(row["context_id"])
            if cid in by_doc:
                continue
            if _is_usable_row(row, subset):
                by_doc[cid] = [dict(row)]

        doc_ids = sorted(by_doc.keys())
        rng.shuffle(doc_ids)
        need = per_subset + unanswerable_per_subset + distractors_per_subset
        if len(doc_ids) < need:
            raise RuntimeError(f"Subset {subset} only had {len(doc_ids)} usable docs; need {need}")

        ans_ids = doc_ids[:per_subset]
        unans_ids = doc_ids[per_subset : per_subset + unanswerable_per_subset]
        dist_ids = doc_ids[per_subset + unanswerable_per_subset : need]

        for cid in ans_ids:
            row = by_doc[cid][0]
            doc = build_document(row, subset)
            if doc.doc_id not in seen_doc_ids:
                documents.append(doc)
                seen_doc_ids.add(doc.doc_id)
            questions.append(
                BenchmarkQuestion(
                    question_id=str(row["id"]),
                    subset=subset,
                    doc_id=doc.doc_id,
                    question=str(row["question"]).strip(),
                    answerable=True,
                    program_answer=str(row.get("program_answer") or ""),
                    original_answer=str(row.get("original_answer") or ""),
                    company_name=doc.company_name,
                    report_year=doc.report_year,
                )
            )

        # Unanswerable / adversarial questions: real financial table questions whose gold
        # document is intentionally absent from the indexed corpus.
        for cid in unans_ids:
            row = by_doc[cid][0]
            doc = build_document(row, subset)
            unanswerable.append(
                BenchmarkQuestion(
                    question_id=f"unans::{row['id']}",
                    subset=subset,
                    doc_id=doc.doc_id,
                    question=str(row["question"]).strip(),
                    answerable=False,
                    program_answer="",
                    original_answer="",
                    company_name=doc.company_name,
                    report_year=doc.report_year,
                    note="Gold filing intentionally excluded from corpus to test abstention calibration.",
                )
            )

        for cid in dist_ids:
            row = by_doc[cid][0]
            doc = build_document(row, subset)
            if doc.doc_id not in seen_doc_ids:
                documents.append(doc)
                seen_doc_ids.add(doc.doc_id)

        manifest_subsets[subset] = {
            "split": split,
            "answerable_question_ids": [q.question_id for q in questions if q.subset == subset],
            "unanswerable_question_ids": [q.question_id for q in unanswerable if q.subset == subset],
            "gold_doc_ids": ans_ids,
            "distractor_doc_ids": dist_ids,
        }

    manifest_hash = hashlib.sha256(json.dumps(manifest_subsets, sort_keys=True).encode("utf-8")).hexdigest()[
        :16
    ]
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_license": DATASET_LICENSE,
        "seed": seed,
        "n_corpus_docs": len(documents),
        "n_answerable_questions": len(questions),
        "n_unanswerable_questions": len(unanswerable),
        "slice_hash": manifest_hash,
        "subsets": manifest_subsets,
    }

    sl = BenchmarkSlice(
        seed=seed,
        dataset_id=DATASET_ID,
        dataset_license=DATASET_LICENSE,
        documents=documents,
        questions=questions,
        unanswerable_questions=unanswerable,
        manifest=manifest,
    )

    mp = Path(manifest_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(_serialize_slice(sl)), encoding="utf-8")
    return sl
