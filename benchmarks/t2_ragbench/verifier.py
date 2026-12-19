"""Table-integrity checks, financial numeric verification, and NLI/abstention calibration."""

from __future__ import annotations

import ast
import re
from typing import Any

from benchmarks.t2_ragbench.loader import FinancialDocument, TableBlock

NUM_TOKEN_RE = re.compile(r"(?<!\w)(?:\(\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)|-?\$?\s*\d[\d,]*(?:\.\d+)?%?)(?!\w)")
SCALE_RE = re.compile(
    r"(\(?-?\$?\s*\d[\d,]*(?:\.\d+)?\)?)\s*(%|percent|thousand|thousands|million|millions|billion|billions)?",
    re.IGNORECASE,
)


def parse_numeric_value(raw: str) -> float | None:
    """Parse a financial number string (handles $, commas, %, accounting parentheses, list strings)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Handle TAT-DQA original_answer strings like "['2019']" or "['7.4', 'million']"
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list) and parsed:
                s = " ".join(str(x) for x in parsed)
        except Exception:
            pass
    s = s.strip()
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    val = float(m.group(0))
    return -abs(val) if neg else val


def extract_numbers(text: str) -> list[float]:
    """Extract all numeric values from generated or reference text."""
    out: list[float] = []
    for m in NUM_TOKEN_RE.finditer(text or ""):
        v = parse_numeric_value(m.group(0))
        if v is not None:
            out.append(v)
    return out


def numeric_match(
    predicted_text: str, program_answer: str, original_answer: str = "", rel_tol: float = 0.02
) -> bool:
    """Check whether predicted_text contains a number matching the gold financial answer.

    Allows scale-factor equivalence (e.g. 0.14 vs 14%, or 3.8 million vs 3800 thousand)
    within rel_tol (default 2%) or abs_tol 0.02.
    """
    gold_vals: list[float] = []
    for raw in (program_answer, original_answer):
        v = parse_numeric_value(raw)
        if v is not None:
            gold_vals.append(v)
    if not gold_vals:
        # Non-numeric answer fallback: case-insensitive substring match
        ref = str(original_answer or program_answer).strip().lower()
        return bool(ref and ref in (predicted_text or "").lower())

    pred_vals = extract_numbers(predicted_text)
    if not pred_vals:
        return False

    scales = (1.0, 100.0, 0.01, 1000.0, 0.001, 1e6, 1e-6)
    for g in gold_vals:
        for p in pred_vals:
            for sc in scales:
                ps = p * sc
                if abs(ps - g) <= max(0.02, rel_tol * max(abs(g), 1e-9)):
                    return True
    return False


def numeric_grounding(answer_text: str, retrieved_texts: list[str]) -> float:
    """Fraction of answer numbers (excluding citation brackets [1]) present in retrieved context."""
    cleaned = re.sub(r"\[\d+\]", " ", answer_text or "")
    ans_nums = extract_numbers(cleaned)
    if not ans_nums:
        return 1.0
    ctx_nums = extract_numbers(" ".join(retrieved_texts))
    if not ctx_nums:
        return 0.0
    supported = 0
    for a in ans_nums:
        if any(abs(a - c) <= max(0.02, 0.01 * max(abs(c), 1e-9)) for c in ctx_nums):
            supported += 1
    return round(supported / len(ans_nums), 4)


def check_table_intact(retrieved_texts: list[str], gold_doc: FinancialDocument) -> bool:
    """Return True if at least one single retrieved passage holds a complete unbroken gold table.

    A table is considered intact when >=95% of its non-empty data row signatures appear
    together inside a single retrieved passage (not fragmented across separate chunks).
    """
    if not gold_doc.tables or not retrieved_texts:
        return False
    for tb in gold_doc.tables:
        sigs = _table_row_signatures(tb)
        if not sigs:
            continue
        for passage in retrieved_texts:
            norm_p = re.sub(r"\s+", " ", passage.lower())
            hits = sum(1 for sig in sigs if sig in norm_p)
            if hits / len(sigs) >= 0.95:
                return True
    return False


def _table_row_signatures(tb: TableBlock) -> list[str]:
    sigs: list[str] = []
    for row in tb.rows:
        non_empty = [re.sub(r"\s+", " ", c.strip().lower()) for c in row if c.strip()]
        # Skip pure index cell if present
        if len(non_empty) >= 2 and re.fullmatch(r"\d+", non_empty[0]):
            non_empty = non_empty[1:]
        if non_empty:
            # First meaningful cell + last numeric/value cell captures row integrity
            sigs.append(non_empty[0])
            if len(non_empty) > 1:
                sigs.append(non_empty[-1])
    return sigs


def abstention_metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    """Compute abstain precision, recall, F1, and false-abstain rate over answerable + unanswerable records."""
    tp = sum(1 for r in records if (not r["answerable"]) and r["abstained"])
    fp = sum(1 for r in records if r["answerable"] and r["abstained"])
    fn = sum(1 for r in records if (not r["answerable"]) and (not r["abstained"]))
    tn = sum(1 for r in records if r["answerable"] and (not r["abstained"]))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    n_ans = tp * 0 + (fp + tn)
    false_abstain = fp / n_ans if n_ans else 0.0
    return {
        "abstain_precision": round(prec, 4),
        "abstain_recall": round(rec, 4),
        "abstain_f1": round(f1, 4),
        "false_abstain_rate": round(false_abstain, 4),
        "tp_abstain": tp,
        "fp_abstain": fp,
        "fn_abstain": fn,
        "tn_answered": tn,
    }
