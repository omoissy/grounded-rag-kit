"""Freeze the dev/test split of an eval file. Deterministic: a seeded hash of each id, stratified by answerable.

python scripts/assign_splits.py eval/osha_qa.jsonl --dev-frac 0.4 --seed 13
Re-running gives the same split; adding questions never moves existing ones across a stratum boundary
unless the stratum size changes, so freeze before running experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def assign(rows: list[dict], dev_frac: float, seed: int) -> list[dict]:
    for flag in (True, False):
        stratum = [r for r in rows if r["answerable"] is flag]
        stratum.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
        n_dev = round(len(stratum) * dev_frac)
        for i, r in enumerate(stratum):
            r["split"] = "dev" if i < n_dev else "test"
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dev-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    p = Path(a.path)
    rows = assign([json.loads(x) for x in p.read_text().splitlines() if x.strip()], a.dev_frac, a.seed)
    keys = ["id", "split", "question", "answerable", "key_facts", "sources"]
    p.write_text("".join(json.dumps({k: r[k] for k in keys}) + "\n" for r in rows))
    for s in ("dev", "test"):
        part = [r for r in rows if r["split"] == s]
        print(s, len(part), "answerable", sum(r["answerable"] for r in part))


if __name__ == "__main__":
    main()
