"""Re-download the sample OSHA documents into docs/ and verify their checksums.

The PDFs are already committed; run this to check them or restore them: python scripts/fetch_docs.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://www.osha.gov/sites/default/files/publications/"
DOCS = {
    # local name: (OSHA file, sha256)
    "lockout-tagout.pdf": (
        "OSHAFS3529.pdf",
        "236099f278a1eefc9507891af6c6e9d3906dddcd85f636a907ec8bd1b718c0b5",
    ),
    "confined-space-atmospheric-testing.pdf": (
        "ATMOSPHERIC_TEST_CONFINED.pdf",
        "38ec2bafa8e6fe28e7f6b4c63b0785544558f4cc9957017bfaf97cbf5670d210",
    ),
    "permit-required-confined-spaces.pdf": (
        "confined_space_permit.pdf",
        "1b2cfb5edeb1931833d757e6b5dadad0a63c4dcef974672e80ef6e2b2e597b3c",
    ),
    "hydrogen-sulfide.pdf": (
        "HYDROGEN_SULFIDE_FACT.pdf",
        "396c9cf2641ec9303c3d81202b3eaaa797bf4a058b76b0b7b08d90282b9d3175",
    ),
    "carbon-monoxide.pdf": (
        "CARBONMONOXIDE-FACTSHEET.pdf",
        "894dc7a56bc28c8aaa2674e45cec413c9cf04f08f9ededa17f1471962cd25102",
    ),
    "amputations.pdf": (
        "AMPUTATION-FACTSHEET.pdf",
        "6396c012a8880a76bef13e66031ba50d1a1dd8b7aba292b801dddfb6bd1d4cc8",
    ),
}
# osha.gov rejects requests without a browser-like user agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) grounded-rag-kit-fetch"}


def main(dest: str = "docs") -> int:
    out = Path(dest)
    out.mkdir(exist_ok=True)
    bad = 0
    for name, (remote, sha) in DOCS.items():
        path = out / name
        if not path.exists():
            req = urllib.request.Request(BASE + remote, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        ok = got == sha
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {name}  ({BASE + remote})")
    if bad:
        print(f"{bad} file(s) differ from the recorded checksum (OSHA may have updated them).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
