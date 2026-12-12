"""Small text helpers shared by retrieval, guardrail and eval."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a an and are as at be been being by can do does for from has have how i if in into is it its
    may must of on or should that the their them there these they this to was were what when where
    which who why will with you your not no than then also any all
    """.split()
)


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?•])\s+|\s•\s", text) if s.strip()]


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))
