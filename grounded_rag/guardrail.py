"""Selective answering: answer only when the evidence is strong enough, else withhold and flag for review.

Features (all cheap, all explainable):
  retrieval    cosine similarity of the best retrieved chunk to the question
  rerank       sigmoid of the best cross-encoder score (0.5 when no reranker)
  grounded     NLI groundedness of the answer (falls back to lexical support without NLI)
  lexical      share of answer content words found in the cited chunks
confidence = sigmoid(w . features + b). Weights come from configs/calibration.json, which
"grk bench" fits on the dev split (Platt-style logistic regression); without it, a documented prior is used.
If the model itself says NOT ENOUGH EVIDENCE, confidence is 0.

Extension point: replace Guardrail.score / Guardrail.check (e.g. a learned verifier).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from grounded_rag.generator import ABSTAIN
from grounded_rag.text import tokens

FEATURES = ("retrieval", "rerank", "grounded", "lexical")
# Uncalibrated prior: centred so that retrieval 0.6 + full grounding ~ 0.5 confidence.
PRIOR = {"weights": [4.0, 1.0, 3.0, 2.0], "bias": -7.0, "threshold": 0.5, "source": "prior"}


@dataclass
class Verdict:
    abstain: bool
    needs_review: bool
    confidence: float
    features: dict
    reasons: list[str] = field(default_factory=list)


def lexical_support(answer: str, contexts: list[str]) -> float:
    words = tokens(re.sub(r"\[\d+\]", " ", answer))
    if not words:
        return 0.0
    ctx = set(tokens(" ".join(contexts)))
    return sum(w in ctx for w in words) / len(words)


def model_abstained(raw: str) -> bool:
    return ABSTAIN.lower() in raw.lower() or not raw.strip()


class Guardrail:
    def __init__(self, calibration: dict | None = None, threshold: float | None = None):
        self.cal = calibration or PRIOR
        self.threshold = threshold if threshold is not None else self.cal["threshold"]

    @classmethod
    def from_file(cls, path: str, default_threshold: float = 0.5) -> Guardrail:
        p = Path(path) if path else None
        if p and p.exists():
            return cls(json.loads(p.read_text()))
        return cls(dict(PRIOR, threshold=default_threshold))

    def score(self, features: dict) -> float:
        if features.get("model_abstained"):
            return 0.0
        z = self.cal["bias"] + sum(
            w * features[f] for w, f in zip(self.cal["weights"], FEATURES, strict=True)
        )
        return 1.0 / (1.0 + math.exp(-z))

    def check(self, features: dict) -> Verdict:
        conf = round(self.score(features), 3)
        reasons = []
        if features.get("model_abstained"):
            reasons.append("model found no answer in the evidence")
        elif conf < self.threshold:
            weakest = min(FEATURES[:1] + FEATURES[2:], key=lambda f: features[f])
            reasons.append(
                f"confidence {conf:.2f} < {self.threshold:.2f} (weakest signal: {weakest} {features[weakest]:.2f})"
            )
        flagged = bool(reasons)
        return Verdict(flagged, flagged, conf, features, reasons)
