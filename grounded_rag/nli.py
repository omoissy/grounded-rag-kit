"""Claim-level verification with an NLI cross-encoder (default: DeBERTa-v3-base trained on MNLI+FEVER+ANLI).

Why this model: cross-encoder/nli-deberta-v3-small (SNLI+MNLI) labels a claim "neutral" as soon as the premise
holds more than the claim, even when the claim is copied verbatim from it. Passages are multi-sentence, so that
model under-reported groundedness badly (see docs/REPORT.md, error analysis).

Each answer sentence is a claim. For every claim we ask: does a cited chunk entail it?
  groundedness       share of claims entailed by at least one retrieved chunk
  citation_recall    share of claims entailed by the chunks they cite (ALCE-style)
  citation_precision share of cited chunks that entail at least one claim
Extension point: replace NLIVerifier with any object exposing verify(answer, hits, cited).
"""

from __future__ import annotations

import re

import numpy as np

from grounded_rag.text import sentences, tokens

ENTAIL_THRESHOLD = 0.5


def split_claims(answer: str) -> list[tuple[str, list[int]]]:
    """Return (claim text, [cited passage numbers]) for each sentence with real content."""
    out: list[tuple[str, list[int]]] = []
    for s in sentences(answer):
        lead = re.match(r"^(\s*\[\d+\])+", s)
        if lead and out:  # "... each year. [1] Next claim" -> [1] belongs to the previous sentence
            out[-1][1].extend(int(m) for m in re.findall(r"\d+", lead.group(0)))
            s = s[lead.end() :]
        marks = [int(m) for m in re.findall(r"\[(\d+)\]", s)]
        text = re.sub(r"\s*\[\d+\]", "", s).strip()
        if len(tokens(text)) >= 2:
            out.append((text, marks))
        elif marks and out:  # "... each year. [1]" -> the marker belongs to the previous sentence
            out[-1][1].extend(marks)
    return out


class NLIVerifier:
    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-small"):
        from sentence_transformers import CrossEncoder

        self.name = model
        self.model = CrossEncoder(model, device="cpu", model_kwargs={"dtype": "float32"})
        labels = {v.lower(): k for k, v in self.model.model.config.id2label.items()}
        self.entail_idx = labels["entailment"]

    def entail(self, premises: list[str], hypothesis: str) -> np.ndarray:
        logits = np.asarray(self.model.predict([(p, hypothesis) for p in premises], batch_size=16))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, self.entail_idx]

    def verify(self, answer: str, contexts: list[str], cited: list[int]) -> dict:
        """contexts: texts of the retrieved passages [1..n]; cited: passage numbers the answer cites."""
        claims = split_claims(answer)
        if not claims or not contexts:
            return {"groundedness": 0.0, "citation_recall": 0.0, "citation_precision": 0.0, "claims": []}
        rows, used = [], {i: False for i in cited}
        for text, marks in claims:
            probs = self.entail(contexts, text)
            own = [m for m in (marks or cited) if 1 <= m <= len(contexts)]
            cited_ok = any(probs[m - 1] >= ENTAIL_THRESHOLD for m in own)
            for m in own:
                if probs[m - 1] >= ENTAIL_THRESHOLD:
                    used[m] = True
            rows.append(
                {"claim": text, "max_entail": round(float(probs.max()), 3), "cited_entails": cited_ok}
            )
        return {
            "groundedness": round(float(np.mean([r["max_entail"] >= ENTAIL_THRESHOLD for r in rows])), 3),
            "citation_recall": round(float(np.mean([r["cited_entails"] for r in rows])), 3),
            "citation_precision": round(sum(used.values()) / len(used), 3) if used else 0.0,
            "claims": rows,
        }
