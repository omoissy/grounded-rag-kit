"""The whole pipeline in one place: load -> chunk -> index -> retrieve -> (rerank) -> generate -> verify -> guardrail."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from grounded_rag.chunker import Chunk, chunk_sections
from grounded_rag.config import Config
from grounded_rag.embed import make_embedder
from grounded_rag.generator import make_generator
from grounded_rag.guardrail import Guardrail, lexical_support, model_abstained
from grounded_rag.loader import IGNORED_FILES, READERS, load_dir
from grounded_rag.retriever import Hit, HybridRetriever
from grounded_rag.text import sentences, tokens
from grounded_rag.tracing import Tracer

NO_ANSWER = "Not enough evidence in the documents to answer this."


@dataclass
class Citation:
    n: int  # passage number the answer refers to, e.g. [1]
    source: str
    locator: str
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    confidence: float
    needs_review: bool
    abstained: bool
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)
    verification: dict = field(default_factory=dict)
    raw: str = ""
    latency_s: float = 0.0
    trace: dict = field(default_factory=dict)
    retrieved: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def docs_fingerprint(docs_dir: str | Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(docs_dir).rglob("*")):
        if p.is_file() and p.suffix.lower() in READERS and p.name not in IGNORED_FILES:
            h.update(p.name.encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def best_snippet(chunk: Chunk, against: str, max_chars: int = 240) -> str:
    want = set(tokens(against))
    best = max(sentences(chunk.text) or [chunk.text], key=lambda s: len(want & set(tokens(s))))
    return best if len(best) <= max_chars else best[: max_chars - 1].rstrip() + "…"


def cited_numbers(raw: str, hits: list[Hit]) -> list[int]:
    """Passage numbers the model wrote as [n]; else the passage the answer overlaps most."""
    marked = [int(n) for n in re.findall(r"\[(\d+)\]", raw) if 1 <= int(n) <= len(hits)]
    if marked:
        return list(dict.fromkeys(marked))
    words = set(tokens(raw))
    best = max(range(len(hits)), key=lambda i: len(words & set(tokens(hits[i].chunk.text))))
    return [best + 1]


class RAG:
    def __init__(
        self,
        cfg: Config | None = None,
        embedder=None,
        generator=None,
        guardrail=None,
        reranker=None,
        verifier=None,
    ):
        self.cfg = cfg or Config.load()
        self.embedder = embedder or make_embedder(self.cfg.embedder, self.cfg.embed_model)
        self._generator, self._verifier = generator, verifier
        if reranker is None and self.cfg.reranker:
            from grounded_rag.rerank import CrossEncoderReranker

            reranker = CrossEncoderReranker(self.cfg.reranker)
        self.guardrail = guardrail or Guardrail.from_file(self.cfg.calibration, self.cfg.min_confidence)
        self.retriever = HybridRetriever(
            self.embedder, self.cfg.retrieval_mode, reranker, self.cfg.rerank_candidates
        )

    @property
    def generator(self):
        if self._generator is None:  # lazy, so "grk index" never loads the LLM
            self._generator = make_generator(self.cfg)
        return self._generator

    @property
    def verifier(self):
        if self._verifier is None and self.cfg.verify:
            from grounded_rag.nli import NLIVerifier

            self._verifier = NLIVerifier(self.cfg.nli_model)
        return self._verifier

    def index(self, force: bool = False) -> int:
        """Build the index, or reuse the saved one if docs, embedder and chunking are unchanged."""
        key = {
            "docs_fingerprint": docs_fingerprint(self.cfg.docs_dir),
            "embedder": self.embedder.name,
            "chunker": self.cfg.chunker,
            "chunk_words": self.cfg.chunk_words,
            "chunk_overlap": self.cfg.chunk_overlap,
        }
        meta_path = Path(self.cfg.index_dir) / "meta.json"
        if not force and meta_path.exists():
            meta = self.retriever.load(self.cfg.index_dir)
            if all(meta.get(k) == v for k, v in key.items()):
                return len(self.retriever.chunks)
        chunks = chunk_sections(
            load_dir(self.cfg.docs_dir),
            self.cfg.chunk_words,
            self.cfg.chunk_overlap,
            self.cfg.chunker,
            self.embedder,
        )
        self.retriever.build(chunks)
        self.retriever.save(self.cfg.index_dir, {**key, "chunks": len(chunks)})
        return len(chunks)

    def retrieve(self, question: str, tracer: Tracer | None = None) -> list[Hit]:
        tracer = tracer or Tracer()
        if self.retriever.bm25 is None:
            self.index()
        expansion = ""
        if self.cfg.hyde:
            with tracer.span("hyde"):
                expansion = self.generator.hypothetical(question)
        with tracer.span(
            "retrieve", mode=self.cfg.retrieval_mode, k=self.cfg.top_k, rerank=bool(self.retriever.reranker)
        ):
            return self.retriever.search(question, self.cfg.top_k, expansion)

    def ask(self, question: str, tracer: Tracer | None = None) -> Answer:
        tracer = tracer or Tracer()
        with tracer.span("ask") as root:
            hits = self.retrieve(question, tracer)
            with tracer.span("generate", model=self.generator.name):
                raw = self.generator.generate(question, hits)
            cited = cited_numbers(raw, hits)
            features = {
                "retrieval": max(h.dense for h in hits),
                "rerank": 1 / (1 + math.exp(-hits[0].rerank)) if hits[0].rerank is not None else 0.5,
                "lexical": lexical_support(raw, [hits[n - 1].chunk.text for n in cited]),
                "model_abstained": model_abstained(raw),
            }
            verification: dict = {}
            if self.verifier is not None and not features["model_abstained"]:
                with tracer.span("verify", model=self.verifier.name):
                    verification = self.verifier.verify(raw, [h.chunk.text for h in hits], cited)
            features["grounded"] = verification.get("groundedness", features["lexical"])
            verdict = self.guardrail.check(features)
            root["abstained"] = verdict.abstain
        # When withheld, still show the closest evidence so a reviewer can act on it.
        shown = [1, 2][: len(hits)] if verdict.abstain else cited
        anchor = question if verdict.abstain else raw
        citations = [
            Citation(
                n,
                hits[n - 1].chunk.source,
                hits[n - 1].chunk.locator,
                best_snippet(hits[n - 1].chunk, anchor),
            )
            for n in shown
        ]
        return Answer(
            question=question,
            text=NO_ANSWER if verdict.abstain else raw,
            citations=citations,
            confidence=verdict.confidence,
            needs_review=verdict.needs_review,
            abstained=verdict.abstain,
            reasons=verdict.reasons,
            features={k: round(float(v), 4) for k, v in features.items()},
            verification=verification,
            raw=raw,
            latency_s=round(tracer.spans[-1]["ms"] / 1000, 3),
            trace=tracer.to_dict(),
            retrieved=[
                {"n": i, "id": h.chunk.id, "source": h.chunk.source, "score": round(h.score, 4)}
                for i, h in enumerate(hits, 1)
            ],
        )
