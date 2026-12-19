"""Six free, open-source retrieval arms for table-heavy financial RAG on CPU.

Arms:
  1. bm25              - BM25Okapi over standard overlapping text chunks
  2. dense             - BAAI/bge-small-en-v1.5 cosine similarity over standard chunks
  3. hybrid            - Reciprocal Rank Fusion (RRF, k=60) of bm25 + dense
  4. hybrid_rerank     - hybrid top-20 reranked by cross-encoder/ms-marco-MiniLM-L-6-v2
  5. late_interaction  - ColBERT-style token-level MaxSim over contextual BGE token embeddings
  6. vectorless_tree   - PageIndex-style hierarchical document/section/table tree traversal
                         (zero vector embeddings; preserves whole tables intact)
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from benchmarks.t2_ragbench.loader import FinancialDocument, TableBlock
from grounded_rag.embed import Embedder, SentenceTransformerEmbedder
from grounded_rag.rerank import CrossEncoderReranker
from grounded_rag.text import tokens

ARM_NAMES = (
    "bm25",
    "dense",
    "hybrid",
    "hybrid_rerank",
    "late_interaction",
    "vectorless_tree",
)

YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
TABLE_INTENT_RE = re.compile(
    r"\b(how much|what was|what were|what is|total|sum|average|percentage|percent|ratio|change|"
    r"increase|decrease|difference|growth|exceed|highest|lowest|revenue|income|cash|assets|"
    r"liabilities|expense|margin|ebitda|volume|shares|million|billion|thousand)\b",
    re.IGNORECASE,
)


@dataclass
class Passage:
    passage_id: str
    doc_id: str
    locator: str
    text: str
    kind: str = "chunk"  # "chunk" | "table" | "narrative"


@dataclass
class RetrievalHit:
    passage: Passage
    score: float
    rank: int


def chunk_documents(
    documents: list[FinancialDocument],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Passage]:
    """Standard fixed-size character chunking with overlap (representative of naive RAG pipelines).

    Prepends [Company | Year] to each chunk so chunked arms have fair access to filing metadata,
    while large tables still get split across chunk boundaries.
    """
    passages: list[Passage] = []
    step = max(1, chunk_size - overlap)
    for doc in documents:
        prefix = f"[{doc.company_name} | {doc.report_year}] "
        text = doc.full_text.strip()
        if not text:
            continue
        if len(text) <= chunk_size:
            passages.append(
                Passage(
                    passage_id=f"{doc.doc_id}::c0",
                    doc_id=doc.doc_id,
                    locator=f"{doc.title} · chunk 1",
                    text=prefix + text,
                    kind="chunk",
                )
            )
            continue
        idx = 0
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if piece:
                passages.append(
                    Passage(
                        passage_id=f"{doc.doc_id}::c{idx}",
                        doc_id=doc.doc_id,
                        locator=f"{doc.title} · chunk {idx + 1}",
                        text=prefix + piece,
                        kind="chunk",
                    )
                )
                idx += 1
            if end >= len(text):
                break
            start += step
    return passages


# ---------------------------------------------------------------------------
# ColBERT-style Late Interaction (token-level MaxSim)
# ---------------------------------------------------------------------------


class TokenEncoder(Protocol):
    name: str

    def encode_tokens(self, text: str, max_length: int = 192) -> np.ndarray:
        """Return L2-normalized token embedding matrix of shape (n_tokens, dim)."""
        ...


class TransformerTokenEncoder:
    """Contextual token embeddings from an open HuggingFace encoder (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", num_threads: int = 4):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(max(1, num_threads))
        self.name = f"maxsim:{model_name}"
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.special_ids = set(self.tokenizer.all_special_ids)

    def encode_tokens(self, text: str, max_length: int = 192) -> np.ndarray:
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        with self.torch.inference_mode():
            out = self.model(**enc).last_hidden_state[0].cpu().numpy().astype(np.float32)
        ids = enc["input_ids"][0].tolist()
        keep = [i for i, tid in enumerate(ids) if tid not in self.special_ids]
        vecs = out[keep] if keep else out[:1]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vecs / norms).astype(np.float32)


class HashTokenEncoder:
    """Fast deterministic token-level encoder for offline unit tests (no model download)."""

    def __init__(self, dim: int = 64):
        self.name = f"hash-maxsim-{dim}"
        self.dim = dim

    def encode_tokens(self, text: str, max_length: int = 192) -> np.ndarray:
        toks = tokens(text)[:max_length] or ["empty"]
        mat = np.zeros((len(toks), self.dim), dtype=np.float32)
        for i, tok in enumerate(toks):
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            for j in range(4):
                idx = int.from_bytes(h[j * 2 : j * 2 + 2], "big") % self.dim
                sign = 1.0 if (h[8 + j] % 2 == 0) else -1.0
                mat[i, idx] += sign
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (mat / norms).astype(np.float32)


def maxsim_score(query_vecs: np.ndarray, doc_vecs: np.ndarray) -> float:
    """ColBERT-style MaxSim: average over query tokens of max cosine similarity to any doc token."""
    if query_vecs.size == 0 or doc_vecs.size == 0:
        return 0.0
    sim = query_vecs @ doc_vecs.T  # (Q, D)
    return float(sim.max(axis=1).mean())


# ---------------------------------------------------------------------------
# PageIndex-style Vectorless Structure-Based Tree Index (zero embeddings)
# ---------------------------------------------------------------------------


@dataclass
class LeafTreeNode:
    node_id: str
    doc_id: str
    section_heading: str
    kind: str  # "table" | "narrative"
    passage: Passage
    headers_tokens: set[str] = field(default_factory=set)
    row_label_tokens: set[str] = field(default_factory=set)
    unit_tokens: set[str] = field(default_factory=set)
    years: set[str] = field(default_factory=set)
    all_tokens: list[str] = field(default_factory=list)


@dataclass
class SectionTreeNode:
    section_id: str
    heading: str
    heading_tokens: set[str]
    leaves: list[LeafTreeNode] = field(default_factory=list)


@dataclass
class DocumentTreeNode:
    doc_id: str
    title: str
    company_name: str
    company_symbol: str
    report_year: str
    sector: str
    company_tokens: set[str]
    years: set[str]
    schema_tokens: list[str]
    sections: list[SectionTreeNode] = field(default_factory=list)


class VectorlessTreeRetriever:
    """PageIndex-style hierarchical document -> section -> intact-table tree navigator.

    Uses ZERO vector embeddings. Preserves every financial table intact as a single leaf node
    and navigates via two-stage structured routing:
      Stage 1: Document root routing (company/symbol match + year match + schema/content BM25)
      Stage 2: Section & table-schema traversal (column headers, row labels, units, years, BM25)
    """

    def __init__(self, documents: list[FinancialDocument], top_docs: int = 12):
        self.top_docs = top_docs
        self.doc_nodes: list[DocumentTreeNode] = []
        self.all_leaves: list[LeafTreeNode] = []
        self.leaf_idx_by_id: dict[str, int] = {}

        for doc in documents:
            doc_years: set[str] = set()
            if doc.report_year:
                doc_years.add(doc.report_year)
            schema_parts = [doc.company_name, doc.company_symbol, doc.report_year, doc.company_sector]
            sec_nodes: list[SectionTreeNode] = []

            for sec in doc.sections:
                sec_leaves: list[LeafTreeNode] = []
                if sec.kind == "table" and sec.table is not None:
                    tb: TableBlock = sec.table
                    doc_years.update(tb.years)
                    hdr_toks = set(tokens(" ".join(tb.headers)))
                    row_toks = set(tokens(" ".join(tb.row_labels)))
                    unit_toks = set(tokens(" ".join(tb.units)))
                    schema_parts.extend(tb.headers)
                    schema_parts.extend(tb.row_labels)
                    schema_parts.extend(tb.units)
                    full_passage = (
                        f"[{doc.company_name} | {doc.report_year} | {sec.heading}]\n{tb.raw_markdown}"
                    )
                    passage = Passage(
                        passage_id=f"{sec.section_id}::leaf",
                        doc_id=doc.doc_id,
                        locator=f"{doc.title} · {sec.heading} (intact table)",
                        text=full_passage,
                        kind="table",
                    )
                    leaf = LeafTreeNode(
                        node_id=passage.passage_id,
                        doc_id=doc.doc_id,
                        section_heading=sec.heading,
                        kind="table",
                        passage=passage,
                        headers_tokens=hdr_toks,
                        row_label_tokens=row_toks,
                        unit_tokens=unit_toks,
                        years=set(tb.years) | ({doc.report_year} if doc.report_year else set()),
                        all_tokens=tokens(full_passage),
                    )
                    sec_leaves.append(leaf)
                else:
                    # Keep narrative paragraphs readable without fragmenting tables
                    full_passage = f"[{doc.company_name} | {doc.report_year} | {sec.heading}]\n{sec.text}"
                    passage = Passage(
                        passage_id=f"{sec.section_id}::leaf",
                        doc_id=doc.doc_id,
                        locator=f"{doc.title} · {sec.heading}",
                        text=full_passage,
                        kind="narrative",
                    )
                    nar_years = set(YEAR_RE.findall(sec.text))
                    doc_years.update(nar_years)
                    leaf = LeafTreeNode(
                        node_id=passage.passage_id,
                        doc_id=doc.doc_id,
                        section_heading=sec.heading,
                        kind="narrative",
                        passage=passage,
                        years=nar_years | ({doc.report_year} if doc.report_year else set()),
                        all_tokens=tokens(full_passage),
                    )
                    sec_leaves.append(leaf)

                for lf in sec_leaves:
                    self.leaf_idx_by_id[lf.node_id] = len(self.all_leaves)
                    self.all_leaves.append(lf)

                sec_nodes.append(
                    SectionTreeNode(
                        section_id=sec.section_id,
                        heading=sec.heading,
                        heading_tokens=set(tokens(sec.heading)),
                        leaves=sec_leaves,
                    )
                )

            schema_toks = tokens(" ".join(schema_parts) + " " + doc.full_text)
            comp_toks = set(tokens(doc.company_name + " " + doc.company_symbol))
            self.doc_nodes.append(
                DocumentTreeNode(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    company_name=doc.company_name,
                    company_symbol=doc.company_symbol,
                    report_year=doc.report_year,
                    sector=doc.company_sector,
                    company_tokens=comp_toks,
                    years=doc_years,
                    schema_tokens=schema_toks,
                    sections=sec_nodes,
                )
            )

        self.doc_bm25 = BM25Okapi([d.schema_tokens or ["empty"] for d in self.doc_nodes])
        self.leaf_bm25 = BM25Okapi([lf.all_tokens or ["empty"] for lf in self.all_leaves])

    def search(self, query: str, k: int = 5) -> list[RetrievalHit]:
        q_toks = tokens(query)
        q_set = set(q_toks)
        q_years = set(YEAR_RE.findall(query))
        q_lower = query.lower()
        wants_table = bool(TABLE_INTENT_RE.search(query))

        # Stage 1: Route through document root nodes
        doc_bm25_scores = self.doc_bm25.get_scores(q_toks) if q_toks else np.zeros(len(self.doc_nodes))
        max_doc_bm25 = float(doc_bm25_scores.max()) if len(doc_bm25_scores) else 0.0

        doc_ranked: list[tuple[float, DocumentTreeNode]] = []
        for idx, dnode in enumerate(self.doc_nodes):
            bm_norm = (float(doc_bm25_scores[idx]) / max_doc_bm25) if max_doc_bm25 > 0 else 0.0
            comp_exact = 1.0 if (dnode.company_name and dnode.company_name.lower() in q_lower) else 0.0
            comp_overlap = (
                len(q_set & dnode.company_tokens) / max(1, len(dnode.company_tokens))
                if dnode.company_tokens
                else 0.0
            )
            year_match = (len(q_years & dnode.years) / len(q_years)) if q_years else 0.0
            root_score = 0.50 * bm_norm + 0.30 * max(comp_exact, comp_overlap) + 0.20 * year_match
            doc_ranked.append((root_score, dnode))

        doc_ranked.sort(key=lambda x: x[0], reverse=True)
        shortlist = doc_ranked[: self.top_docs]

        # Stage 2: Traverse sections -> intact table / narrative leaves
        leaf_bm25_scores = self.leaf_bm25.get_scores(q_toks) if q_toks else np.zeros(len(self.all_leaves))
        max_leaf_bm25 = float(leaf_bm25_scores.max()) if len(leaf_bm25_scores) else 0.0

        scored_leaves: list[tuple[float, LeafTreeNode]] = []
        for root_score, dnode in shortlist:
            for sec in dnode.sections:
                heading_overlap = (
                    len(q_set & sec.heading_tokens) / max(1, len(sec.heading_tokens))
                    if sec.heading_tokens
                    else 0.0
                )
                for lf in sec.leaves:
                    lidx = self.leaf_idx_by_id[lf.node_id]
                    l_bm = (float(leaf_bm25_scores[lidx]) / max_leaf_bm25) if max_leaf_bm25 > 0 else 0.0
                    hdr_hit = (
                        len(q_set & lf.headers_tokens) / max(1, min(len(q_set), len(lf.headers_tokens)))
                        if lf.headers_tokens and q_set
                        else 0.0
                    )
                    row_hit = (
                        len(q_set & lf.row_label_tokens) / max(1, min(len(q_set), 4))
                        if lf.row_label_tokens and q_set
                        else 0.0
                    )
                    yr_hit = (len(q_years & lf.years) / len(q_years)) if q_years else 0.0
                    tbl_bonus = 0.14 if (lf.kind == "table" and wants_table) else 0.0
                    total = (
                        0.48 * root_score
                        + 0.24 * l_bm
                        + 0.10 * min(1.0, row_hit)
                        + 0.08 * min(1.0, hdr_hit)
                        + 0.06 * yr_hit
                        + 0.04 * heading_overlap
                        + tbl_bonus
                    )
                    scored_leaves.append((total, lf))

        scored_leaves.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievalHit(passage=lf.passage, score=round(float(sc), 5), rank=rank)
            for rank, (sc, lf) in enumerate(scored_leaves[:k], 1)
        ]


# ---------------------------------------------------------------------------
# Unified 6-Arm Benchmark Index
# ---------------------------------------------------------------------------


class SixArmRetrieverSuite:
    """Indexes the corpus once and exposes all 6 retrieval arms under a uniform search(arm, query, k) API."""

    def __init__(
        self,
        documents: list[FinancialDocument],
        embedder: Embedder | None = None,
        reranker: Any | None = None,
        token_encoder: TokenEncoder | None = None,
        chunk_size: int = 600,
        overlap: int = 100,
        rerank_pool: int = 20,
        late_pool: int = 25,
    ):
        self.documents = documents
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.rerank_pool = rerank_pool
        self.late_pool = late_pool

        t0 = time.perf_counter()
        self.passages = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
        self.bm25 = BM25Okapi([tokens(p.text) or ["empty"] for p in self.passages])

        self.embedder = embedder or SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
        self.embeddings = self.embedder.encode_docs([p.text for p in self.passages])

        self.reranker = (
            reranker if reranker is not None else CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        )
        self.token_encoder: TokenEncoder = token_encoder or TransformerTokenEncoder("BAAI/bge-small-en-v1.5")
        self._token_cache: dict[str, np.ndarray] = {}

        self.tree = VectorlessTreeRetriever(documents)
        self.index_time_s = round(time.perf_counter() - t0, 2)

    def _bm25_ranks(self, query: str) -> np.ndarray:
        scores = self.bm25.get_scores(tokens(query))
        return np.asarray(scores, dtype=np.float64)

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode_query(query)
        return (self.embeddings @ q).astype(np.float64)

    def _hybrid_order(self, query: str, rrf_k: int = 60) -> list[tuple[int, float]]:
        b_scores = self._bm25_ranks(query)
        d_scores = self._dense_scores(query)
        b_order = np.argsort(-b_scores)
        d_order = np.argsort(-d_scores)
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(b_order[:60], 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(d_order[:60], 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
        return sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)

    def _get_doc_tokens(self, passage: Passage) -> np.ndarray:
        cached = self._token_cache.get(passage.passage_id)
        if cached is None:
            cached = self.token_encoder.encode_tokens(passage.text)
            self._token_cache[passage.passage_id] = cached
        return cached

    def search(self, arm: str, query: str, k: int = 5) -> list[RetrievalHit]:
        if arm == "bm25":
            scores = self._bm25_ranks(query)
            order = np.argsort(-scores)[:k]
            return [
                RetrievalHit(self.passages[int(i)], round(float(scores[int(i)]), 5), r)
                for r, i in enumerate(order, 1)
            ]

        if arm == "dense":
            scores = self._dense_scores(query)
            order = np.argsort(-scores)[:k]
            return [
                RetrievalHit(self.passages[int(i)], round(float(scores[int(i)]), 5), r)
                for r, i in enumerate(order, 1)
            ]

        if arm == "hybrid":
            fused = self._hybrid_order(query)[:k]
            return [
                RetrievalHit(self.passages[i], round(float(sc), 5), r) for r, (i, sc) in enumerate(fused, 1)
            ]

        if arm == "hybrid_rerank":
            pool = self._hybrid_order(query)[: max(k, self.rerank_pool)]
            cand_passages = [self.passages[i] for i, _ in pool]
            raw_scores = self.reranker.score(query, [p.text for p in cand_passages])
            scored = sorted(
                zip(cand_passages, [float(s) for s in raw_scores], strict=True),
                key=lambda x: x[1],
                reverse=True,
            )[:k]
            return [
                RetrievalHit(p, round(1.0 / (1.0 + math.exp(-sc)), 5), r)
                for r, (p, sc) in enumerate(scored, 1)
            ]

        if arm == "late_interaction":
            pool = self._hybrid_order(query)[: max(k, self.late_pool)]
            q_vecs = self.token_encoder.encode_tokens(query, max_length=96)
            scored = []
            for idx, _ in pool:
                p = self.passages[idx]
                d_vecs = self._get_doc_tokens(p)
                scored.append((p, maxsim_score(q_vecs, d_vecs)))
            scored.sort(key=lambda x: x[1], reverse=True)
            return [RetrievalHit(p, round(float(sc), 5), r) for r, (p, sc) in enumerate(scored[:k], 1)]

        if arm == "vectorless_tree":
            return self.tree.search(query, k=k)

        raise ValueError(f"Unknown arm: {arm!r}. Expected one of {ARM_NAMES}")
