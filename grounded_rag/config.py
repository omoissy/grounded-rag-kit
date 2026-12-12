"""Settings in one place. Defaults < YAML file < GRK_* environment variables < explicit overrides."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG = "configs/default.yaml"


@dataclass
class Config:
    docs_dir: str = "docs"
    index_dir: str = ".grk_index"
    # Chunking: "fixed" word windows, "recursive" sentence packing, "semantic" breaks where topics shift
    chunker: str = "fixed"
    chunk_words: int = 120
    chunk_overlap: int = 30
    # Embeddings: "st" = sentence-transformers model, "hash" = tiny offline embedder for tests
    embedder: str = "st"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # Retrieval: "bm25", "dense" or "hybrid" (reciprocal rank fusion); optional cross-encoder reranker
    retrieval_mode: str = "hybrid"
    reranker: str = ""  # e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2"; empty = off
    rerank_candidates: int = 20
    top_k: int = 4
    hyde: bool = False  # query rewriting: embed a model-written hypothetical answer with the query
    # Generator: "hf" local transformers model, "openai" any OpenAI-compatible endpoint, "extractive" no LLM
    generator: str = "hf"
    llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    openai_base_url: str = "http://localhost:11434/v1"
    openai_model: str = "qwen2.5:1.5b"
    llm_dtype: str = "float32"  # "bfloat16" halves RAM for bigger models on CPU
    max_new_tokens: int = 160
    num_threads: int = 4
    # Verification + selective answering
    verify: bool = True  # NLI check of each answer sentence against its cited chunks
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    calibration: str = "configs/calibration.json"  # fitted on the dev split by "grk bench"; optional
    min_confidence: float = 0.5  # used when no calibration file exists
    seed: int = 13

    @classmethod
    def load(cls, path: str | Path | None = DEFAULT_CONFIG, **overrides) -> Config:
        values: dict = {}
        if path and Path(path).exists():
            values.update(yaml.safe_load(Path(path).read_text()) or {})
        for f in fields(cls):
            env = os.environ.get(f"GRK_{f.name.upper()}")
            if env is not None:
                values[f.name] = env
        values.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg = cls()
        for key, val in values.items():
            setattr(cfg, key, _coerce(getattr(cfg, key), val))
        return cfg

    def replace(self, **changes) -> Config:
        return Config(**{**asdict(self), **changes})

    def to_dict(self) -> dict:
        return asdict(self)


def _coerce(default, val):
    if isinstance(default, bool) and isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return type(default)(val) if val is not None else default
