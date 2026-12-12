"""Orchestrates the study. One command: make bench  (= grk bench --bench-config configs/bench.yaml).

Every stage writes reports/bench/<stage>.json; tables.md, headline.md, figures and manifest.json are
regenerated from those files. Model outputs are cached in .bench_cache/ so an interrupted run resumes.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml

from grounded_rag.config import Config
from grounded_rag.embed import make_embedder
from grounded_rag.evaluate import environment
from grounded_rag.pipeline import docs_fingerprint

STAGES = ["beir", "osha_retrieval", "chunking", "generation", "selective", "figures"]


class Context:
    def __init__(self, bc: dict):
        self.bc = bc
        self.base = Config.load(bc["base_config"])
        self.seed, self.boot, self.perm = bc["seed"], bc["bootstrap_samples"], bc["permutation_samples"]
        self.cache = Path(bc["cache_dir"])
        self.cache.mkdir(parents=True, exist_ok=True)
        np.random.seed(self.seed)
        import torch

        torch.manual_seed(self.seed)
        torch.set_num_threads(self.base.num_threads)
        self.embedder = make_embedder(self.base.embedder, self.base.embed_model)
        self._gens: dict = {}
        self._reranker = self._verifier = None

    @property
    def reranker(self):
        if self._reranker is None:
            from grounded_rag.rerank import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(self.bc["reranker"])
        return self._reranker

    @property
    def verifier(self):
        if self._verifier is None:
            from grounded_rag.nli import NLIVerifier

            self._verifier = NLIVerifier(self.base.nli_model)
        return self._verifier

    def generator(self, model: str, dtype: str = "float32"):
        key = f"{model}:{dtype}"
        if key not in self._gens:
            from grounded_rag.generator import HFGenerator

            self._gens.clear()  # keep one LLM in RAM
            self._gens[key] = HFGenerator(model, self.base.max_new_tokens, self.base.num_threads, dtype)
        return self._gens[key]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hf_revision(model_id: str) -> str | None:
    ref = (
        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        / "hub"
        / f"models--{model_id.replace('/', '--')}"
        / "refs"
        / "main"
    )
    return ref.read_text().strip() if ref.exists() else None


def _pkg(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _load(out: Path, stage: str) -> dict | None:
    p = out / f"{stage}.json"
    return json.loads(p.read_text()) if p.exists() else None


def run_bench(bench_config: str = "configs/bench.yaml", only: list[str] | None = None) -> None:
    bc = yaml.safe_load(Path(bench_config).read_text())
    out = Path(bc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context(bc)
    stages = only or STAGES
    timings, started = {}, datetime.now(UTC).isoformat(timespec="seconds")
    from grounded_rag.bench import figures, generation, retrieval, selective, tables

    for stage in stages:
        t0 = time.perf_counter()
        print(f"== {stage}", flush=True)
        if stage == "beir":
            res = retrieval.beir_study(bc["beir"], ctx)
        elif stage == "osha_retrieval":
            res = retrieval.osha_retrieval_study(bc["osha"], ctx)
        elif stage == "chunking":
            res = retrieval.chunking_study(bc["osha"], ctx)
        elif stage == "generation":
            res = generation.generation_study(bc["osha"], ctx)
        elif stage == "selective":
            res = selective.selective_study(_load(out, "generation"), bc["selective"], ctx)
            cal = res[bc["selective"]["default_arm"]]["calibration"]
            Path(bc["selective"]["write_calibration"]).write_text(json.dumps(cal, indent=2) + "\n")
        elif stage == "figures":
            fig_dir = Path(bc["figures_dir"])
            fig_dir.mkdir(parents=True, exist_ok=True)
            sel, gen = _load(out, "selective"), _load(out, "generation")
            figures.retrieval_ablation(_load(out, "beir"), _load(out, "osha_retrieval"), fig_dir)
            figures.chunking(_load(out, "chunking"), fig_dir)
            figures.risk_coverage(sel, list(sel), fig_dir)
            figures.reliability(sel, bc["selective"]["default_arm"], fig_dir)
            figures.latency(gen, fig_dir)
            res = None
        else:
            raise ValueError(f"unknown stage {stage}")
        if res is not None:
            (out / f"{stage}.json").write_text(json.dumps(res, indent=1, default=float))
        timings[stage] = round(time.perf_counter() - t0, 1)
        print(f"   {stage} done in {timings[stage]}s", flush=True)

    tables.write_tables(out, bc)
    models = [ctx.base.embed_model, bc["reranker"], ctx.base.nli_model, ctx.base.llm_model] + [
        a["llm_model"] for a in bc["osha"]["generation_arms"] if "llm_model" in a
    ]
    manifest = {
        "run_id": f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "stages_run": stages,
        "stage_seconds": timings,
        "bench_config": {"path": bench_config, "sha256": _sha(Path(bench_config)), "content": bc},
        "base_config": {
            "path": bc["base_config"],
            "sha256": _sha(Path(bc["base_config"])),
            "content": ctx.base.to_dict(),
        },
        "seed": ctx.seed,
        "bootstrap_samples": ctx.boot,
        "permutation_samples": ctx.perm,
        "models": {m: {"hf_revision": _hf_revision(m)} for m in dict.fromkeys(models)},
        "data": {
            "osha_questions_sha256": _sha(Path(bc["osha"]["questions"])),
            "osha_docs_fingerprint": docs_fingerprint(ctx.base.docs_dir),
            "beir": {
                "dataset": bc["beir"]["dataset"],
                "zip_sha256": bc["beir"]["sha256"],
                "url": bc["beir"]["url"],
            },
        },
        "packages": {
            p: _pkg(p)
            for p in ("torch", "transformers", "sentence-transformers", "numpy", "rank-bm25", "scipy")
        },
        "environment": environment(),
        "outputs": {
            p.name: _sha(p) for p in sorted(out.glob("*")) if p.is_file() and p.name != "manifest.json"
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out}/manifest.json", flush=True)
