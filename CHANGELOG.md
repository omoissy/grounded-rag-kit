# Changelog

## Unreleased

- Static demo page in `site/` (recorded real outputs, citation cards, abstain state) with a Pages deploy workflow.
- `scripts/export_demo.py` and `make demo-site` to re-record the demo data.
- Optional live mode for the page; the API now sends CORS headers (`GRK_CORS_ORIGINS`, default the Pages origin).
- `notebooks/quickstart.ipynb` for Colab's free CPU runtime.
- Removed the Hugging Face Space packaging (`space/`).

## v0.1.0 (2026-12-12)

First release.

- Hybrid retrieval (BM25 + bge-small dense, reciprocal rank fusion) with an optional cross-encoder reranker
  and optional HyDE query expansion.
- Three chunkers (fixed, recursive, semantic) and loaders for PDF (page locators), Markdown (heading
  locators) and TXT (paragraph locators).
- Local open models on CPU via transformers (Qwen2.5 0.5B default), an optional OpenAI-compatible backend
  (off by default) and an LLM-free extractive mode.
- Claim-level NLI verification (DeBERTa-v3) for groundedness and citation precision/recall.
- Selective answering: logistic confidence calibrated on a dev split, abstain and "needs human review" below the threshold.
- Study harness (`make bench`): BEIR SciFact and OSHA retrieval ablations, chunking study, generation arms,
  risk-coverage, ECE, bootstrap CIs, paired permutation tests with Holm correction, figures and a run manifest.
- FastAPI service with typed schemas, JSON logs and per-request spans; Gradio demo; Dockerfile and compose file.
- 69-question OSHA eval set (49 answerable, 20 unanswerable) with a frozen dev/test split.
