# grounded-rag-kit

Cited answers from your own documents, on free open models, that say "not enough evidence" and flag a human review when the evidence is weak.

![Demo](assets/demo.gif)

**Try it:** [live demo page](https://omoissy.github.io/grounded-rag-kit/) (runs in your phone's browser, no install) or
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omoissy/grounded-rag-kit/blob/main/notebooks/quickstart.ipynb)
on Colab's free CPU. Locally: `python app.py`.

The demo page replays recorded outputs of the real pipeline (see [The demo page](#the-demo-page)); it does not run a
model in your browser.

[![CI](https://github.com/omoissy/grounded-rag-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/omoissy/grounded-rag-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

## Quickstart

```bash
pip install -e ".[app]"
grk index
grk ask "In what order should the atmosphere of a permit space be tested?"
```

The first run downloads about 1.5 GB of free open models (Qwen2.5-0.5B-Instruct, bge-small, a MiniLM reranker and a
DeBERTa-v3 NLI model). No API key is needed. The sample corpus is six public-domain OSHA fact sheets (`docs/SOURCES.md`).

## Headline results

Retrieval nDCG@10 with bootstrap 95% CIs, from `make bench`. SciFact is a seeded 100-query subset of the BEIR test
split so every arm, including HyDE, is compared on the same queries (full 300-query results in the report).

| Retrieval arm | SciFact nDCG@10 (100 q) | OSHA test nDCG@10 | OSHA test MRR@10 |
|---|---|---|---|
| bm25 | 0.710 [0.636, 0.779] | 0.912 [0.851, 0.961] | 0.948 [0.871, 1.000] |
| dense | 0.759 [0.693, 0.820] | 0.901 [0.847, 0.949] | 0.919 [0.839, 0.983] |
| hybrid | 0.756 [0.688, 0.821] | 0.917 [0.867, 0.961] | 0.957 [0.897, 1.000] |
| hybrid+rerank | 0.733 [0.663, 0.801] | 0.932 [0.882, 0.976] | 0.954 [0.891, 1.000] |
| hybrid+hyde | 0.749 [0.681, 0.813] | 0.919 [0.871, 0.962] | 0.948 [0.879, 1.000] |
| hybrid+hyde+rerank | 0.741 [0.674, 0.808] | 0.937 [0.890, 0.977] | 0.954 [0.891, 1.000] |

On the full 300 SciFact queries, hybrid beat BM25 by +0.042 nDCG@10 [+0.019, +0.067] (Holm p = 0.001) and tied dense.
The MiniLM reranker did not improve nDCG@10 there.

Default pipeline end to end (`make eval`, OSHA test split, 41 questions: 29 answerable, 12 unanswerable):

| Metric | Value |
|---|---|
| Answer correctness (answerable) | 86% (25/29) |
| Citation accuracy | 100% |
| Groundedness (NLI) | 94% |
| Citation precision / recall (NLI) | 93% / 88% |
| Abstain precision / recall (unanswerable) | 82% / 75% |
| Latency p50 / p95 | 2.79 s / 4.47 s |

Models: Qwen/Qwen2.5-0.5B-Instruct, BAAI/bge-small-en-v1.5, cross-encoder/ms-marco-MiniLM-L-6-v2,
MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli. Hardware: Intel Xeon CPU, 8 vCPU, CPU only.
Details, ablations, calibration and error analysis: [docs/REPORT.md](docs/REPORT.md).

### Financial table benchmark (6-arm head-to-head on `t2-ragbench`)

Stratified slice of [G4KMU/t2-ragbench](https://huggingface.co/datasets/G4KMU/t2-ragbench) (CC-BY-4.0, balanced across
FinQA, ConvFinQA, and TAT-DQA: 150 financial filings, 1,290 chunks / 562 tree leaves, 90 answerable + 15 unanswerable
questions, seed 42, `make bench-tables`). All 6 arms run locally on CPU with free open models only.

| Retrieval arm | Recall@1 [95% CI] | Recall@5 [95% CI] | MRR@5 | Table-Intact@5 [95% CI] | p50 latency |
|---|---|---|---|---|---|
| bm25 | 0.967 [0.922, 1.000] | 1.000 [1.000, 1.000] | 0.981 | 0.378 [0.278, 0.478] | 3.7 ms |
| dense (`bge-small`) | 0.922 [0.867, 0.978] | 0.989 [0.966, 1.000] | 0.956 | 0.422 [0.322, 0.533] | 117.1 ms |
| hybrid (RRF) | 0.967 [0.922, 1.000] | 1.000 [1.000, 1.000] | 0.981 | 0.422 [0.322, 0.533] | 121.7 ms |
| hybrid_rerank (`MiniLM`) | 0.956 [0.911, 0.989] | 1.000 [1.000, 1.000] | 0.974 | 0.389 [0.289, 0.500] | 495.3 ms |
| late_interaction (MaxSim) | 0.944 [0.889, 0.989] | 0.989 [0.966, 1.000] | 0.963 | 0.444 [0.344, 0.556] | 146.9 ms |
| **vectorless_tree** | **0.989 [0.967, 1.000]** | **1.000 [1.000, 1.000]** | **0.994** | **1.000 [1.000, 1.000]** | **3.4 ms** |

End-to-end grounded generation + NLI + numeric verification + abstention (`Qwen/Qwen2.5-0.5B-Instruct` +
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, 30 answerable + 15 unanswerable questions):

| Arm | NLI groundedness | Numeric grounding | Numeric acc (answered / all 30) | Abstain P / R | p50 latency |
|---|---|---|---|---|---|
| dense | 78.6% | 82.5% | 42.9% (21/30) / 30.0% | 60.9% / 93.3% | 4.88 s |
| hybrid_rerank | 68.8% | 83.4% | 33.3% (24/30) / 26.7% | 64.7% / 73.3% | 5.35 s |
| vectorless_tree | **89.5%** | 79.5% | 36.8% (19/30) / 23.3% | 54.2% / 86.7% | 5.57 s |

**Key findings (honest paired tests, 1,000 bootstrap resamples / 5,000 permutations, Holm-Bonferroni adjusted):**
- **Chunking breaks financial tables:** Every chunked arm splits 55% to 62% of required tables across chunk boundaries
  (Table-Intact@5: 0.378–0.444). `vectorless_tree` preserves 100% of tables intact (+0.556 to +0.622 vs. every chunked
  arm; 50–56 wins, 0 losses; permutation Holm p = 0.0016, McNemar Holm p < 0.0001) at 3.4 ms median latency with zero
  embeddings.
- **Document-level recall is near ceiling:** Because filings carry company/year metadata, Recall@5 is 0.989–1.000
  across all arms; `vectorless_tree` leads Recall@1 by +0.067 [+0.011, +0.133] over `dense` (7W/82T/1L, raw McNemar
  p = 0.070, Holm p = 0.562 — directional but not Holm-significant at n = 90).
- **Small-LLM math & calibration bottleneck:** Intact tables raise NLI groundedness to 89.5% (+10.9 pts over `dense`,
  +20.7 pts over `hybrid_rerank`), yet a 0.5B CPU model still misses multi-step table arithmetic (23%–30% overall
  numeric accuracy) and the OSHA-calibrated guardrail over-abstains on longer intact tables (11/30 false abstains on
  `vectorless_tree`). Full artifacts: `results/t2_ragbench/`, manifest: `benchmarks/t2_ragbench/manifest.json`.

## How it works

```mermaid
flowchart LR
  D[docs: PDF, MD, TXT] --> L[loader<br/>page / section locators]
  L --> C[chunker<br/>fixed, recursive, semantic]
  C --> I[(local index<br/>numpy + BM25)]
  Q[question] --> R[hybrid retrieval<br/>BM25 + dense, RRF]
  I --> R
  R --> K[cross-encoder rerank]
  K --> G[Qwen2.5 on CPU<br/>answer with 1, 2 cites]
  G --> V[NLI verifier<br/>groundedness, citations]
  V --> A{confidence<br/>above threshold?}
  A -- yes --> O[answer + citations + snippets]
  A -- no --> H[not enough evidence<br/>needs human review]
```

Every stage is a small module with one extension point: `loader.py`, `chunker.py`, `retriever.py`, `rerank.py`,
`generator.py`, `nli.py`, `guardrail.py`, wired together in `pipeline.py`.

## Use your own docs

Put PDF, Markdown or TXT files in `docs/` (or set `docs_dir` in `configs/default.yaml`), then run `grk index` and
`grk ask "..."`. PDF citations use page numbers, Markdown uses headings, TXT uses paragraphs.
After changing your documents or eval questions, refit the guardrail with `make bench`, or set your own
`min_confidence`.

## Extend it

- **Model:** set `llm_model` in `configs/default.yaml` to another instruct model, or use `llm_dtype: bfloat16` for
  larger models. For Ollama, vLLM or a llama.cpp server set `generator: openai` (off by default).
  `generator: extractive` runs without any LLM.
- **Retriever:** `retrieval_mode: bm25 | dense | hybrid`, `reranker: ""` to turn reranking off, `hyde: true` for
  query expansion.
- **Guardrail:** edit `grounded_rag/guardrail.py`, or replace the calibration file written by `make bench`.

## Serve it

```bash
grk serve                      # FastAPI on :8000, POST /ask and /search, GET /healthz
docker compose up --build      # API on :8000 and the Gradio demo on :7860
```

The API returns typed responses with a trace of the retrieve, generate and verify spans, and writes JSON logs.

## Reproduce the study

```bash
pip install -e ".[dev]"
make bench         # ablations, CIs, calibration, figures -> reports/bench/, docs/figures/
make bench-tables  # 6-arm financial table RAG benchmark on G4KMU/t2-ragbench -> results/t2_ragbench/
make eval     # default pipeline on the OSHA test split -> reports/eval.{json,md}
make test     # unit tests, offline
```

CI runs the unit tests and a tiny fixture eval with a hash embedder and the extractive generator. Those fixture
numbers only check that the pipeline runs; they are not model results.

## The demo page

`site/` is a static page (plain HTML, CSS and JS, about 26 KB plus the demo GIF, no build step) published to
GitHub Pages at https://omoissy.github.io/grounded-rag-kit/. It shows 12 fixed questions: 8 that the six OSHA fact
sheets answer and 4 that they do not. Their answers, citations, confidence scores and latencies are the recorded
output of the default pipeline in `site/demo.json`, written by `scripts/export_demo.py` (`make demo-site`). The
questions were fixed in code before the run, so the page includes a false abstain on an answerable question. The
four headline numbers come from `reports/eval.json`.

To re-record it: `pip install -e ".[dev]" && make demo-site`.

**Optional live mode.** Run `grk serve` somewhere reachable over HTTPS and set `API_URL` in `site/config.js`.
The page then shows an "Ask your own question" box that posts to `${API_URL}/ask` and falls back to the recorded
demo if the server is slow or down. The API allows browser calls from `https://omoissy.github.io` by default;
set `GRK_CORS_ORIGINS` (comma-separated) to change that. It is off by default because a free static host cannot
run the models.

**Deploying your fork.** In the repository settings go to Pages and set Source to "GitHub Actions". The workflow in
`.github/workflows/pages.yml` then publishes `site/` on every push to `main` that touches it, or on demand.

## Roadmap

- BEIR NFCorpus as a second public benchmark
- DOCX and HTML loaders
- Streamed answers in the demo
- Optional FAISS index for large corpora
- Completeness check for answers that drop the key fact

See [docs/ISSUES.md](docs/ISSUES.md) for good first issues and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. Sample OSHA documents are works of the U.S. federal government (see `docs/SOURCES.md`). Financial table benchmark data is from [G4KMU/t2-ragbench](https://huggingface.co/datasets/G4KMU/t2-ragbench) (CC-BY-4.0).
