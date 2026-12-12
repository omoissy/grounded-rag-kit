# Eval report: default config (qwen0.5b + MiniLM rerank + calibrated guardrail)

- Generator `Qwen/Qwen2.5-0.5B-Instruct`, embedder `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, NLI `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- Hardware: Intel(R) Xeon(R) Processor (8 vCPU, 4 torch threads), CPU only
- Questions: 41 (29 answerable, 12 unanswerable), split `test`
- Commit `96ffcfc`, run 2026-12-12T06:40:22+00:00

| Metric | Value |
|---|---|
| Answer correctness (key facts, answerable) | 86% |
| Citation accuracy (answered cite the right file) | 100% |
| Groundedness (NLI, answered) | 94% |
| Citation precision / recall (NLI) | 93% / 88% |
| Abstain precision / recall (unanswerable) | 82% / 75% |
| False abstain rate (answerable withheld) | 7% |
| Latency p50 / p95 | 2.79 s / 4.47 s |
