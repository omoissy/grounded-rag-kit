# Tech report: retrieval, generation and selective answering in grounded-rag-kit

All numbers below come from committed result files: `reports/bench/*.json` (study, run by `make bench`) and
`reports/eval.json` (default pipeline, run by `make eval`). Full tables with confidence intervals are in
`reports/bench/tables.md`. Nothing here is estimated.

## 1. Problem

A document assistant is only useful if a reader can check it. grounded-rag-kit answers questions from a folder of
PDF, Markdown and TXT files, cites the source file and page or section with a quoted snippet, and withholds the
answer ("Not enough evidence") and flags it "needs human review" when confidence is low. This report measures each
stage: retrieval, chunking, generation quality, and the abstention decision.

## 2. Setup

| Component | Default | Notes |
|---|---|---|
| Embeddings | BAAI/bge-small-en-v1.5 | 33M params, CPU |
| Lexical | BM25 (rank-bm25) | |
| Fusion | reciprocal rank fusion, k = 60 | |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | top 20 candidates in the pipeline, top 50 in the BEIR study |
| Generator | Qwen/Qwen2.5-0.5B-Instruct, float32, greedy | Qwen2.5-1.5B-Instruct (bfloat16) as a comparison arm |
| Verifier | MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | claim-level entailment |
| Chunking | fixed 120-word windows, 30-word overlap | chosen before the study; see §3.3 |

Hardware: Intel Xeon CPU, 8 vCPU, CPU-only torch 2.15, 4 torch threads, Python 3.13. The machine was shared, so
latency varies between runs. Exact revisions, config hashes and input hashes are in `reports/bench/manifest.json`.

**Data.**
- BEIR SciFact test split: 5,183 abstracts, 300 queries, public qrels. Downloaded at bench time, checksum in
  `configs/bench.yaml`.
- OSHA sample corpus: six public-domain OSHA fact sheets (59 chunks at the default chunking). 69 questions
  (49 answerable, 20 unanswerable), split once with a seeded, stratified hash into dev (28) and test (41).
  Relevance labels for OSHA are derived automatically: a chunk is relevant if it is from an expected source file
  and contains one of the question's key facts.
- HyDE arms on SciFact use a seeded 100-query subset, because HyDE needs one LLM call per query.

**Statistics.** 2,000 bootstrap resamples for 95% CIs, paired sign-flip permutation tests (10,000 permutations),
Holm correction within each comparison family, seed 13 throughout.

## 3. Retrieval

![Retrieval ablation](figures/retrieval_ablation.png)

SciFact, all 300 test queries (nDCG@10 [95% CI]):

| Arm | nDCG@10 | Recall@100 |
|---|---|---|
| bm25 | 0.667 [0.620, 0.713] | 0.886 |
| dense | 0.708 [0.664, 0.748] | 0.943 |
| hybrid | 0.709 [0.665, 0.750] | 0.962 |
| hybrid+rerank | 0.689 [0.644, 0.732] | 0.962 |

Paired nDCG@10 differences on SciFact:
- hybrid vs BM25: +0.042 [+0.019, +0.067], Holm p = 0.001. Hybrid clearly beats BM25.
- hybrid vs dense: +0.001 [-0.026, +0.030], Holm p = 1.0. No difference in nDCG@10, but hybrid has the best Recall@100.
- hybrid+rerank vs hybrid: -0.020 [-0.049, +0.011], Holm p = 0.58. The MiniLM reranker did not help on SciFact.
- HyDE (100-query subset): hybrid+hyde 0.749 vs hybrid 0.756, difference -0.008 [-0.031, +0.015], not significant.
  HyDE adds about 3.2 s per query on CPU (p50).

OSHA test split (29 answerable questions, fact-level qrels), nDCG@10:
bm25 0.912, dense 0.901, hybrid 0.917, hybrid+rerank 0.932, hybrid+hyde 0.919, hybrid+hyde+rerank 0.937.
None of the paired differences is significant (all Holm p = 1.0); 29 questions is too few to separate arms this close.

**Reading.** On this small corpus and with bge-small, the cheap hybrid retriever is as good as the more expensive
options. The reranker stays in the default config because its score is a useful confidence feature for abstention
(§5), not because it improved ranking.

### 3.3 Chunking

![Chunking study](figures/chunking.png)

Nine combinations (fixed, recursive, semantic x 60, 120, 240 words), hybrid retrieval, OSHA.
The best dev nDCG@10 was recursive-120 (0.899), but on test it scored 0.843, while fixed-240 scored 0.963 on test.
With 20 dev questions the differences are within the CIs, so the default (fixed-120, test nDCG@10 0.917) was kept
rather than tuned on noise. Chunks of different sizes produce different relevance labels, so recall is not compared.

## 4. Generation quality

OSHA test split, before the guardrail. Correctness is a deterministic key-fact match.

| Arm | Answer correctness | Groundedness (NLI) | Citation precision | Citation recall |
|---|---|---|---|---|
| extractive (no LLM) | 72% [55%, 90%] | 97% | 86% | 86% |
| qwen0.5b-hybrid | 90% [76%, 100%] | 93% | 93% | 89% |
| qwen0.5b-rerank (default retrieval) | 90% [79%, 100%] | 87% | 86% | 84% |
| qwen1.5b-rerank | 97% [90%, 100%] | 90% | 83% | 78% |

No paired difference in answer correctness was significant after Holm correction (for example 1.5B vs 0.5B:
+0.069 [+0.000, +0.172], Holm p = 0.99). Every arm that answered cited the right source file (100%).
The 1.5B model abstained by itself on 58% of unanswerable test questions, against 8% for the 0.5B model, which is
why the guardrail matters more for the small default model.

**Verifier choice.** The first verifier tried, cross-encoder/nli-deberta-v3-small, labelled claims "neutral" when the
premise contained more than the claim, even for sentences copied verbatim. Groundedness then read 21% to 51% for
answers that were mostly right. Switching to DeBERTa-v3-base trained on MNLI+FEVER+ANLI fixed this. A bug that
detached citation markers written as a separate sentence ("... each year. [1]") was fixed at the same time.

## 5. Selective answering

Confidence is a logistic model over four features: best dense similarity, best reranker score, NLI groundedness and
lexical support. It is fitted on the dev split only. The threshold is the one with the highest dev coverage whose
dev risk is at most 0.2. The shipped calibration is `configs/calibration.json`.

![Risk-coverage](figures/risk_coverage.png)
![Reliability](figures/reliability.png)

OSHA test split, calibrated confidence, threshold from dev:

| Arm | Coverage | Selective risk | Abstain precision / recall (unanswerable) | ECE | AURC |
|---|---|---|---|---|---|
| extractive | 56% | 22% | 0.67 / 1.00 | 0.119 | 0.316 |
| qwen0.5b-hybrid | 80% | 21% | 1.00 / 0.67 | 0.146 | 0.155 |
| qwen0.5b-rerank (default) | 73% | 17% | 0.82 / 0.75 | 0.185 | 0.129 |
| qwen1.5b-rerank | 80% | 15% | 1.00 / 0.67 | 0.122 | 0.068 |

Without any guardrail, the default arm's risk on test is 37% (share of all test questions whose raw answer is wrong
or unanswerable). The oracle AURC for the default arm is 0.081.

**Default pipeline end to end** (`make eval`, guardrail on, OSHA test split, 41 questions):

| Metric | Value |
|---|---|
| Answer correctness (answerable, 29) | 86% (25/29) |
| Citation accuracy | 100% |
| Groundedness (NLI) | 94% |
| Citation precision / recall (NLI) | 93% / 88% |
| Abstain precision / recall (unanswerable, 12) | 82% / 75% |
| False abstain rate | 7% |
| Latency p50 / p95 | 2.79 s / 4.47 s |

## 6. Latency on CPU

Per question, p50 / p95 in milliseconds, OSHA all splits:

| Arm | retrieve | generate | verify | total |
|---|---|---|---|---|
| extractive | 212.5 / 245.8 | 0.4 / 0.4 | 359.1 / 497.4 | 568.3 / 720.8 |
| qwen0.5b-hybrid | 11.7 / 13.5 | 2294.8 / 4309.3 | 335.6 / 929.9 | 2631.9 / 5248.2 |
| qwen0.5b-rerank | 214.9 / 234.9 | 2241.0 / 3590.3 | 330.6 / 1013.4 | 2781.9 / 4595.5 |
| qwen1.5b-rerank | 217.9 / 238.5 | 3633.1 / 8292.0 | 507.2 / 1080.1 | 4403.2 / 9537.8 |

![Latency](figures/latency.png)

Generation dominates. On SciFact (5,183 docs) first-stage retrieval took about 120 ms p50; reranking 50 candidates
took about 1.6 s p50.

## 7. Error analysis

Real failures from the default arm (qwen0.5b-rerank) on the OSHA test split:
- **Wrong number, caught by the guardrail.** "At what concentration is hydrogen sulfide immediately dangerous to
  life and health?" The model answered "greater than 50 ppm"; the fact sheet says 100 ppm. NLI groundedness was
  0.00, confidence 0.33, so the answer was withheld and flagged for review.
- **Dropped detail.** "Which part of Title 29 CFR is the OSHA lockout/tagout standard?" The model answered
  "Title 29 CFR is the OSHA lockout/tagout standard." and left out 1910.147. It was grounded (the sentence is
  entailed) and shown with confidence 0.80. Groundedness cannot catch an answer that is true but incomplete.
- **Paraphrase error.** "What are in-running nip points also called?" Answer: "pinching points"; the fact sheet says
  "pinch points". Shown with confidence 0.75.
- **Garbled but correct, withheld.** "What should be administered to a breathing CO poisoning victim?" The model's
  sentence was confused; NLI groundedness 0.00, confidence 0.41, withheld. This is a false abstention.
- **Unanswerable questions answered.** "maximum fine for a willful OSHA violation" produced "$25,000" (confidence
  0.55). "OSHA's ceiling limit for hydrogen sulfide" produced "OSHAs PEL for CO is 50 ppm" (0.59). "crane operator
  training hours" produced a vague training statement (0.50). All three were above the 0.43 threshold.
- **Corpus hygiene.** An earlier run indexed `docs/ISSUES.md`, a project note, as if it were a document. The loader
  now skips project notes, and the study was rerun.

## 8. Limitations

- Small evaluation sets: 29 answerable and 12 unanswerable test questions on OSHA. Most CIs are wide and most
  arm differences are not significant.
- Correctness is a key-fact string match. It misses correct paraphrases and can reward answers that contain the
  fact inside a wrong sentence.
- The NLI verifier is itself a model and can be wrong; groundedness is not human judgement.
- OSHA relevance labels are derived from key facts, not judged by people.
- One embedding model, one reranker, two generator sizes, one public IR benchmark.
- Latency was measured on a shared CPU machine.

## 9. Next steps

- Add BEIR NFCorpus and a larger generator comparison.
- Train the confidence model on more dev questions, or use conformal risk control for a guaranteed risk level.
- Add a completeness check so answers that drop the key fact are flagged.
- Evaluate with human labels on a sample of answers.
