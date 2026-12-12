# Eval sets

- `questions.jsonl`: the 30-question test set (22 answerable, 8 unanswerable) over the sample OSHA documents. Reported in the main README.
- `dev.jsonl`: 6 separate questions used only to pick the guardrail thresholds, so the test set stays untouched.

Format and metrics are documented in `grounded_rag/evaluate.py`. Correctness is a deterministic key-fact match:
every group in `key_facts` must appear in the answer (any alternative in the group counts, case and punctuation ignored).
