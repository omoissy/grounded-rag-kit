# Contributing

Thanks for helping. Small, focused pull requests are easiest to review.

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, much smaller
pip install -e ".[app,dev]"
make test        # unit tests, no model downloads
make lint        # ruff check + format check
make eval-fixture
```

## Where things live

| Want to change... | Look at |
|---|---|
| file types | `grounded_rag/loader.py` (`READERS`) |
| chunking | `grounded_rag/chunker.py` (`STRATEGIES`) |
| retrieval / fusion / reranking | `grounded_rag/retriever.py`, `grounded_rag/rerank.py` |
| the LLM | `grounded_rag/generator.py` (`make_generator`) |
| verification | `grounded_rag/nli.py` |
| when to abstain | `grounded_rag/guardrail.py` |
| the study | `grounded_rag/bench/`, `configs/bench.yaml` |

## Rules of thumb

- Add or update a test for every behavior change (`tests/`). CI must stay fast and offline: use the hash
  embedder and the extractive generator in tests, never a real model download.
- Numbers in the README or `docs/REPORT.md` must come from a committed `reports/` file produced by
  `make eval` or `make bench`. Say which model and hardware produced them.
- If you change an eval question, do not move questions between the dev and test splits after looking at results.
- Keep the default path free: no paid API may become required.

Good first issues are listed in [docs/ISSUES.md](docs/ISSUES.md).
