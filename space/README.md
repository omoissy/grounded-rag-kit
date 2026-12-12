---
title: grounded-rag-kit
emoji: 📎
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Cited answers from your docs, with abstain + human review
---

# grounded-rag-kit demo

Cited answers over public OSHA fact sheets on free open models, running on a free CPU Space.
Weak evidence is withheld and flagged for human review. Code: https://github.com/omoissy/grounded-rag-kit

## Deploying this Space

1. Create a new Gradio Space (CPU basic, free).
2. Push this repository's `app.py`, `grounded_rag/`, `configs/`, `docs/` and `requirements.txt` to it.
3. Use this file (with the YAML header above) as the Space's `README.md`.

The first start downloads about 1.5 GB of open models (Qwen2.5-0.5B-Instruct, bge-small, MiniLM reranker,
DeBERTa-v3 NLI). Expect a few seconds per answer on 2 vCPUs.
