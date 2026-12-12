# Good first issues

Ready to file as GitHub issues with the `good first issue` label.

### 1. Add a DOCX loader
Register a `.docx` reader in `grounded_rag/loader.py` (`READERS`) using `python-docx`, with heading-based
locators like the Markdown reader. Add a tiny fixture and a test. Keep `python-docx` an optional extra.

### 2. Stream answers in the Gradio demo
Make `grounded_rag/ui.py` stream tokens from the HF generator (`TextIteratorStreamer`) and run verification
once the answer is complete. The badge should appear only after verification.

### 3. Add NFCorpus to the bench
`configs/bench.yaml` runs BEIR SciFact. Add a second BEIR dataset (NFCorpus) as a new block and make
`grounded_rag/bench/tables.py` print one table per dataset. Record the zip checksum.

### 4. Swap numpy search for FAISS behind a flag
Add an optional FAISS inner-product index in `grounded_rag/retriever.py` for corpora over ~100k chunks,
selected by a config field. Results must match the numpy path on the fixture (test it).

### 5. Show the guardrail's feature breakdown in the UI
The API already returns the confidence features. Add a collapsible panel in the demo that shows retrieval,
rerank and NLI groundedness so a reviewer can see why an answer was withheld.

### 6. Add an Ollama quickstart
Document and test (`make` target) running the generator through Ollama with
`generator: openai`, `openai_base_url: http://localhost:11434/v1`. Add a short section to the README.
