.PHONY: demo-site install index ask eval eval-fixture bench bench-tables test lint serve demo fetch docker

install:  ## install with demo + dev extras
	pip install -e ".[app,dev]"

index:
	grk index

ask:  ## make ask Q="your question"
	grk ask "$(Q)"

eval:  ## quick end-to-end eval on the OSHA test split with the default free models -> reports/eval.{json,md}
	grk eval --label "default config"

eval-fixture:  ## fast, deterministic, no model downloads (what CI runs); numbers are fixture-only
	grk --config tests/fixtures/config.yaml eval --questions tests/fixtures/questions.jsonl --split all \
	  --out reports/ci --name fixture --label "fixture-only (hash embedder, extractive generator)"

bench:  ## the full study: ablations, CIs, calibration, figures, manifest (configs/bench.yaml)
	grk bench --bench-config configs/bench.yaml

bench-tables:  ## 6-arm financial table RAG benchmark on G4KMU/t2-ragbench -> results/t2_ragbench/, site/t2_ragbench.json
	python -m benchmarks.t2_ragbench.eval_runner

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

serve:  ## FastAPI on :8000
	grk serve

demo:  ## Gradio on :7860
	python app.py

demo-site:  ## re-record site/demo.json from the real pipeline (needs the models; about 1 min on CPU)
	python scripts/export_demo.py

fetch:  ## re-download / verify the sample OSHA PDFs
	python scripts/fetch_docs.py

docker:
	docker compose up --build
