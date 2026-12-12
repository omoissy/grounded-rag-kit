"""Command line: grk index | ask | eval | bench | serve | demo"""

from __future__ import annotations

import argparse
import json
import sys

from grounded_rag.config import DEFAULT_CONFIG, Config


def _cfg(args) -> Config:
    return Config.load(
        args.config,
        docs_dir=args.docs,
        embedder=args.embedder,
        generator=args.generator,
        llm_model=args.model,
        index_dir=args.index_dir,
        reranker=args.reranker,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="grk", description="Cited answers over your documents, with abstain-and-review."
    )
    p.add_argument("--config", default=DEFAULT_CONFIG, help="YAML file with Config fields")
    p.add_argument("--docs", help="docs folder (default: docs)")
    p.add_argument("--index-dir", help="where the index is stored (default: .grk_index)")
    p.add_argument("--embedder", choices=["st", "hash"])
    p.add_argument("--generator", choices=["hf", "openai", "extractive"])
    p.add_argument("--model", help="Hugging Face model id for the hf generator")
    p.add_argument("--reranker", help="cross-encoder model id, or '' to disable")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index", help="build the index from the docs folder")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("ask", help="ask a question")
    s.add_argument("question")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("eval", help="quick end-to-end eval -> reports/")
    s.add_argument("--questions", default="eval/osha_qa.jsonl")
    s.add_argument("--split", default="test", choices=["dev", "test", "all"])
    s.add_argument("--out", default="reports")
    s.add_argument("--name", default="eval")
    s.add_argument("--label", default="")
    s = sub.add_parser("bench", help="full study: ablations, CIs, calibration, figures (configs/bench.yaml)")
    s.add_argument("--bench-config", default="configs/bench.yaml")
    s.add_argument("--only", nargs="*", help="run only these stages")
    s = sub.add_parser("serve", help="run the FastAPI service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("demo", help="launch the Gradio demo")
    args = p.parse_args(argv)

    if args.cmd == "demo":
        from grounded_rag.ui import build_ui

        build_ui(_cfg(args)).launch()
        return 0
    if args.cmd == "serve":
        import uvicorn

        from grounded_rag.api import create_app

        uvicorn.run(create_app(_cfg(args)), host=args.host, port=args.port, log_config=None)
        return 0
    if args.cmd == "bench":
        from grounded_rag.bench.run import run_bench

        run_bench(args.bench_config, args.only)
        return 0

    from grounded_rag.pipeline import RAG

    rag = RAG(_cfg(args))
    if args.cmd == "index":
        n = rag.index(force=args.force)
        print(f"Indexed {n} chunks from {rag.cfg.docs_dir}/ into {rag.cfg.index_dir}/")
    elif args.cmd == "ask":
        a = rag.ask(args.question)
        if args.json:
            print(json.dumps(a.to_dict(), indent=2))
            return 0
        print(a.text)
        print(f"\nconfidence {a.confidence:.2f}" + ("   ** NEEDS HUMAN REVIEW **" if a.needs_review else ""))
        for r in a.reasons:
            print(f"  - {r}")
        print("\nClosest evidence:" if a.abstained else "\nSources:")
        for c in a.citations:
            print(f'  [{c.n}] {c.source} ({c.locator}): "{c.snippet}"')
    elif args.cmd == "eval":
        from grounded_rag.evaluate import run_eval

        rep = run_eval(rag, args.questions, args.out, args.name, args.label, args.split)
        print(json.dumps(rep["metrics"], indent=2))
        print(f"Wrote {args.out}/{args.name}.json and {args.out}/{args.name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
