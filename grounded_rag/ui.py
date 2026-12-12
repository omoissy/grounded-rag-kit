"""Gradio demo: answer, citations with quoted snippets, confidence, and a review badge."""

from __future__ import annotations

import html

import gradio as gr

from grounded_rag.config import Config
from grounded_rag.pipeline import RAG, Answer

EXAMPLES = [
    "At what concentration is hydrogen sulfide immediately dangerous to life and health?",
    "Who is allowed to remove a lockout/tagout device?",
    "In what order should the atmosphere of a permit space be tested?",
    "What is the OSHA permissible exposure limit for benzene?",
]


def _badge(a: Answer) -> str:
    if a.needs_review:
        color, label = "#b42318", "NEEDS HUMAN REVIEW"
    else:
        color, label = "#067647", "GROUNDED"
    pct = round(a.confidence * 100)
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in a.reasons)
    return (
        f'<div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap">'
        f'<span style="background:{color};color:#fff;padding:4px 10px;border-radius:999px;'
        f'font-weight:700;font-size:13px">{label}</span>'
        f'<span style="font-size:14px">Confidence <b>{pct}%</b></span>'
        f'<div style="flex:1;min-width:120px;max-width:260px;height:8px;background:#e4e7ec;border-radius:4px">'
        f'<div style="width:{pct}%;height:8px;background:{color};border-radius:4px"></div></div>'
        f'<span style="font-size:13px;color:#475467">{a.latency_s:.1f}s'
        + (f" · NLI grounded {a.verification['groundedness']:.0%}" if a.verification else "")
        + "</span></div>"
        + (f'<ul style="margin:6px 0 0 18px;font-size:13px;color:#475467">{reasons}</ul>' if reasons else "")
    )


def _citations(a: Answer) -> str:
    title = "Closest evidence (for the reviewer)" if a.abstained else "Sources"
    rows = [f"**{title}**", ""]
    for c in a.citations:
        rows.append(f"[{c.n}] `{c.source}` · {c.locator}\n\n> {c.snippet}\n")
    return "\n".join(rows)


def build_ui(cfg: Config | None = None) -> gr.Blocks:
    rag = RAG(cfg)
    n = rag.index()

    def ask(question: str):
        if not question.strip():
            return "", "", ""
        a = rag.ask(question.strip())
        return _badge(a), f"### Answer\n{a.text}", _citations(a)

    with gr.Blocks(title="grounded-rag-kit") as demo:
        gr.Markdown(
            "# grounded-rag-kit\n"
            "Cited answers from your own documents, on a free open model. "
            "When the evidence is weak it says so and flags the answer for human review.  \n"
            f"Sample corpus: {n} chunks from public OSHA fact sheets · "
            f"model `{rag.cfg.llm_model if rag.cfg.generator == 'hf' else rag.cfg.generator}` · "
            f"embeddings `{rag.cfg.embed_model}`"
        )
        with gr.Row():
            q = gr.Textbox(label="Question", placeholder="Ask about the documents...", scale=5)
            btn = gr.Button("Ask", variant="primary", scale=1)
        badge = gr.HTML()
        answer = gr.Markdown()
        cites = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=q)
        btn.click(ask, q, [badge, answer, cites])
        q.submit(ask, q, [badge, answer, cites])
    return demo
