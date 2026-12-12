"""Generators turn (question, retrieved chunks) into an answer that cites chunks as [1], [2]...

Extension point: implement complete(messages, max_new_tokens) -> str (or generate()) and register
it in make_generator. Everything else (prompting, HyDE) is shared.
"""

from __future__ import annotations

import json
import os
import urllib.request

from grounded_rag.retriever import Hit
from grounded_rag.text import sentences, tokens

ABSTAIN = "NOT ENOUGH EVIDENCE"

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages. "
    "Copy key facts, numbers and names exactly as written in the passages. "
    "Cite the passages you used like [1] or [2]. "
    f"If the passages do not contain the answer, reply exactly: {ABSTAIN}"
)
HYDE_PROMPT = (
    "Write two factual sentences that could appear in a workplace-safety or scientific document answering: "
)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] ({h.chunk.source}, {h.chunk.locator}) {h.chunk.text}" for i, h in enumerate(hits, 1)
    )
    user = f"Context:\n{context}\n\nQuestion: {question}\nAnswer in one to three sentences with citations."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class LLMGenerator:
    name = "llm"
    max_new_tokens = 160

    def complete(self, messages: list[dict], max_new_tokens: int) -> str:
        raise NotImplementedError

    def generate(self, question: str, hits: list[Hit]) -> str:
        return self.complete(build_messages(question, hits), self.max_new_tokens)

    def hypothetical(self, question: str) -> str:
        """HyDE: a short made-up answer whose embedding is used to widen the search."""
        return self.complete([{"role": "user", "content": HYDE_PROMPT + question}], 64)


class HFGenerator(LLMGenerator):
    """Local open model via transformers, greedy decoding, CPU."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        max_new_tokens: int = 160,
        num_threads: int = 4,
        dtype: str = "float32",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Oversubscribing cores is the biggest CPU slowdown; keep threads below the core count.
        torch.set_num_threads(max(1, num_threads))
        self.name, self.torch, self.max_new_tokens = model, torch, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype)).eval()

    def complete(self, messages: list[dict], max_new_tokens: int) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id
            )
        return self.tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


class OpenAICompatGenerator(LLMGenerator):
    """Optional, off by default. Works with Ollama, vLLM, llama.cpp server or any /v1/chat/completions."""

    def __init__(self, base_url: str, model: str, max_new_tokens: int = 160):
        self.name = f"{model} @ {base_url}"
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_new_tokens = model, max_new_tokens
        self.api_key = os.environ.get("GRK_OPENAI_API_KEY", "not-needed")

    def complete(self, messages: list[dict], max_new_tokens: int) -> str:
        body = json.dumps(
            {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_new_tokens}
        ).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        with urllib.request.urlopen(urllib.request.Request(self.url, body, headers), timeout=120) as resp:
            return json.load(resp)["choices"][0]["message"]["content"].strip()


class ExtractiveGenerator:
    """No LLM: returns the retrieved sentence that best overlaps the question. Fast and deterministic."""

    name = "extractive"

    def generate(self, question: str, hits: list[Hit]) -> str:
        q = set(tokens(question))
        best, best_score = None, 0
        for i, h in enumerate(hits, 1):
            for s in sentences(h.chunk.text):
                score = len(q & set(tokens(s)))
                if score > best_score:
                    best, best_score = f"{s} [{i}]", score
        return best if best and best_score >= 2 else ABSTAIN

    def hypothetical(self, question: str) -> str:
        return ""


def make_generator(cfg):
    if cfg.generator == "hf":
        return HFGenerator(cfg.llm_model, cfg.max_new_tokens, cfg.num_threads, cfg.llm_dtype)
    if cfg.generator == "openai":
        return OpenAICompatGenerator(cfg.openai_base_url, cfg.openai_model, cfg.max_new_tokens)
    if cfg.generator == "extractive":
        return ExtractiveGenerator()
    raise ValueError(f"Unknown generator: {cfg.generator!r} (use 'hf', 'openai' or 'extractive')")
