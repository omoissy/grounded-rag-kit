"""FastAPI service: typed schemas, request IDs, JSON logs and per-request spans.

Run: grk serve  (or: uvicorn grounded_rag.api:app --host 0.0.0.0 --port 8000)
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from grounded_rag import __version__
from grounded_rag.config import Config
from grounded_rag.pipeline import RAG
from grounded_rag.tracing import Tracer, log, setup_logging


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Who may remove a lockout/tagout device?"])


class CitationOut(BaseModel):
    n: int
    source: str
    locator: str
    snippet: str


class SpanOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    ms: float


class TraceOut(BaseModel):
    trace_id: str
    spans: list[SpanOut]


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    needs_review: bool
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]
    citations: list[CitationOut]
    verification: dict
    trace: TraceOut


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=5, ge=1, le=50)


class SearchHit(BaseModel):
    id: str
    source: str
    locator: str
    score: float
    text: str


class Health(BaseModel):
    status: str
    version: str
    chunks: int
    generator: str
    reranker: str


def cors_origins() -> list[str]:
    """Browser origins allowed to call the API. Env GRK_CORS_ORIGINS: comma-separated; default is the demo page."""
    raw = os.environ.get("GRK_CORS_ORIGINS", "https://omoissy.github.io")
    return [o.strip() for o in raw.split(",") if o.strip()]


def create_app(cfg: Config | None = None, rag: RAG | None = None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        state["rag"] = rag or RAG(cfg or Config.load())
        state["chunks"] = state["rag"].index()
        log.info("ready", extra={"fields": {"chunks": state["chunks"]}})
        yield

    app = FastAPI(title="grounded-rag-kit", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        log.info(
            "request",
            extra={
                "fields": {
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round((time.perf_counter() - start) * 1000, 1),
                }
            },
        )
        return response

    @app.get("/healthz", response_model=Health)
    def healthz() -> Health:
        r: RAG = state["rag"]
        return Health(
            status="ok",
            version=__version__,
            chunks=state["chunks"],
            generator=r.cfg.generator,
            reranker=r.cfg.reranker or "none",
        )

    @app.post("/search", response_model=list[SearchHit])
    def search(req: SearchRequest, request: Request) -> list[SearchHit]:
        r: RAG = state["rag"]
        tracer = Tracer(request.headers.get("x-request-id"))
        hits = r.retriever.search(req.query, req.k) if not r.cfg.hyde else r.retrieve(req.query, tracer)
        return [
            SearchHit(
                id=h.chunk.id,
                source=h.chunk.source,
                locator=h.chunk.locator,
                score=h.score,
                text=h.chunk.text,
            )
            for h in hits
        ]

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        a = state["rag"].ask(req.question, Tracer(request.headers.get("x-request-id")))
        return AskResponse(
            answer=a.text,
            abstained=a.abstained,
            needs_review=a.needs_review,
            confidence=a.confidence,
            reasons=a.reasons,
            citations=[CitationOut(**c.__dict__) for c in a.citations],
            verification=a.verification,
            trace=TraceOut(**a.trace),
        )

    return app


def __getattr__(name: str):  # "uvicorn grounded_rag.api:app" builds the default app lazily
    if name == "app":
        return create_app()
    raise AttributeError(name)
