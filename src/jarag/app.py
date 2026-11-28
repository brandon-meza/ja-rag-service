"""FastAPI service: POST /ask, GET /health, GET /ready, GET /metrics."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .config import Settings
from .generate import ABSTAIN, MicroBatcher, build_prompt, parse_answer
from .index import load_index
from .retrieve import Retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="question in Japanese")
    top_k: int | None = Field(default=None, ge=1, le=10, description="passages given to the model (default 5)")


class Citation(BaseModel):
    n: int
    doc: str
    title: str
    page: int
    text: str


class AskResponse(BaseModel):
    request_id: str
    answer: str
    abstained: bool
    citations: list[Citation]
    passages: list[Citation]
    index_version: str
    retrieval_ms: float
    generation_ms: float


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"ts": round(r.created, 3), "level": r.levelname, "msg": r.getMessage()}
        d.update(getattr(r, "fields", {}))
        return json.dumps(d, ensure_ascii=False)


def _logger(level: str) -> logging.Logger:
    log = logging.getLogger("jarag")
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
    log.setLevel(level)
    log.propagate = False
    return log


class Metrics:
    def __init__(self):
        self.reg = CollectorRegistry()
        self.requests = Counter("jarag_requests_total", "Requests by endpoint and status", ["endpoint", "status"],
                                registry=self.reg)
        self.latency = Histogram("jarag_stage_seconds", "Latency by stage", ["stage"], registry=self.reg,
                                 buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
        self.batch = Histogram("jarag_batch_size", "Requests per generate call", registry=self.reg,
                               buckets=(1, 2, 3, 4, 6, 8, 12, 16))
        self.abstain = Counter("jarag_abstentions_total", "Answers that abstained", registry=self.reg)
        self.index = Gauge("jarag_index_info", "Loaded index version", ["version", "retrieval"], registry=self.reg)


def create_app(settings: Settings | None = None, generator=None, embedder=None) -> FastAPI:
    """generator / embedder can be injected (tests use fakes; the service builds the real ones)."""
    s = settings or Settings()
    log = _logger(s.log_level)
    m = Metrics()
    state: dict = {"ready": False}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t0 = time.perf_counter()
        idx = load_index(s.index_dir, need_dense=(s.retrieval == "hybrid"))
        emb = embedder
        if s.retrieval == "hybrid" and emb is None:
            emb = _real_embedder(idx.manifest["embedding_model"], s.device)
        gen = generator
        if gen is None:
            from .generate import HFGenerator
            gen = HFGenerator(s.generator_model, s.device, s.max_new_tokens)
        state["retriever"] = Retriever(idx, s.retrieval, emb, s.candidates_per_retriever, s.rrf_k)
        state["index"] = idx
        state["batcher"] = MicroBatcher(gen, s.batch_max_size, s.batch_max_wait_ms,
                                        on_batch=lambda n, sec: (m.batch.observe(n), m.latency.labels("generate_batch").observe(sec)),
                                        on_dead=lambda e: (state.update(ready=False),
                                                           log.error("batcher_died", extra={"fields": {"error": repr(e)}})))
        state["batcher"].start()
        # One worker thread for retrieval: BM25 and the query embedding run off the event loop, one at a time.
        state["retrieval_pool"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrieval")
        m.index.labels(idx.version, s.retrieval).set(1)
        state["ready"] = True
        log.info("ready", extra={"fields": {"index_version": idx.version, "retrieval": s.retrieval,
                                            "n_chunks": len(idx.chunks), "startup_s": round(time.perf_counter() - t0, 2)}})
        yield
        state["ready"] = False
        await state["batcher"].stop()
        state["retrieval_pool"].shutdown(wait=False)

    app = FastAPI(title="ja-rag-service", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        # Every /ask response is counted here, whatever produced it: 200, 422 (validation, including
        # FastAPI's own), 503, or 500 from an unhandled error anywhere in the handler.
        if request.url.path != "/ask":
            return await call_next(request)
        try:
            resp = await call_next(request)
        except Exception:
            m.requests.labels("ask", "500").inc()
            raise
        m.requests.labels("ask", str(resp.status_code)).inc()
        return resp

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if not state["ready"]:
            raise HTTPException(503, "loading")
        return {"status": "ready", "index_version": state["index"].version, "retrieval": s.retrieval}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(m.reg), media_type=CONTENT_TYPE_LATEST)

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        if len(req.question) > s.max_question_chars:
            raise HTTPException(422, f"question longer than {s.max_question_chars} characters")
        if not state["ready"]:
            raise HTTPException(503, "not ready")
        k = req.top_k or s.context_chunks
        idx = state["index"]
        ids = await asyncio.get_running_loop().run_in_executor(state["retrieval_pool"], state["retriever"].search,
                                                               req.question, k)
        t1 = time.perf_counter()
        passages = [idx.chunks[i] for i in ids]
        try:
            text = await state["batcher"].submit(build_prompt(req.question, passages))
        except Exception as e:
            log.error("generation_failed", extra={"fields": {"request_id": rid, "error": repr(e)}})
            raise HTTPException(500, "generation failed") from e
        t2 = time.perf_counter()
        p = parse_answer(text, len(passages))   # the retriever can return fewer than k passages
        cite = lambda n, c: Citation(n=n, doc=c["doc_key"], title=c["title"], page=c["page"], text=c["text"])
        resp = AskResponse(
            request_id=rid, answer=ABSTAIN if p["abstained"] else text, abstained=p["abstained"],
            citations=[] if p["abstained"] else [cite(n, passages[n - 1]) for n in p["cited"]],
            passages=[cite(n, c) for n, c in enumerate(passages, 1)], index_version=idx.version,
            retrieval_ms=round(1000 * (t1 - t0), 1), generation_ms=round(1000 * (t2 - t1), 1))
        m.latency.labels("retrieval").observe(t1 - t0)
        m.latency.labels("total").observe(t2 - t0)
        if p["abstained"]:
            m.abstain.inc()
        log.info("ask", extra={"fields": {"request_id": rid, "abstained": p["abstained"], "n_cited": len(p["cited"]),
                                          "retrieval_ms": resp.retrieval_ms, "generation_ms": resp.generation_ms}})
        return resp

    return app


def _real_embedder(model_id: str, device: str):
    import torch
    from sentence_transformers import SentenceTransformer
    kw = {"torch_dtype": torch.bfloat16} if device.startswith("cuda") else {}
    from .revisions import revision_of
    st = SentenceTransformer(model_id, device=device, model_kwargs=kw, revision=revision_of(model_id))
    return lambda text: st.encode([text], normalize_embeddings=True)[0].astype("float32")


def main():  # pragma: no cover - `uvicorn jarag.app:app` is the usual entry point
    import uvicorn
    uvicorn.run("jarag.app:app_factory", factory=True, host="0.0.0.0", port=8000)


def app_factory() -> FastAPI:
    return create_app()
