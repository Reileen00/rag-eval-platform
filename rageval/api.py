"""FastAPI service.

    uvicorn rageval.api:app --port 8000      # or: docker compose up

Endpoints
  GET  /health        liveness + corpus size + startup time
  GET  /systems       available retrieval systems
  POST /search        {"query": str, "k": int, "system": "bm25" | "bm25+rerank"}
  POST /ask           retrieval + LLM answer (needs OPENAI_API_KEY or ANTHROPIC_API_KEY)
  GET  /results       latest benchmark results (results/experiments.json)
  GET  /metrics       Prometheus text exposition (request counts, latency)
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .experiment import RESULTS
from .generation import get_provider
from .pipeline import Pipeline

STATE: dict = {}
COUNTS: dict[str, int] = defaultdict(int)
LAT_SUM: dict[str, float] = defaultdict(float)
BUCKETS = (1, 5, 10, 25, 50, 100, 250, 1000, 5000)
HIST: dict[str, list[int]] = defaultdict(lambda: [0] * (len(BUCKETS) + 1))


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["pipe"] = Pipeline(os.environ.get("RAGEVAL_SPLIT", "dev"))
    yield
    STATE.clear()


app = FastAPI(title="rag-eval-platform", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    key = f"{request.method} {request.url.path} {resp.status_code}"
    COUNTS[key] += 1
    LAT_SUM[request.url.path] += ms
    h = HIST[request.url.path]
    h[next((i for i, b in enumerate(BUCKETS) if ms <= b), len(BUCKETS))] += 1
    resp.headers["x-response-ms"] = f"{ms:.2f}"
    return resp


class SearchReq(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(5, ge=1, le=50)
    system: str = "bm25+rerank"


class AskReq(SearchReq):
    k: int = Field(3, ge=1, le=10)
    provider: str = "openai"
    model: str | None = None


@app.get("/health")
def health():
    p: Pipeline = STATE["pipe"]
    return {"ok": True, "chunks": len(p.chunks), "startup_s": round(p.startup_s, 2), "systems": p.systems}


@app.get("/systems")
def systems():
    return {"systems": STATE["pipe"].systems}


@app.post("/search")
def search(req: SearchReq):
    try:
        return {"query": req.query, "system": req.system, "hits": STATE["pipe"].search(req.query, req.k, req.system)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/ask")
def ask(req: AskReq):
    env = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(req.provider)
    if env and not os.environ.get(env):
        raise HTTPException(503, f"{env} is not set on the server")
    try:
        return STATE["pipe"].ask(req.query, get_provider(req.provider, req.model), req.k, req.system)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/results")
def results():
    path = os.path.join(RESULTS, "experiments.json")
    if not os.path.exists(path):
        raise HTTPException(404, "no results yet; run `python -m rageval run configs/experiments.yaml`")
    with open(path) as f:
        return json.load(f)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    lines = ["# TYPE rageval_requests_total counter"]
    for k, v in sorted(COUNTS.items()):
        m, path, code = k.split(" ")
        lines.append(f'rageval_requests_total{{method="{m}",path="{path}",code="{code}"}} {v}')
    lines.append("# TYPE rageval_request_ms histogram")
    for path, h in HIST.items():
        cum = 0
        for b, c in zip([*map(str, BUCKETS), "+Inf"], h):
            cum += c
            lines.append(f'rageval_request_ms_bucket{{path="{path}",le="{b}"}} {cum}')
        lines.append(f'rageval_request_ms_sum{{path="{path}"}} {LAT_SUM[path]:.3f}')
        lines.append(f'rageval_request_ms_count{{path="{path}"}} {cum}')
    return "\n".join(lines) + "\n"
