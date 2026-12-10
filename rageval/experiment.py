"""Experiment runner: config in, versioned results out.

    python -m rageval run configs/experiments.yaml

Writes results/experiments.json (summary, CIs, significance, latency) and
results/runs/<name>.npz (per-query ranks, for later comparison/analysis).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass

import numpy as np
import yaml

from . import __version__
from .chunking import Chunk, chunk_passages, index_by_pid, relevant_chunks
from .data import Dataset, load_squad
from .metrics import MISS, answer_rank, bootstrap_ci, first_rank, ndcg_at, paired_test, per_query
from .rerank import FeatureBuilder, Reranker
from .retrievers import build, time_single_queries
from .text import normalize_answer

DEPTH = 100
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")


@dataclass
class RunOutput:
    name: str
    ranked: np.ndarray
    ranks: np.ndarray
    ans_ranks: np.ndarray
    metrics: dict[str, np.ndarray]
    info: dict


def chunk_text(c: Chunk, with_title: bool = True) -> str:
    return f"{c.title}. {c.text}" if with_title else c.text


def train_reranker(cfg: dict) -> Reranker:
    tr = load_squad(cfg.get("split", "train"))
    ch = chunk_passages(tr.passages)
    byp = index_by_pid(ch)
    fb = FeatureBuilder([chunk_text(c) for c in ch], [c.title for c in ch])
    sub = tr.subset(cfg.get("queries", 20_000), seed=cfg.get("seed", 2))
    t = time.perf_counter()
    rr = Reranker(cfg.get("depth", 30)).fit(
        fb, [q.text for q in sub.queries], [relevant_chunks(q, byp) for q in sub.queries]
    )
    rr.train_seconds = time.perf_counter() - t
    if cfg.get("save_model"):  # only the full benchmark config ships its model to the API
        os.makedirs(MODELS, exist_ok=True)
        rr.save(os.path.join(MODELS, "reranker_lambdamart.txt"))
    return rr


def run_one(ds: Dataset, exp: dict, reranker: Reranker | None) -> RunOutput:
    ck = exp.get("chunking", {"strategy": "paragraph"})
    chunks = chunk_passages(ds.passages, ck.get("strategy", "paragraph"), ck.get("size", 100), ck.get("overlap", 20))
    byp = index_by_pid(chunks)
    relevant = [relevant_chunks(q, byp) for q in ds.queries]
    with_title = exp.get("title_prefix", True)
    texts = [chunk_text(c, with_title) for c in chunks]
    queries = [q.text for q in ds.queries]

    t0 = time.perf_counter()
    if exp.get("rerank"):
        if reranker is None:
            raise ValueError(f"{exp['name']}: rerank requested but no reranker was trained")
        fb = FeatureBuilder(texts, [c.title for c in chunks])
        build_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        head, _ = reranker.rerank(fb, queries, reranker.depth)
        tail, _ = fb.candidates(queries, DEPTH)  # keep BM25 order beyond the reranked head
        ranked = np.array(
            [list(h) + [c for c in t if c not in hs][: DEPTH - len(h)] for h, t in zip(head, tail) for hs in [set(h)]]
        )
        search_s = time.perf_counter() - t1

        class _Single:  # latency of one request through retrieve+rerank
            def search(self, qs, k):
                return reranker.rerank(fb, qs, k)

        lat = time_single_queries(_Single(), queries, 10, 200)
        name = f"{fb.bm25.name} -> {reranker.name}"
    else:
        r = build(exp["retriever"]).fit(texts)
        build_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        ranked, _ = r.search(queries, DEPTH)
        search_s = time.perf_counter() - t1
        lat = time_single_queries(r, queries, 10, 200)
        name = r.name

    ranks = first_rank(ranked, relevant)
    norm = [normalize_answer(c.text) for c in chunks]
    ans = answer_rank(ranked, norm, [q.answers for q in ds.queries])
    m = per_query(ranks, ans, ndcg_at(ranked, relevant))
    info = {
        "system": name,
        "chunks": len(chunks),
        "avg_chunk_words": float(np.mean([len(c.text.split()) for c in chunks])),
        "index_build_s": round(build_s, 3),
        "batch_search_s": round(search_s, 3),
        "batch_qps": round(len(queries) / search_s, 1),
        "latency": lat,
    }
    return RunOutput(exp["name"], ranked, ranks, ans, m, info)


def summarize(run: RunOutput, seed: int = 0) -> dict:
    out = {}
    for k, v in run.metrics.items():
        lo, hi = bootstrap_ci(v, seed=seed)
        out[k] = {"mean": round(float(v.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def run_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    ds = load_squad(cfg["dataset"].get("split", "dev"))
    if "subset" in cfg["dataset"]:
        ds = ds.subset(cfg["dataset"]["subset"], cfg["dataset"].get("seed", 0))
    reranker = None
    if any(e.get("rerank") for e in cfg["experiments"]):
        print("training reranker on SQuAD train ...")
        reranker = train_reranker(cfg.get("reranker_training", {}))
    out = cfg.get("output", "experiments.json")
    group = os.path.splitext(out)[0]
    os.makedirs(os.path.join(RESULTS, "runs", group), exist_ok=True)
    runs: dict[str, RunOutput] = {}
    for exp in cfg["experiments"]:
        print(f"running {exp['name']} ...")
        r = run_one(ds, exp, reranker)
        runs[r.name] = r
        np.savez_compressed(
            os.path.join(RESULTS, "runs", group, f"{r.name}.npz"),
            ranks=r.ranks,
            ans_ranks=r.ans_ranks,
            top10=r.ranked[:, :10],
        )
        print(
            f"   MRR@10={r.metrics['mrr@10'].mean():.4f}  S@1={r.metrics['success@1'].mean():.4f}  "
            f"S@5={r.metrics['success@5'].mean():.4f}  ({r.info['system']})"
        )
    base = cfg.get("baseline", cfg["experiments"][0]["name"])
    comparisons = {}
    for name, r in runs.items():
        if name == base:
            continue
        comparisons[name] = {
            m: paired_test(r.metrics[m], runs[base].metrics[m]) for m in ("mrr@10", "success@1", "success@5")
        }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    result = {
        "meta": {
            "version": __version__,
            "config": os.path.basename(path),
            "config_sha": cfg_hash,
            "dataset": {**ds.meta, "split": ds.split, "queries": len(ds.queries), "passages": len(ds.passages)},
            "python": platform.python_version(),
            "machine": platform.machine(),
            "date": time.strftime("%Y-%m-%d"),
            "baseline": base,
        },
        "reranker": None
        if reranker is None
        else {
            "name": reranker.name,
            "train_queries": reranker.n_train_queries,
            "train_seconds": round(reranker.train_seconds, 1),
            "feature_importance": reranker.importance(),
        },
        "experiments": {
            n: {
                "description": next(e.get("description", "") for e in cfg["experiments"] if e["name"] == n),
                **r.info,
                "metrics": summarize(r),
            }
            for n, r in runs.items()
        },
        "vs_baseline": comparisons,
    }
    with open(os.path.join(RESULTS, out), "w") as f:
        json.dump(result, f, indent=2)
    return result


def load_run(name: str, group: str = "experiments") -> dict:
    d = np.load(os.path.join(RESULTS, "runs", group, f"{name}.npz"))
    return {k: d[k] for k in d.files}


__all__ = ["run_config", "load_run", "MISS"]
