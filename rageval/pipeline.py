"""Serving-time retrieval pipeline: corpus + BM25 (+ optional LTR reranker)."""

from __future__ import annotations

import os
import time

from .chunking import chunk_passages
from .data import load_squad
from .experiment import MODELS, chunk_text
from .generation import Provider, build_prompt, score_answer
from .rerank import FeatureBuilder, Reranker

RERANKER_PATH = os.path.join(MODELS, "reranker_lambdamart.txt")


class Pipeline:
    def __init__(self, split: str = "dev", with_reranker: bool = True):
        t = time.perf_counter()
        self.ds = load_squad(split)
        self.chunks = chunk_passages(self.ds.passages)
        self.fb = FeatureBuilder([chunk_text(c) for c in self.chunks], [c.title for c in self.chunks])
        self.reranker = Reranker.load(RERANKER_PATH) if with_reranker and os.path.exists(RERANKER_PATH) else None
        self.startup_s = time.perf_counter() - t

    @property
    def systems(self) -> list[str]:
        return ["bm25"] + (["bm25+rerank"] if self.reranker else [])

    def search(self, query: str, k: int = 5, system: str = "bm25+rerank") -> list[dict]:
        if system == "bm25+rerank" and self.reranker:
            idx, sc = self.reranker.rerank(self.fb, [query], k)
        elif system in ("bm25", "bm25+rerank"):
            idx, sc = self.fb.candidates([query], k)
        else:
            raise ValueError(f"unknown system {system!r}; choose from {self.systems}")
        return [
            {
                "rank": r + 1,
                "chunk_id": int(c),
                "score": round(float(s), 4),
                "title": self.chunks[c].title,
                "text": self.chunks[c].text,
            }
            for r, (c, s) in enumerate(zip(idx[0], sc[0]))
        ]

    def ask(
        self,
        query: str,
        provider: Provider,
        k: int = 3,
        system: str = "bm25+rerank",
        gold_answers: list[str] | None = None,
    ) -> dict:
        hits = self.search(query, k, system)
        ctx = [(h["title"], h["text"]) for h in hits]
        t = time.perf_counter()
        answer = provider.complete(build_prompt(query, ctx))
        out = {
            "answer": answer,
            "provider": provider.name,
            "llm_ms": round((time.perf_counter() - t) * 1000, 1),
            "contexts": hits,
        }
        if gold_answers:
            out["scores"] = score_answer(answer, gold_answers, ctx)
        return out
