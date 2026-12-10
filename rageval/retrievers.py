"""First-stage retrievers. All share one interface:

    r = Retriever(...).fit(texts)          # texts: list[str] (one per chunk)
    idx, scores = r.search(queries, k)     # arrays of shape (n_queries, k)

Scoring is vectorised as sparse/dense matrix products and processed in
query batches, so a full SQuAD-dev run (10,570 queries) takes seconds.
"""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import tokenize

BATCH = 512


class Retriever(Protocol):
    name: str

    def fit(self, texts: list[str]) -> Retriever: ...

    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]: ...


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    s = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-s, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(s, order, axis=1)


def _batched(fn, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
    idxs, scs = [], []
    for i in range(0, len(queries), BATCH):
        idx, sc = _topk(fn(queries[i : i + BATCH]), k)
        idxs.append(idx)
        scs.append(sc)
    return np.vstack(idxs), np.vstack(scs)


def _analyzer(bigrams: bool):
    def an(text: str) -> list[str]:
        t = tokenize(text)
        return t + [f"{a}_{b}" for a, b in zip(t, t[1:])] if bigrams else t

    return an


class BM25:
    """Okapi BM25, precomputed as a sparse doc-term weight matrix."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, bigrams: bool = False):
        self.k1, self.b, self.bigrams = k1, b, bigrams
        self.name = f"bm25(k1={k1},b={b}{',bigrams' if bigrams else ''})"

    def fit(self, texts: list[str]) -> BM25:
        self.vec = CountVectorizer(analyzer=_analyzer(self.bigrams))
        tf = self.vec.fit_transform(texts).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        W = sp.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape)
        self.W = (W @ sp.diags(self.idf)).T.tocsr().astype(np.float32)  # terms x docs
        return self

    def score(self, queries: list[str]) -> np.ndarray:
        Q = self.vec.transform(queries).astype(np.float32)
        return (Q @ self.W).toarray()

    def search(self, queries: list[str], k: int):
        return _batched(self.score, queries, k)


class TfidfCosine:
    def __init__(self):
        self.name = "tfidf-cosine"

    def fit(self, texts: list[str]) -> TfidfCosine:
        self.vec = TfidfVectorizer(analyzer=_analyzer(False), sublinear_tf=True)
        self.D = self.vec.fit_transform(texts).astype(np.float32).T.tocsr()
        return self

    def score(self, queries: list[str]) -> np.ndarray:
        return (self.vec.transform(queries).astype(np.float32) @ self.D).toarray()

    def search(self, queries: list[str], k: int):
        return _batched(self.score, queries, k)


class LSADense:
    """Dense retriever: TF-IDF -> truncated SVD (latent semantic analysis) embeddings.

    Trained only on the corpus being indexed (no external model download),
    which makes it a fair 'dense, corpus-trained' baseline. Swap in any
    sentence-embedding model behind the same interface.
    """

    def __init__(self, dim: int = 256, seed: int = 0):
        self.dim, self.seed = dim, seed
        self.name = f"lsa-dense(d={dim})"

    def fit(self, texts: list[str]) -> LSADense:
        self.vec = TfidfVectorizer(analyzer=_analyzer(False), sublinear_tf=True)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(self.dim, random_state=self.seed).fit(X)
        self.E = normalize(self.svd.transform(X)).astype(np.float32)
        return self

    def embed(self, queries: list[str]) -> np.ndarray:
        return normalize(self.svd.transform(self.vec.transform(queries))).astype(np.float32)

    def score(self, queries: list[str]) -> np.ndarray:
        return self.embed(queries) @ self.E.T

    def search(self, queries: list[str], k: int):
        return _batched(self.score, queries, k)


class HybridRRF:
    """Reciprocal Rank Fusion of several retrievers: score = sum 1/(c + rank)."""

    def __init__(self, parts: list, c: int = 60, depth: int = 100, weights: list[float] | None = None):
        self.parts, self.c, self.depth = parts, c, depth
        self.weights = weights or [1.0] * len(parts)
        self.name = "hybrid-rrf(" + "+".join(p.name for p in parts) + ")"

    def fit(self, texts: list[str]) -> HybridRRF:
        for p in self.parts:
            p.fit(texts)
        self.n = len(texts)
        return self

    def search(self, queries: list[str], k: int):
        fused = np.zeros((len(queries), self.n), dtype=np.float32)
        rows = np.arange(len(queries))[:, None]
        ranks = 1.0 / (self.c + np.arange(1, self.depth + 1, dtype=np.float32))
        for w, p in zip(self.weights, self.parts):
            idx, _ = p.search(queries, self.depth)
            np.add.at(fused, (np.broadcast_to(rows, idx.shape), idx), w * ranks[: idx.shape[1]])
        return _topk(fused, k)


def build(spec: dict):
    """Build a retriever from a config dict, e.g. {"type": "bm25", "k1": 0.9}."""
    t = spec["type"]
    if t == "bm25":
        return BM25(spec.get("k1", 1.2), spec.get("b", 0.75), spec.get("bigrams", False))
    if t == "tfidf":
        return TfidfCosine()
    if t == "lsa":
        return LSADense(spec.get("dim", 256))
    if t == "hybrid":
        return HybridRRF(
            [build(p) for p in spec["parts"]], spec.get("c", 60), spec.get("depth", 100), spec.get("weights")
        )
    raise ValueError(f"unknown retriever {t!r}")


def time_single_queries(r, queries: list[str], k: int = 10, n: int = 200) -> dict:
    """Latency of one-query-at-a-time search (what an API request sees)."""
    lat = []
    for q in queries[:n]:
        t = time.perf_counter()
        r.search([q], k)
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    return {"p50_ms": lat[len(lat) // 2], "p95_ms": lat[int(0.95 * len(lat))]}
