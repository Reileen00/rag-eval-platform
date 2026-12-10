"""Per-query retrieval metrics + statistics (bootstrap CIs, paired tests).

Everything is computed per query first and aggregated last, so any metric
can be bootstrapped or compared pairwise between two systems.
"""

from __future__ import annotations

import numpy as np

from .text import normalize_answer

MISS = 10_000  # rank value meaning "not retrieved"


def first_rank(ranked: np.ndarray, relevant: list[set[int]]) -> np.ndarray:
    """1-based rank of the first relevant item per query (MISS if absent)."""
    out = np.full(len(relevant), MISS, dtype=np.int32)
    for i, (row, rel) in enumerate(zip(ranked, relevant)):
        for j, c in enumerate(row):
            if c in rel:
                out[i] = j + 1
                break
    return out


def answer_rank(ranked: np.ndarray, chunk_texts_norm: list[str], answers: list[list[str]]) -> np.ndarray:
    """Rank of the first chunk containing any normalised gold answer string
    (the 'top-k accuracy' used for open-domain QA, e.g. DPR)."""
    out = np.full(len(answers), MISS, dtype=np.int32)
    for i, (row, ans) in enumerate(zip(ranked, answers)):
        na = [a for a in {normalize_answer(x) for x in ans} if a]
        for j, c in enumerate(row):
            t = chunk_texts_norm[c]
            if any(a in t for a in na):
                out[i] = j + 1
                break
    return out


def ndcg_at(ranked: np.ndarray, relevant: list[set[int]], k: int = 10) -> np.ndarray:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.zeros(len(relevant))
    for i, (row, rel) in enumerate(zip(ranked, relevant)):
        gains = np.array([c in rel for c in row[:k]], dtype=float)
        ideal = disc[: min(k, len(rel))].sum()
        out[i] = (gains * disc[: len(gains)]).sum() / ideal if ideal else 0.0
    return out


def per_query(ranks: np.ndarray, ans_ranks: np.ndarray, ndcg10: np.ndarray) -> dict[str, np.ndarray]:
    m = {f"success@{k}": (ranks <= k).astype(float) for k in (1, 3, 5, 10, 20, 100)}
    m["mrr@10"] = np.where(ranks <= 10, 1.0 / ranks, 0.0)
    m["ndcg@10"] = ndcg10
    for k in (1, 5, 20):
        m[f"answer_recall@{k}"] = (ans_ranks <= k).astype(float)
    return m


# ------------------------------------------------------------------ stats --


def bootstrap_ci(x: np.ndarray, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_test(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> dict:
    """Two-sided paired randomisation (sign-flip) test on per-query differences."""
    d = a - b
    obs = d.mean()
    rng = np.random.default_rng(seed)
    nz = d[d != 0]
    if nz.size == 0:
        return {"diff": 0.0, "p_value": 1.0, "ci95": (0.0, 0.0)}
    signs = rng.choice((-1.0, 1.0), size=(n, nz.size))
    null = (signs * nz).sum(axis=1) / len(d)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1)
    return {"diff": float(obs), "p_value": float(p), "ci95": bootstrap_ci(d, seed=seed)}
