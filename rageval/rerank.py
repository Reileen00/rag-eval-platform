"""Second-stage learning-to-rank reranker (LightGBM LambdaMART).

Pipeline: BM25 retrieves top-`depth` candidates -> we compute 25 cheap,
interpretable features per (query, chunk) pair -> a LambdaMART model trained
on SQuAD *train* reorders them. Train and dev share no Wikipedia articles,
so the model is evaluated on documents it has never seen.

No neural model download is needed, which keeps the whole platform runnable
offline and inside CI. A cross-encoder can be dropped in behind the same
`Reranker.rerank` interface.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np

from .retrievers import BM25, LSADense, TfidfCosine
from .text import question_type, tokenize

QTYPES = ["what", "who", "whom", "whose", "when", "where", "which", "why", "how", "how_many", "how_much", "other"]
FEATURES = [
    "bm25",
    "bm25_rank",
    "bm25_ratio_top1",
    "bm25_gap_top1",
    "tfidf_cos",
    "lsa_cos",
    "tfidf_rank",
    "q_coverage",
    "q_idf_coverage",
    "bigram_hits",
    "bigram_frac",
    "proximity",
    "first_match_pos",
    "title_coverage",
    "chunk_len",
    "chunk_numbers",
    "chunk_capitalized",
    "q_len",
    "qtype",
    "num_x_qtime",
    "cap_x_qwho",
    "max_idf_matched",
    "best_sent_idf_coverage",
    "best_sent_coverage",
    "best_sent_bigrams",
]
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_NUM = re.compile(r"\b\d[\d,.]*\b")
_CAP = re.compile(r"(?<![.!?]\s)\b[A-Z][a-z]+")


def _min_window(positions: dict[str, list[int]]) -> int:
    """Smallest token window containing at least one occurrence of every key."""
    if len(positions) <= 1:
        return 1
    events = sorted((p, t) for t, ps in positions.items() for p in ps)
    have: dict[str, int] = defaultdict(int)
    need, best, left = len(positions), 10**9, 0
    covered = 0
    for p, t in events:
        if have[t] == 0:
            covered += 1
        have[t] += 1
        while covered == need:
            best = min(best, p - events[left][0] + 1)
            lt = events[left][1]
            have[lt] -= 1
            if have[lt] == 0:
                covered -= 1
            left += 1
    return best


class FeatureBuilder:
    """Holds corpus-level models (BM25, TF-IDF, LSA) and per-chunk token caches."""

    def __init__(self, texts: list[str], titles: list[str], bm25: BM25 | None = None, lsa_dim: int = 128):
        self.texts = texts
        self.bm25 = bm25 or BM25(0.6, 0.6).fit(texts)
        self.tfidf = TfidfCosine().fit(texts)
        self.lsa = LSADense(lsa_dim).fit(texts)
        self.tok = [tokenize(t) for t in texts]
        self.tokset = [set(t) for t in self.tok]
        self.bigr = [set(zip(t, t[1:])) for t in self.tok]
        # SQuAD questions usually paraphrase ONE sentence: sentence-level match
        # features capture that better than whole-chunk bag-of-words.
        self.sents = []
        for t in texts:
            ss = [tokenize(x) for x in _SENT_SPLIT.split(t)]
            self.sents.append([(set(x), set(zip(x, x[1:]))) for x in ss if x])
        self.title_tok = [set(tokenize(t)) for t in titles]
        self.nums = np.array([len(_NUM.findall(t)) for t in texts], dtype=np.float32)
        self.caps = np.array([len(_CAP.findall(t)) for t in texts], dtype=np.float32)
        vocab = self.bm25.vec.vocabulary_
        self.idf = {w: float(self.bm25.idf[i]) for w, i in vocab.items()}

    def candidates(self, queries: list[str], depth: int):
        return self.bm25.search(queries, depth)

    def features(self, queries: list[str], cand: np.ndarray, bm25_scores: np.ndarray) -> np.ndarray:
        nq, d = cand.shape
        X = np.zeros((nq, d, len(FEATURES)), dtype=np.float32)
        tf_q = self.tfidf.vec.transform(queries)
        lsa_q = self.lsa.embed(queries)
        for i, q in enumerate(queries):
            qt = tokenize(q)
            qset = list(dict.fromkeys(qt))
            qbig = set(zip(qt, qt[1:]))
            qidf = {w: self.idf.get(w, 0.0) for w in qset}
            idf_total = sum(qidf.values()) or 1.0
            qtype = question_type(q)
            ci = cand[i]
            tf_cos = (tf_q[i] @ self.tfidf.D[:, ci]).toarray().ravel()
            tf_rank = np.argsort(np.argsort(-tf_cos, kind="stable"), kind="stable")
            lsa_cos = self.lsa.E[ci] @ lsa_q[i]
            top = float(bm25_scores[i, 0]) or 1.0
            for j, c in enumerate(ci):
                toks, ts = self.tok[c], self.tokset[c]
                matched = [w for w in qset if w in ts]
                pos: dict[str, list[int]] = defaultdict(list)
                if matched:
                    ms = set(matched)
                    for p, w in enumerate(toks):
                        if w in ms:
                            pos[w].append(p)
                win = _min_window(pos) if pos else 0
                first = min(p[0] for p in pos.values()) if pos else len(toks)
                X[i, j] = (
                    bm25_scores[i, j],
                    j,
                    bm25_scores[i, j] / top,
                    top - bm25_scores[i, j],
                    tf_cos[j],
                    lsa_cos[j],
                    tf_rank[j],
                    len(matched) / max(1, len(qset)),
                    sum(qidf[w] for w in matched) / idf_total,
                    len(qbig & self.bigr[c]),
                    len(qbig & self.bigr[c]) / max(1, len(qbig)),
                    (len(matched) / win) if win else 0.0,
                    first / max(1, len(toks)),
                    len(set(qset) & self.title_tok[c]) / max(1, len(qset)),
                    len(toks),
                    self.nums[c],
                    self.caps[c],
                    len(qt),
                    QTYPES.index(qtype),
                    self.nums[c] * (qtype in ("when", "how_many", "how_much")),
                    self.caps[c] * (qtype in ("who", "whom", "whose", "where")),
                    max((qidf[w] for w in matched), default=0.0),
                    *self._best_sentence(c, qset, qidf, idf_total, qbig),
                )
        return X

    def _best_sentence(self, c, qset, qidf, idf_total, qbig) -> tuple[float, float, float]:
        best = (0.0, 0.0, 0.0)
        for st, sb in self.sents[c]:
            m = [w for w in qset if w in st]
            cand = (sum(qidf[w] for w in m) / idf_total, len(m) / max(1, len(qset)), float(len(qbig & sb)))
            if cand > best:
                best = cand
        return best


class Reranker:
    def __init__(self, depth: int = 30, params: dict | None = None):
        self.depth = depth
        self.params = {
            "objective": "lambdarank",
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "lambdarank_truncation_level": 10,
            "verbose": -1,
            "random_state": 0,
            **(params or {}),
        }
        self.booster: Any = None  # lightgbm.Booster once trained/loaded
        self.n_train_queries = 0
        self.train_seconds = 0.0
        self.name = f"ltr-rerank(lambdamart,depth={depth})"

    def fit(self, fb: FeatureBuilder, queries: list[str], relevant: list[set[int]]) -> Reranker:
        import lightgbm as lgb

        cand, sc = fb.candidates(queries, self.depth)
        X = fb.features(queries, cand, sc)
        y = np.array([[int(c in rel) for c in row] for row, rel in zip(cand, relevant)], dtype=np.int32)
        keep = y.sum(axis=1) > 0  # queries with no positive teach nothing to a ranker
        X, y = X[keep], y[keep]
        self.n_train_queries = int(keep.sum())
        model = lgb.LGBMRanker(**self.params)
        model.fit(X.reshape(-1, X.shape[2]), y.ravel(), group=[self.depth] * len(y), feature_name=FEATURES)
        self.booster = model.booster_
        return self

    @classmethod
    def load(cls, path: str, depth: int = 30) -> Reranker:
        import lightgbm as lgb

        r = cls(depth)
        r.booster = lgb.Booster(model_file=path)
        return r

    def rerank(self, fb: FeatureBuilder, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        cand, sc = fb.candidates(queries, self.depth)
        X = fb.features(queries, cand, sc)
        s = self.booster.predict(X.reshape(-1, X.shape[2])).reshape(cand.shape)
        order = np.argsort(-s, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(cand, order, axis=1), np.take_along_axis(s, order, axis=1)

    def importance(self) -> dict[str, float]:
        g = self.booster.feature_importance("gain")
        tot = g.sum() or 1.0
        return {f: round(float(v / tot), 4) for f, v in sorted(zip(FEATURES, g), key=lambda x: -x[1])}

    def save(self, path: str) -> None:
        self.booster.save_model(path)
