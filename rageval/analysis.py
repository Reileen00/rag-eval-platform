"""Failure analysis: where does each system lose, and why?

Slices every paragraph-level run by (a) lexical overlap between the question
and its gold passage, and (b) question type, then samples concrete failures
and reranker wins/losses for the dashboard.
"""

from __future__ import annotations

import json
import os
import random

import numpy as np

from .data import load_squad
from .experiment import RESULTS, load_run
from .text import question_type, tokenize

BUCKETS = [(0.0, 0.4, "<40%"), (0.4, 0.6, "40-60%"), (0.6, 0.8, "60-80%"), (0.8, 1.01, ">=80%")]


def overlap(q: str, passage: str) -> float:
    qt = set(tokenize(q))
    return len(qt & set(tokenize(passage))) / len(qt) if qt else 0.0


def _snip(text: str, n: int = 260) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def analyze(systems: list[str], best: str, baseline: str, n_examples: int = 120, seed: int = 0) -> dict:
    ds = load_squad("dev")
    P = ds.passages
    ov = np.array([overlap(q.text, P[q.gold_pid].text) for q in ds.queries])
    qtypes = np.array([question_type(q.text) for q in ds.queries])
    runs = {s: load_run(s) for s in systems}

    by_overlap = {}
    for lo, hi, label in BUCKETS:
        mask = (ov >= lo) & (ov < hi)
        by_overlap[label] = {
            "queries": int(mask.sum()),
            **{s: round(float((r["ranks"][mask] <= 1).mean()), 4) for s, r in runs.items()},
        }
    by_type = {}
    for t in ["what", "who", "when", "where", "which", "how", "how_many", "why", "other"]:
        mask = qtypes == t
        if mask.sum() >= 50:
            by_type[t] = {
                "queries": int(mask.sum()),
                **{s: round(float((r["ranks"][mask] <= 1).mean()), 4) for s, r in runs.items()},
            }

    rng = random.Random(seed)
    b, base = runs[best], runs[baseline]

    def example(i: int, run: dict) -> dict:
        q = ds.queries[i]
        top = int(run["top10"][i][0])
        return {
            "question": q.text,
            "answers": sorted(set(q.answers))[:3],
            "type": str(qtypes[i]),
            "overlap": round(float(ov[i]), 2),
            "gold_rank": int(min(run["ranks"][i], 101)),
            "gold": {"title": P[q.gold_pid].title, "text": _snip(P[q.gold_pid].text)},
            "top1": {"title": P[top].title, "text": _snip(P[top].text)},
        }

    fails = [i for i in range(len(ds.queries)) if b["ranks"][i] > 1]
    fixed = [i for i in range(len(ds.queries)) if b["ranks"][i] == 1 and base["ranks"][i] > 1]
    broke = [i for i in range(len(ds.queries)) if b["ranks"][i] > 1 and base["ranks"][i] == 1]
    same_title = sum(P[int(b["top10"][i][0])].title == P[ds.queries[i].gold_pid].title for i in fails)
    return {
        "overlap_definition": "share of the question's content words (stemmed, no stopwords) found in its gold passage",
        "by_overlap": by_overlap,
        "by_question_type": by_type,
        "best": best,
        "baseline": baseline,
        "failure_stats": {
            "top1_failures": len(fails),
            "top1_from_same_article": same_title,
            "rerank_fixed": len(fixed),
            "rerank_broke": len(broke),
        },
        "failures": [example(i, b) for i in rng.sample(fails, min(n_examples, len(fails)))],
        "rerank_fixed": [
            {**example(i, b), "baseline_rank": int(min(base["ranks"][i], 101))}
            for i in rng.sample(fixed, min(25, len(fixed)))
        ],
    }


def write(systems: list[str], best: str, baseline: str) -> dict:
    a = analyze(systems, best, baseline)
    with open(os.path.join(RESULTS, "analysis.json"), "w") as f:
        json.dump(a, f, indent=2)
    return a
