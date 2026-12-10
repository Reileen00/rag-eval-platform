"""Chunking strategies.

Every chunk keeps (pid, start, end) character offsets into its source passage,
so relevance is exact: a chunk is relevant to a query iff it comes from the
gold passage AND its span contains the start of a gold answer. No fuzzy
"looks relevant" labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Passage, Query
from .text import word_spans

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(slots=True)
class Chunk:
    cid: int
    pid: int
    start: int
    end: int
    title: str
    text: str


def chunk_passages(
    passages: list[Passage], strategy: str = "paragraph", size: int = 100, overlap: int = 20
) -> list[Chunk]:
    """strategy: paragraph | window (size words, overlap words) | sentence (size sentences)."""
    out: list[Chunk] = []
    for p in passages:
        if strategy == "paragraph":
            spans = [(0, len(p.text))]
        elif strategy == "window":
            ws = word_spans(p.text)
            step = max(1, size - overlap)
            spans = []
            for i in range(0, max(1, len(ws)), step):
                j = min(len(ws), i + size)
                spans.append((ws[i][0], ws[j - 1][1]))
                if j == len(ws):
                    break
        elif strategy == "sentence":
            bounds = [0] + [m.end() for m in _SENT.finditer(p.text)] + [len(p.text)]
            sents = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]
            spans = [(sents[i][0], sents[min(len(sents), i + size) - 1][1]) for i in range(0, len(sents), size)]
        else:
            raise ValueError(f"unknown chunking strategy {strategy!r}")
        for s, e in spans:
            out.append(Chunk(len(out), p.pid, s, e, p.title, p.text[s:e]))
    return out


def relevant_chunks(q: Query, by_pid: dict[int, list[Chunk]]) -> set[int]:
    rel = set()
    for c in by_pid.get(q.gold_pid, []):
        if any(c.start <= a < c.end for a in q.answer_starts):
            rel.add(c.cid)
    return rel


def index_by_pid(chunks: list[Chunk]) -> dict[int, list[Chunk]]:
    d: dict[int, list[Chunk]] = {}
    for c in chunks:
        d.setdefault(c.pid, []).append(c)
    return d
