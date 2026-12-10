"""Integration tests on the real SQuAD dev set (downloaded on first run, ~5 MB)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rageval.chunking import chunk_passages, index_by_pid, relevant_chunks
from rageval.data import load_squad
from rageval.metrics import first_rank
from rageval.retrievers import BM25


@pytest.fixture(scope="module")
def dev():
    return load_squad("dev")


def test_dataset_shape_and_checksum(dev):
    assert len(dev.passages) == 2067 and len(dev.queries) == 10570
    q = dev.queries[0]
    assert any(dev.passages[q.gold_pid].text[s : s + len(a)] == a for a, s in zip(q.answers, q.answer_starts))


def test_bm25_quality_floor_on_real_data(dev):
    sub = dev.subset(1000, seed=0)
    ch = chunk_passages(sub.passages)
    rel = [relevant_chunks(q, index_by_pid(ch)) for q in sub.queries]
    idx, _ = BM25(0.6, 0.6).fit([f"{c.title}. {c.text}" for c in ch]).search([q.text for q in sub.queries], 10)
    r = first_rank(idx, rel)
    assert np.mean(r <= 1) > 0.72 and np.mean(r <= 10) > 0.93


def test_api_endpoints():
    from rageval.api import app

    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["ok"] and h["chunks"] == 2067
        r = c.post("/search", json={"query": "Which NFL team represented the AFC at Super Bowl 50?", "k": 3})
        assert r.status_code == 200
        hits = r.json()["hits"]
        assert len(hits) == 3 and hits[0]["title"] == "Super Bowl 50"
        assert c.post("/search", json={"query": "x", "system": "nope"}).status_code == 400
        assert c.post("/search", json={"query": ""}).status_code == 422
        a = c.post("/ask", json={"query": "When did Mongke Khan die?", "provider": "extractive"}).json()
        assert any(a["answer"] in h["text"] for h in a["contexts"])  # extractive = copied from context
        assert any("1259" in h["text"] for h in a["contexts"])  # gold passage was retrieved
        assert c.post("/ask", json={"query": "q", "provider": "openai"}).status_code in (200, 503)
        m = c.get("/metrics").text
        assert 'rageval_requests_total{method="POST",path="/search",code="200"}' in m
