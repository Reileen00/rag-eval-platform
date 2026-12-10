"""SQuAD v1.1 loader.

SQuAD v1.1 (Rajpurkar et al., 2016; CC BY-SA 4.0) contains crowd-written
questions over Wikipedia paragraphs. We use it as an open-retrieval benchmark:
the whole split's paragraphs form the corpus and each question must retrieve
its own source paragraph out of all of them. Train and dev cover DISJOINT
Wikipedia articles, so anything tuned or trained on train is evaluated on
unseen documents.

The dataset is downloaded at runtime and verified by SHA-256; it is not
redistributed in this repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass, field

BASE = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/"
SOURCES = {
    "dev": ("dev-v1.1.json", "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
    "train": ("train-v1.1.json", "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"),
}
DEFAULT_DIR = os.environ.get("RAGEVAL_DATA", os.path.join(os.path.dirname(__file__), "..", "data", "raw"))


@dataclass(slots=True)
class Passage:
    pid: int
    title: str
    text: str


@dataclass(slots=True)
class Query:
    qid: str
    text: str
    gold_pid: int
    answers: list[str]
    answer_starts: list[int]
    title: str


@dataclass
class Dataset:
    split: str
    passages: list[Passage]
    queries: list[Query]
    meta: dict = field(default_factory=dict)

    def subset(self, n: int, seed: int = 0) -> Dataset:
        """Random subset of queries (corpus unchanged)."""
        import random

        qs = list(self.queries)
        random.Random(seed).shuffle(qs)
        return Dataset(self.split, self.passages, qs[:n], {**self.meta, "subset": n})


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(split: str, data_dir: str = DEFAULT_DIR) -> str:
    fname, sha = SOURCES[split]
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        print(f"downloading {fname} ...")
        urllib.request.urlretrieve(BASE + fname, path)
    got = _sha256(path)
    if got != sha:
        raise RuntimeError(f"{fname}: sha256 mismatch ({got}); delete it and retry")
    return path


def load_squad(split: str = "dev", data_dir: str = DEFAULT_DIR) -> Dataset:
    path = download(split, data_dir)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    passages: list[Passage] = []
    queries: list[Query] = []
    for art in raw["data"]:
        title = art["title"].replace("_", " ")
        for para in art["paragraphs"]:
            pid = len(passages)
            passages.append(Passage(pid, title, para["context"]))
            for qa in para["qas"]:
                queries.append(
                    Query(
                        qid=qa["id"],
                        text=qa["question"].strip(),
                        gold_pid=pid,
                        answers=[a["text"] for a in qa["answers"]],
                        answer_starts=[a["answer_start"] for a in qa["answers"]],
                        title=title,
                    )
                )
    return Dataset(
        split, passages, queries, {"source": "SQuAD v1.1", "articles": len(raw["data"]), "license": "CC BY-SA 4.0"}
    )
