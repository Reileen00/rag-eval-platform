# rag-eval-platform

[![CI](https://github.com/Reileen00/rag-eval-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Reileen00/rag-eval-platform/actions/workflows/ci.yml)
[![Dashboard](https://github.com/Reileen00/rag-eval-platform/actions/workflows/pages.yml/badge.svg)](https://reileen00.github.io/rag-eval-platform/)

**A reproducible evaluation platform for the retrieval half of RAG.** It benchmarks chunking strategies,
retrievers and a learned reranker on **10,570 real, human-written questions (SQuAD v1.1)**. It reports
confidence intervals and significance tests, explains failures, gates every pull request on retrieval
quality in CI, and serves the best pipeline behind a FastAPI service.

**Live dashboard:** https://reileen00.github.io/rag-eval-platform/ shows the leaderboard, the failure
explorer, and BM25 search running in your browser.

## Headline results (SQuAD v1.1 dev, full corpus of 2,067 passages)

| system | MRR@10 (95% CI) | Success@1 | Success@5 | Answer recall@5 | p50 latency |
|---|---|---|---|---|---|
| BM25, textbook params (baseline) | 83.6 (83.0–84.2) | 77.1 | 92.2 | 93.8 | 0.16 ms |
| BM25, k1/b tuned on *train* | 84.0 (83.4–84.6) | 77.6 | 92.4 | 93.9 | 0.20 ms |
| **BM25 → LambdaMART reranker** | **85.7 (85.1–86.3)** | **80.0** | **93.2** | **94.4** | 6.2 ms |
| Hybrid RRF (BM25 + dense LSA) | 75.5 (74.9–76.3) | 65.6 | 88.6 | 90.7 | 8.7 ms |
| Dense LSA (256-d) | 64.9 (64.1–65.7) | 53.8 | 80.0 | 83.1 | 8.2 ms |

All 11 configurations are in [`results/REPORT.md`](results/REPORT.md).

- **The reranker beats default BM25 by +2.07 MRR points (p < 0.0001, paired randomisation test, n = 10,570).**
  It cuts top-1 misses by 13% (from 22.9% to 20.0%).
- **Hybrid isn't free.** Fusing BM25 with a weak dense retriever *lost* 8.1 MRR points. Down-weighting the
  dense side still lost 2.5.
- **77% of the remaining top-1 misses are near-misses**, meaning a different passage from the *right*
  article. That's the target for the next reranker.
- **Failure analysis caught a tokenizer bug.** "Möngke" was being split into "M" + "ngke". The fix changed
  the ranking for 107 questions and lifted MRR on those questions from 0.21 to 0.29
  ([DECISION_LOG D5](docs/DECISION_LOG.md)).

> SQuAD questions were written while looking at the passage, so they share a lot of words with it. That
> favours lexical retrieval (BM25). See [Limitations](#limitations) before generalising these results.

## What's in the box

```
rageval/
  data.py         SQuAD loader: runtime download, SHA-256 verified, train/dev = disjoint articles
  chunking.py     paragraph | sliding window | sentence groups, with exact char offsets
  retrievers.py   BM25 (sparse-matrix), TF-IDF, dense LSA, hybrid reciprocal-rank fusion
  rerank.py       25-feature LambdaMART reranker (LightGBM), trained on SQuAD train
  metrics.py      Success@k, MRR@10, nDCG@10, answer recall@k, bootstrap CIs, paired tests
  experiment.py   YAML config -> versioned results JSON + per-query runs
  analysis.py     slices by word overlap / question type, failure + "reranker fixed" samples
  generation.py   optional LLM answer step (OpenAI / Anthropic over HTTPS): SQuAD EM/F1, grounded, abstained
  api.py          FastAPI: /search /ask /results /health /metrics (Prometheus)
  cli.py          python -m rageval run | analyze | report | compare | gate | generate | export-site | serve
site/             static dashboard (GitHub Pages); in-browser BM25 is a verified port of the Python one
configs/          experiments.yaml (full benchmark), ci.yaml (2k-question regression gate)
eval/baseline.json  thresholds the CI gate enforces
```

## Quick start

```bash
pip install -e ".[dev]"
python -m rageval download                         # SQuAD v1.1 dev + train (~35 MB), checksum-verified
make bench                                         # 11 experiments + analysis + report (~5 min, 1 CPU)
python -m rageval compare bm25-ltr-rerank bm25-tuned
make serve                                         # http://127.0.0.1:8000/docs
docker compose up --build                          # same API, containerised, with healthcheck
```

```bash
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "When did Mongke Khan die?", "k": 3, "system": "bm25+rerank"}'
OPENAI_API_KEY=... python -m rageval generate --provider openai --n 200   # end-to-end RAG eval (EM/F1/grounded)
```

## Production engineering

- **CI on every push and PR** ([`ci.yml`](.github/workflows/ci.yml)):
  - `ruff` lint and format checks
  - `mypy` type checks
  - 29 tests, covering unit tests on tiny corpora plus integration tests on real SQuAD and the API
  - a Docker build with smoke tests against `/health` and `/search`
- **Retrieval regression gate.** CI re-runs a fixed 2,000-question benchmark and **fails the build** if
  MRR@10, Success@1 or Success@5 drop more than 1 point below [`eval/baseline.json`](eval/baseline.json).
  Retrieval quality is guarded like any other test.
- **Reproducibility:**
  - the dataset is checksum-verified
  - all randomness is seeded
  - every results file records its config SHA, version, date, Python version and machine
  - per-query results are stored, so any two runs can be significance-tested later without re-running
- **No tuning on the test set.** BM25 parameters and the reranker are fit on SQuAD *train*, which covers
  different Wikipedia articles from dev.
- **Observability.** Each response carries an `x-response-ms` header, and `/metrics` exposes request
  counters and latency histograms in Prometheus format.

## Limitations

- **SQuAD has high question/passage word overlap.** Over 46% of questions reuse ≥ 80% of their content
  words. That rewards BM25, so on paraphrase-heavy data (e.g. Natural Questions) the ranking of systems
  may change.
- **The "dense" retriever is corpus-trained LSA, not a pretrained neural embedding model.** This build
  environment couldn't download model weights. Any sentence-embedding model fits behind the same
  `Retriever` interface. The negative hybrid result is about *weak* dense retrievers, not dense retrieval
  in general.
- **The reranker's gain is real but modest** (+1.7 MRR over tuned BM25), and it relies mostly on BM25-score
  features. Feature extraction is pure Python, at about 6 ms per query.
- **LLM answer evaluation requires an API key.** The committed results contain only an offline extractive
  floor (`results/generation_extractive-baseline.json`), not LLM numbers.

## Docs

- [docs/DESIGN.md](docs/DESIGN.md): architecture, evaluation protocol, metrics.
- [docs/DECISION_LOG.md](docs/DECISION_LOG.md): every iteration, with the measured outcome, including the
  ones that failed.

Data: SQuAD v1.1 © Rajpurkar et al. 2016, CC BY-SA 4.0. It's downloaded at runtime, and its passages are
redistributed only in `site/data/corpus.json` for the in-browser demo, with attribution. Code: MIT.
