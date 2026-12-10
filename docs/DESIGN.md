# Design

## Goal

Answer one question with evidence: **for a given corpus, which retrieval setup finds the passage that
answers the user's question, and by how much is it better than the alternatives?** In a RAG system the
retriever caps answer quality: if the right passage isn't in the context, the LLM can't use it. So this
platform measures retrieval rigorously first. LLM answer scoring is an optional layer on top.

## Evaluation protocol

| Decision | Choice | Why |
|---|---|---|
| Data | SQuAD v1.1, all 10,570 dev questions | Real, human-written questions with an exact gold passage and gold answer spans |
| Task | Retrieve from the *whole* dev corpus (2,067 passages, 48 articles) | Open retrieval, the RAG setting. Not "pick from the paragraph you were given" |
| Relevance | Chunk is from the gold paragraph **and** its char span contains an answer start | Exact and unambiguous. Works for any chunk size |
| Tuning | Only on SQuAD *train* (disjoint articles) | No test-set leakage. Dev is evaluation-only |
| Metrics | Success@{1,3,5,10,20,100}, MRR@10, nDCG@10, answer recall@{1,5,20} | Success@k: did RAG get the passage. MRR: how high. Answer recall: fair across chunk sizes |
| Uncertainty | 2,000-sample bootstrap CI on every metric | Separates real gains from noise |
| Comparisons | Paired randomisation (sign-flip) test, 10,000 permutations | Same questions for both systems, so a paired test has much more power |

## Pipeline

```
question ──► first stage (BM25 / TF-IDF / LSA / hybrid RRF) ── top-30 ──► LambdaMART reranker ──► top-k
                       ▲                                                     ▲
             chunks (paragraph | window | sentence)          25 features per (question, chunk)
```

### Retrievers (`retrievers.py`)

- **BM25.** The BM25 weight of every (doc, term) pair is precomputed once into a sparse matrix W, so
  scoring a batch of queries is a single sparse matrix product, Q · W. Full dev batch: about 50k queries/s
  on one core. Single query: about 0.2 ms.
- **TF-IDF cosine.** Sublinear TF, L2-normalised.
- **LSA dense.** TF-IDF → TruncatedSVD (256-d) → L2-normalised. Trained on the indexed corpus only.
- **Hybrid RRF.** score = Σ wᵢ / (60 + rankᵢ) over each retriever's top-100.

### Reranker (`rerank.py`)

LightGBM `LGBMRanker` (LambdaMART, NDCG-truncated at 10), 400 trees, trained on about 18.8k SQuAD-train
questions. That's the 20,000 sampled, minus the ones whose gold passage wasn't in the BM25 top-30, which
give a ranker nothing to learn from. The features:

| group | features |
|---|---|
| first stage | BM25 score, rank, ratio to top-1, gap to top-1; TF-IDF cosine and rank; LSA cosine |
| coverage | share of query terms matched (raw and IDF-weighted), max IDF matched, bigram hits/fraction |
| position | proximity (matched terms ÷ smallest window containing them), first-match position |
| sentence-level | best single sentence's IDF coverage, coverage, bigram hits |
| type match | question type; number/capitalised-word counts, crossed with when/how-many and who/where questions |
| other | title coverage, chunk length, question length |

## Serving (`api.py`)

At startup the API loads the dev corpus, builds the BM25 index plus the feature models, and loads the
committed LightGBM model (`models/reranker_lambdamart.txt`). That takes about 3 s.

| endpoint | what it does |
|---|---|
| `/search` | returns ranked chunks from `bm25` or `bm25+rerank` |
| `/ask` | adds an LLM answer when the server has `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`; returns 503 otherwise |
| `/metrics` | Prometheus counters and latency histograms |

## CI regression gate

`configs/ci.yaml` defines a fixed 2,000-question dev subset plus a reranker trained on 5,000 train
questions, which runs in about 1 minute on a GitHub runner. `rageval gate` compares the results with
`eval/baseline.json` and exits with code 1 if any tracked metric falls more than 0.01 below its baseline.
After an intentional improvement, refresh the baseline with `--update` in the same PR. The diff then shows
reviewers exactly what moved.

## Dashboard (`site/`)

A static site deployed to GitHub Pages by `pages.yml`. All data comes from `rageval export-site`. The live
search is a JavaScript port of the Python tokenizer and BM25. It was verified against the Python
implementation on 400 SQuAD questions: the top-1 result agreed on 100% of them, and the full top-10 was
identical on 95% (the differences come from float32 ties).
