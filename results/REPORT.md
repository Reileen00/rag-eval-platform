# Benchmark report

SQuAD v1.1 **dev**: 10,570 questions, 2,067 passages from 48 Wikipedia articles. Each question retrieves from the whole corpus. Generated 2026-12-10 (config `experiments.yaml`, sha `141ba80825de`, Python 3.13.18, x86_64).

95% CIs: 2,000-sample bootstrap over questions. p: paired randomisation test vs `bm25-default` (10,000 sign flips).

| experiment | MRR@10 (95% CI) | Success@1 | Success@5 | Success@20 | Answer recall@5 | Δ MRR vs baseline | p | p50 latency |
|---|---|---|---|---|---|---|---|---|
| **bm25-ltr-rerank** | 85.7 (85.1–86.3) | 80.0 | 93.2 | 96.9 | 94.4 | +2.07 pts | <0.0001 | 6.19 ms |
| **bm25-tuned** | 84.0 (83.4–84.6) | 77.6 | 92.4 | 96.7 | 93.9 | +0.37 pts | 0.0002 | 0.20 ms |
| **bm25-default** | 83.6 (83.0–84.2) | 77.1 | 92.2 | 96.7 | 93.8 | — | — | 0.16 ms |
| **bm25-tuned-bigrams** | 83.5 (83.0–84.2) | 77.0 | 92.2 | 96.8 | 93.9 | -0.09 pts | 0.5890 | 0.18 ms |
| **bm25-no-title** | 83.5 (82.9–84.1) | 77.1 | 91.9 | 96.4 | 93.5 | -0.13 pts | 0.2900 | 0.17 ms |
| **bm25-window100** | 82.0 (81.3–82.6) | 75.3 | 90.8 | 95.6 | 92.5 | -1.67 pts | <0.0001 | 0.15 ms |
| **hybrid-rrf-weighted** | 81.1 (80.5–81.7) | 73.2 | 91.9 | 96.9 | 93.4 | -2.51 pts | <0.0001 | 7.50 ms |
| **bm25-sentence3** | 80.2 (79.5–80.8) | 73.0 | 89.6 | 94.8 | 91.2 | -3.45 pts | <0.0001 | 0.17 ms |
| **tfidf** | 79.4 (78.7–80.0) | 71.2 | 90.0 | 96.3 | 91.9 | -4.27 pts | <0.0001 | 0.66 ms |
| **hybrid-rrf** | 75.5 (74.9–76.3) | 65.6 | 88.6 | 96.5 | 90.7 | -8.08 pts | <0.0001 | 8.74 ms |
| **lsa-dense** | 64.9 (64.1–65.7) | 53.8 | 80.0 | 93.3 | 83.1 | -18.76 pts | <0.0001 | 8.15 ms |

Sub-paragraph chunking (window, sentence) is scored on the exact chunk containing the answer, a stricter target than whole paragraphs; compare those runs on **answer recall** too.

- `bm25-ltr-rerank`: Tuned BM25 top-30 reranked by LambdaMART (25 features, trained on SQuAD train)
- `bm25-tuned`: BM25 with k1/b tuned on 3,000 TRAIN questions (never on dev)
- `bm25-default`: Okapi BM25 with textbook parameters (k1=1.2, b=0.75)
- `bm25-tuned-bigrams`: Tuned BM25 + word-bigram terms
- `bm25-no-title`: Ablation - tuned BM25 without the article title prepended to each chunk
- `bm25-window100`: Tuned BM25 over 100-word windows with 20-word overlap
- `hybrid-rrf-weighted`: RRF with the dense side down-weighted to 0.3
- `bm25-sentence3`: Tuned BM25 over 3-sentence chunks
- `tfidf`: TF-IDF cosine similarity (sublinear tf)
- `hybrid-rrf`: Reciprocal-rank fusion of tuned BM25 and LSA (equal weights)
- `lsa-dense`: Dense retrieval with 256-d LSA embeddings trained on the corpus

## Success@1 by question/passage word overlap

_share of the question's content words (stemmed, no stopwords) found in its gold passage_

| overlap | questions | bm25-default | bm25-tuned | tfidf | lsa-dense | hybrid-rrf | bm25-ltr-rerank |
|---|---|---|---|---|---|---|---|
| <40% | 711 | 15.2 | 14.2 | 14.8 | 7.2 | 9.3 | 16.7 |
| 40-60% | 1,608 | 56.4 | 55.3 | 51.2 | 30.7 | 41.6 | 58.8 |
| 60-80% | 3,335 | 78.2 | 78.6 | 71.2 | 50.9 | 65.2 | 81.8 |
| >=80% | 4,916 | 92.0 | 93.4 | 86.0 | 70.1 | 81.8 | 94.9 |

Of the best system's 2,111 top-1 misses, 1,626 (77%) ranked a passage from the *same article* first. The reranker fixed 497 questions and broke 242 relative to tuned BM25.

## Reranker

ltr-rerank(lambdamart,depth=30), trained on 18,832 SQuAD-train questions in 101.7s. Top features by gain: `bm25_ratio_top1` 55%, `bm25_gap_top1` 32%, `bm25_rank` 2%, `proximity` 1%, `lsa_cos` 1%, `best_sent_bigrams` 1%.
