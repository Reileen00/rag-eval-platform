# Decision log

Every entry follows the same pattern: what was tried, what was measured, and what was decided. Unless an
entry says otherwise, numbers are on the SQuAD v1.1 dev set (10,570 questions retrieving from 2,067 passages).

---

## D1. Use real data with exact labels

**Options.**
- (a) An LLM-generated Q&A set over some docs.
- (b) A public benchmark with human questions and exact gold passages.

**Decision: (b), SQuAD v1.1.** Synthetic questions leak the generator's phrasing and need their own
validation. SQuAD gives exact gold paragraphs and answer character offsets, which makes relevance exact
for *any* chunking scheme (D7). Train and dev cover disjoint articles, which gives a clean place to tune.

**Known cost.** SQuAD questions were written while looking at the paragraph, so word overlap is high: 46%
of questions reuse ≥ 80% of their content words. That bias favours BM25, and the README says so.

## D2. Statistics are part of the metric

A 0.4-point difference on 10k questions can be real or noise, so every metric gets a bootstrap CI and every
comparison gets a paired randomisation test. This changed conclusions. The bigrams variant
(−0.09 MRR, p = 0.59) and the no-title ablation (−0.13 MRR, p = 0.29) are **not** distinguishable from
baseline. Without the tests I'd have reported them as small losses.

## D3. Tune BM25 on train, not dev

I grid-searched k1 ∈ {0.3 … 2.0} × b ∈ {0.3 … 0.9} on 3,000 *train* questions. The surface is flat: every
setting from k1 0.3–0.75 with b 0.5–0.6 lands within 0.004 MRR. I picked k1 = 0.6, b = 0.6.

**Dev result:** MRR +0.37 points (83.6 → 84.0), p = 0.0002. Real, but small. **Lesson:** don't expect
parameter tuning to rescue a retriever.

## D4. Dense and hybrid retrieval: a negative result, kept on purpose

| system | MRR@10 |
|---|---|
| tuned BM25 | 84.0 |
| dense LSA (256-d, corpus-trained) | 64.9 |
| hybrid RRF, equal weights | 75.5 |
| hybrid RRF, dense weighted 0.3 | 81.1 |

**Interpretation.** RRF averages *ranks*, so a much weaker retriever drags good rankings down. Hybrid helps
when both components are competitive and their errors are complementary. Here the dense side isn't
competitive.

**Constraint behind it.** The build environment couldn't download pretrained embedding models, so the dense
retriever is LSA. **Next step:** plug a sentence-embedding model into the same `Retriever` interface and
re-run. The platform exists so this question can be answered with numbers.

## D5. Failure analysis found a tokenizer bug

**How it was found.** While reading sampled failures, one stood out: *"When did Mongke Khan die?"* ranked
its gold passage at **#40**. The passage spells the name "Möngke", and the ASCII word regex split that into
"M" + "ngke", so the question's rarest and most important term could never match.

**Fix.** Unicode NFKD accent folding before tokenising. 674 of the 2,067 passages contain non-ASCII
characters.

**Measured effect (tuned BM25):**
- The rank changed for 107 questions: 65 improved and 42 got worse.
- MRR on those 107 questions rose from 0.206 to 0.291.
- The Mongke question went from #40 to #3.
- The overall effect is small (+0.1 MRR), but it was a correctness bug. Every component that tokenises
  (BM25, TF-IDF, LSA, the reranker features and the in-browser demo) inherits the fix.

## D6. Learning-to-rank reranker: two iterations

| iteration | training questions | features | Success@1 | MRR@10 |
|---|---|---|---|---|
| tuned BM25 (no rerank) | — | — | 77.5 | 83.9 |
| v1 | 2,000 | 22 (chunk-level) | 78.7 | 84.7 |
| v2 | 2,000 | 25 (+ best-sentence features) | 79.1 | 84.9 |
| v3 | 20,000 | 25 | 79.8 | 85.5 |
| v3, after the D5 tokenizer fix (final) | 20,000 | 25 | **80.0** | **85.7** |

*All rows except the last were measured before the D5 accent fix. After the fix, tuned BM25 is 77.6 / 84.0.*

**Why sentence features.** A SQuAD question usually paraphrases *one sentence*. Whole-chunk bag-of-words
dilutes that signal.

**Final result against tuned BM25:**
- MRR +1.70 points (95% CI +1.42 to +2.01, p < 0.0001).
- Success@1 +2.41 points.
- Against tuned BM25 it fixed 497 questions and broke 242.
- **Cost:** p50 latency rises from 0.2 ms to about 6 ms per query, because feature extraction is pure Python.

**Honest caveat.** Most of the gain-based importance goes to BM25-relative features (`bm25_ratio_top1`,
`bm25_gap_top1`). The model mostly learns *when to trust* BM25's top result; it isn't discovering new
semantics.

## D7. Chunking: smaller chunks didn't help here

| chunking | Success@1 | answer recall@5 |
|---|---|---|
| paragraph | 77.6 | 93.9 |
| 100-word windows, 20-word overlap | 75.3 | 92.5 |
| 3-sentence chunks | 73.0 | 91.2 |

Smaller chunks lose the surrounding context that BM25 needs. Answer recall, which doesn't penalise the
stricter chunk-level target, confirms this is a real loss and not a scoring artefact.

## D8. Bug: the CI benchmark overwrote the production model

**Symptom.** Running the CI gate locally silently replaced `models/reranker_lambdamart.txt` (trained on 20k
questions) with the CI model (trained on 5k). Its per-query runs also overwrote the full benchmark's runs.

**Fix.**
- Only configs with `save_model: true` write the model.
- Per-query runs are namespaced by output file (`results/runs/<group>/`).
- The full benchmark was then re-run, and it reproduced identical numbers, which also confirmed the
  benchmark is deterministic.

## D9. The LLM layer is optional and honest

Retrieval metrics need no LLM, so the CI gate and the committed results are LLM-free and reproducible.
`rageval generate` adds an end-to-end answer evaluation with an LLM. It scores answers with SQuAD EM/F1
and tracks a grounded rate, an abstain rate, and F1 split by whether retrieval succeeded. It runs when an
API key is supplied.

The committed `generation_extractive-baseline.json` is only an offline floor:
- F1 0.14
- 99.8% grounded
- F1 0.15 when retrieval hit vs 0.03 when it missed

It proves the pipeline runs end to end. It is not an LLM result.
