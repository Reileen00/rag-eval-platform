"""Fast unit tests: tiny in-memory corpora, no dataset download needed."""

import numpy as np
import pytest

from rageval.chunking import chunk_passages, index_by_pid, relevant_chunks
from rageval.data import Passage, Query
from rageval.generation import ExtractiveBaseline, build_prompt, exact_match, f1, score_answer
from rageval.metrics import MISS, answer_rank, bootstrap_ci, first_rank, ndcg_at, paired_test, per_query
from rageval.rerank import FEATURES, FeatureBuilder, Reranker, _min_window
from rageval.retrievers import BM25, HybridRRF, LSADense, TfidfCosine, build
from rageval.text import fold, normalize_answer, question_type, tokenize

DOCS = [
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France, completed in 1889.",
    "Möngke Khan led a campaign against the Song dynasty and died in 1259 without a successor.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "The Great Wall of China was built over centuries to protect against nomadic raids.",
    "Paris is the capital of France and its largest city by population.",
]


# ------------------------------------------------------------------ text --
def test_tokenize_folds_accents_and_drops_stopwords():
    assert tokenize("When did Möngke Khan die?") == ["mongke", "khan", "die"]
    assert fold("Zürich café") == "Zurich cafe"


def test_normalize_answer_matches_squad_official():
    assert normalize_answer("The  Denver Broncos!") == "denver broncos"


@pytest.mark.parametrize(
    "q,t",
    [
        ("How many people live there?", "how_many"),
        ("Who won?", "who"),
        ("In what year?", "what"),
        ("Name it.", "other"),
    ],
)
def test_question_type(q, t):
    assert question_type(q) == t


# -------------------------------------------------------------- chunking --
def test_window_chunks_cover_text_and_relevance_is_exact():
    p = [Passage(0, "T", " ".join(f"w{i}" for i in range(250)))]
    ch = chunk_passages(p, "window", size=100, overlap=20)
    assert [c.start for c in ch][0] == 0 and ch[-1].end == len(p[0].text)
    ans_at = p[0].text.index("w150")
    q = Query("q", "x", 0, ["w150"], [ans_at], "T")
    rel = relevant_chunks(q, index_by_pid(ch))
    assert rel and all(ch[c].start <= ans_at < ch[c].end for c in rel)


def test_sentence_chunks():
    p = [Passage(0, "T", "One. Two two. Three three three. Four.")]
    assert len(chunk_passages(p, "sentence", size=2)) == 2


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk_passages([Passage(0, "T", "x")], "nope")


# ------------------------------------------------------------ retrievers --
@pytest.mark.parametrize(
    "spec",
    [
        {"type": "bm25"},
        {"type": "tfidf"},
        {"type": "bm25", "bigrams": True},
        {"type": "hybrid", "parts": [{"type": "bm25"}, {"type": "tfidf"}]},
    ],
)
def test_retrievers_find_the_obvious_document(spec):
    r = build(spec).fit(DOCS)
    idx, scores = r.search(["When did Mongke Khan die", "capital of France"], 3)
    assert idx.shape == (2, 3)
    assert idx[0, 0] == 1 and idx[1, 0] == 4
    assert np.all(np.diff(scores, axis=1) <= 1e-6)  # sorted descending


def test_bm25_matches_reference_formula():
    r = BM25(1.2, 0.75).fit(DOCS)
    s = r.score(["paris"])[0]
    toks = [tokenize(d) for d in DOCS]
    avgdl = np.mean([len(t) for t in toks])
    term = tokenize("paris")[0]
    n, df = len(DOCS), sum(term in t for t in toks)
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    for i, t in enumerate(toks):
        tf = t.count(term)
        ref = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * len(t) / avgdl)) if tf else 0
        assert s[i] == pytest.approx(ref, rel=1e-5)


def test_lsa_dense_shapes():
    r = LSADense(dim=3).fit(DOCS)
    assert r.E.shape == (5, 3)
    assert np.allclose(np.linalg.norm(r.E, axis=1), 1, atol=1e-5)


def test_hybrid_name_and_type_errors():
    h = HybridRRF([BM25(), TfidfCosine()])
    assert "bm25" in h.name and "tfidf" in h.name
    with pytest.raises(ValueError):
        build({"type": "colbert"})


# --------------------------------------------------------------- metrics --
def test_first_rank_mrr_success():
    ranked = np.array([[3, 1, 2], [0, 1, 2], [5, 6, 7]])
    ranks = first_rank(ranked, [{1}, {0}, {9}])
    assert list(ranks) == [2, 1, MISS]
    m = per_query(ranks, ranks, np.zeros(3))
    assert m["mrr@10"].tolist() == [0.5, 1.0, 0.0]
    assert m["success@1"].mean() == pytest.approx(1 / 3)


def test_answer_rank_uses_normalised_strings():
    assert answer_rank(np.array([[0, 1]]), ["foo", "the denver broncos won"], [["Denver Broncos"]])[0] == 2


def test_ndcg_perfect_and_zero():
    assert ndcg_at(np.array([[1, 2, 3]]), [{1}])[0] == pytest.approx(1.0)
    assert ndcg_at(np.array([[4, 5, 6]]), [{1}])[0] == 0.0


def test_bootstrap_ci_brackets_mean():
    x = np.random.default_rng(0).random(500)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi


def test_paired_test_detects_real_difference_and_not_noise():
    rng = np.random.default_rng(1)
    a = rng.random(2000)
    assert paired_test(a + 0.05, a)["p_value"] < 0.001
    assert paired_test(a, a)["p_value"] == 1.0


# ---------------------------------------------------------------- rerank --
def test_min_window():
    assert _min_window({"a": [0, 10], "b": [3], "c": [5, 20]}) == 6
    assert _min_window({"a": [4]}) == 1


def test_feature_builder_and_reranker_roundtrip(tmp_path):
    docs = DOCS * 8
    fb = FeatureBuilder(docs, ["t"] * len(docs), lsa_dim=4)
    qs = [
        "When did Mongke Khan die",
        "capital of France",
        "what does photosynthesis convert",
        "why was the great wall built",
        "eiffel tower completed",
    ] * 12
    rel = [{1, 6}, {4, 9}, {2, 7}, {3, 8}, {0, 5}] * 12
    rr = Reranker(depth=5, params={"n_estimators": 20, "min_child_samples": 1}).fit(fb, qs, rel)
    X = fb.features(qs[:1], *fb.candidates(qs[:1], 5))
    assert X.shape == (1, 5, len(FEATURES)) and np.isfinite(X).all()
    path = tmp_path / "m.txt"
    rr.save(str(path))
    idx, _ = Reranker.load(str(path), depth=5).rerank(fb, qs[:2], 3)
    assert idx.shape == (2, 3)


# ------------------------------------------------------------ generation --
def test_squad_em_f1():
    assert exact_match("the Denver Broncos", ["Denver Broncos"]) == 1.0
    assert f1("Denver", ["Denver Broncos"]) == pytest.approx(2 / 3)
    assert f1("x", ["Denver Broncos"]) == 0.0


def test_grounded_and_abstain():
    ctx = [("T", "He died in 1259 without a successor.")]
    assert score_answer("1259", ["1259"], ctx)["grounded"] == 1.0
    assert score_answer("1300", ["1259"], ctx)["grounded"] == 0.0
    assert score_answer("I don't know.", ["1259"], ctx)["abstained"] == 1.0


def test_extractive_baseline_ignores_instructions():
    ans = ExtractiveBaseline().complete(build_prompt("When did Mongke die?", [("Yuan", DOCS[1])]))
    assert "1259" in ans and "context" not in ans.lower()
