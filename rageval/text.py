"""Tokenisation and answer normalisation shared by every component."""

from __future__ import annotations

import re
import string
import unicodedata
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD = re.compile(r"[A-Za-z0-9]+(?:'[a-z]+)?")
STOP = frozenset(ENGLISH_STOP_WORDS) | {"s", "did", "does", "doing"}
WH_WORDS = ("how many", "how much", "who", "whom", "whose", "when", "where", "which", "why", "how", "what")


@lru_cache(maxsize=200_000)
def stem(w: str) -> str:
    """Tiny suffix stripper (S-stemmer + -ing/-ed). Deterministic, dependency-free."""
    if len(w) <= 3 or w.isdigit():
        return w
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "s" and w.endswith(("ss", "us", "is")):
                return w
            return w[: -len(suf)] + rep
    return w


def fold(text: str) -> str:
    """Accent folding: 'Möngke' -> 'Mongke'. Without it the ASCII word regex
    splits 'Möngke' into 'M' + 'ngke' and the question 'When did Mongke Khan
    die?' can't match its passage (found via failure analysis, see D5)."""
    if text.isascii():
        return text
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    toks = (t.lower() for t in _WORD.findall(fold(text)))
    return [stem(t) for t in toks if not (drop_stop and t in STOP)]


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def question_type(q: str) -> str:
    ql = q.lower()
    for w in WH_WORDS:
        if re.search(rf"\b{w}\b", ql):
            return w.replace(" ", "_")
    return "other"


def normalize_answer(s: str) -> str:
    """Official SQuAD v1.1 normalisation: lower, strip punctuation/articles/whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())
