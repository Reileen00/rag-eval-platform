"""Answer generation + end-to-end RAG evaluation (optional; needs an LLM API key).

Retrieval metrics need no LLM. This module closes the loop: retrieve top-k
chunks, ask an LLM to answer ONLY from them, and score the answer against
SQuAD's human answers with the official EM/F1, plus two RAG-specific checks:

* grounded     - the normalised prediction appears in the retrieved context
                 (a cheap, deterministic hallucination proxy)
* abstained    - the model said it could not answer from the context

Providers are plain HTTPS calls (httpx), so there's no SDK lock-in.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import httpx

from .text import normalize_answer

PROMPT = """Answer the question using ONLY the context passages. Reply with the shortest exact \
phrase from the context that answers it (no full sentence). If the context does not contain \
the answer, reply exactly: I don't know.

{context}

Question: {question}
Answer:"""
ABSTAIN = "i dont know"


class Provider(Protocol):
    name: str

    def complete(self, prompt: str) -> str: ...


@dataclass
class OpenAIProvider:
    model: str = "gpt-4o-mini"
    name: str = "openai"

    def complete(self, prompt: str) -> str:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            timeout=60,
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={
                "model": self.model,
                "temperature": 0,
                "max_tokens": 50,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


@dataclass
class AnthropicProvider:
    model: str = "claude-haiku-5-5"
    name: str = "anthropic"

    def complete(self, prompt: str) -> str:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            timeout=60,
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            json={
                "model": self.model,
                "max_tokens": 50,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"]).strip()


@dataclass
class ExtractiveBaseline:
    """Offline, deterministic stand-in used by tests and as a floor: returns the
    context sentence with the highest question-word overlap. It is NOT a QA
    model - expect low EM - but it exercises the full pipeline without a key."""

    name: str = "extractive-baseline"

    def complete(self, prompt: str) -> str:
        ctx, q = prompt.split("\nQuestion:", 1)
        ctx = ctx.split("\n\n", 1)[1]  # drop the instructions
        ctx = re.sub(r"\[\d+\] \([^)]*\) ", "", ctx)  # drop passage markers
        qw = set(re.findall(r"\w+", q.lower()))
        sents = re.split(r"(?<=[.!?])\s+", ctx)
        return max(sents, key=lambda s: len(qw & set(re.findall(r"\w+", s.lower())))).strip()


def get_provider(name: str, model: str | None = None) -> Provider:
    if name == "openai":
        return OpenAIProvider(model or "gpt-4o-mini")
    if name == "anthropic":
        return AnthropicProvider(model or "claude-haiku-5-5")
    if name == "extractive":
        return ExtractiveBaseline()
    raise ValueError(f"unknown provider {name!r}")


def build_prompt(question: str, contexts: list[tuple[str, str]]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({t}) {c}" for i, (t, c) in enumerate(contexts))
    return PROMPT.format(context=ctx, question=question)


# ---------------------------------------------------------- SQuAD scoring --


def exact_match(pred: str, golds: list[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def f1(pred: str, golds: list[str]) -> float:
    def one(g: str) -> float:
        pt, gt = normalize_answer(pred).split(), normalize_answer(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if not pt or not gt:
            return float(pt == gt)
        if same == 0:
            return 0.0
        prec, rec = same / len(pt), same / len(gt)
        return 2 * prec * rec / (prec + rec)

    return max(one(g) for g in golds)


def score_answer(pred: str, golds: list[str], contexts: list[tuple[str, str]]) -> dict:
    np_ = normalize_answer(pred)
    ctx = normalize_answer(" ".join(c for _, c in contexts))
    return {
        "em": exact_match(pred, golds),
        "f1": f1(pred, golds),
        "abstained": float(np_ == ABSTAIN),
        "grounded": float(bool(np_) and np_ != ABSTAIN and np_ in ctx),
    }
