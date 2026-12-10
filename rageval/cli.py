"""python -m rageval <command>

download   [split ...]                    fetch + checksum SQuAD v1.1
run        CONFIG                         run an experiment grid -> results/*.json
analyze                                   failure analysis -> results/analysis.json
report                                    results/REPORT.md (leaderboard, significance, slices)
compare    A B                            paired significance test between two stored runs
gate       CONFIG --baseline FILE         CI regression gate (exit 1 on regression)
generate   --provider P [--n N]           end-to-end RAG eval with an LLM (EM/F1/grounded)
export-site                               copy results + corpus into site/data for the dashboard
serve                                     run the FastAPI service
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

from .experiment import RESULTS

SITE_DATA = os.path.join(os.path.dirname(__file__), "..", "site", "data")
ANALYSIS_SYSTEMS = ["bm25-default", "bm25-tuned", "tfidf", "lsa-dense", "hybrid-rrf", "bm25-ltr-rerank"]


def _load(name: str = "experiments.json") -> dict:
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def cmd_download(a):
    from .data import download

    for s in a.splits:
        print(s, "->", download(s))


def cmd_run(a):
    from .experiment import run_config

    run_config(a.config)
    print(f"wrote {RESULTS}/")


def cmd_analyze(a):
    from .analysis import write

    s = write(ANALYSIS_SYSTEMS, "bm25-ltr-rerank", "bm25-tuned")["failure_stats"]
    print(json.dumps(s, indent=2))


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def cmd_report(a):
    R = _load()
    m = R["meta"]
    exps = sorted(R["experiments"].items(), key=lambda kv: -kv[1]["metrics"]["mrr@10"]["mean"])
    L = [
        "# Benchmark report",
        "",
        f"SQuAD v1.1 **{m['dataset']['split']}**: {m['dataset']['queries']:,} questions, "
        f"{m['dataset']['passages']:,} passages from {m['dataset']['articles']} Wikipedia articles. "
        f"Each question retrieves from the whole corpus. Generated {m['date']} (config `{m['config']}`, "
        f"sha `{m['config_sha']}`, Python {m['python']}, {m['machine']}).",
        "",
        "95% CIs: 2,000-sample bootstrap over questions. p: paired randomisation test vs "
        f"`{m['baseline']}` (10,000 sign flips).",
        "",
        "| experiment | MRR@10 (95% CI) | Success@1 | Success@5 | Success@20 | Answer recall@5 | Δ MRR vs baseline | p | p50 latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n, e in exps:
        x = e["metrics"]
        c = R["vs_baseline"].get(n, {}).get("mrr@10")
        delta = f"{c['diff'] * 100:+.2f} pts" if c else "—"
        p = (f"{c['p_value']:.4f}" if c and c["p_value"] >= 0.0001 else "<0.0001") if c else "—"
        L.append(
            f"| **{n}** | {pct(x['mrr@10']['mean'])} ({pct(x['mrr@10']['ci95'][0])}–{pct(x['mrr@10']['ci95'][1])}) | "
            f"{pct(x['success@1']['mean'])} | {pct(x['success@5']['mean'])} | {pct(x['success@20']['mean'])} | "
            f"{pct(x['answer_recall@5']['mean'])} | {delta} | {p} | {e['latency']['p50_ms']:.2f} ms |"
        )
    L += [
        "",
        "Sub-paragraph chunking (window, sentence) is scored on the exact chunk containing the answer, a "
        "stricter target than whole paragraphs; compare those runs on **answer recall** too.",
        "",
    ]
    for n, e in exps:
        L.append(f"- `{n}`: {e['description']}")
    if os.path.exists(os.path.join(RESULTS, "analysis.json")):
        A = _load("analysis.json")
        systems = [s for s in ANALYSIS_SYSTEMS if s in next(iter(A["by_overlap"].values()))]
        L += [
            "",
            "## Success@1 by question/passage word overlap",
            "",
            f"_{A['overlap_definition']}_",
            "",
            "| overlap | questions | " + " | ".join(systems) + " |",
            "|---|---|" + "---|" * len(systems),
        ]
        for b, row in A["by_overlap"].items():
            L.append(f"| {b} | {row['queries']:,} | " + " | ".join(pct(row[s]) for s in systems) + " |")
        f = A["failure_stats"]
        L += [
            "",
            f"Of the best system's {f['top1_failures']:,} top-1 misses, {f['top1_from_same_article']:,} "
            f"({100 * f['top1_from_same_article'] / f['top1_failures']:.0f}%) ranked a passage from the *same article* first. "
            f"The reranker fixed {f['rerank_fixed']} questions and broke {f['rerank_broke']} relative to tuned BM25.",
        ]
    if R.get("reranker"):
        rr = R["reranker"]
        top = list(rr["feature_importance"].items())[:6]
        L += [
            "",
            "## Reranker",
            "",
            f"{rr['name']}, trained on {rr['train_queries']:,} SQuAD-train questions in "
            f"{rr['train_seconds']}s. Top features by gain: " + ", ".join(f"`{k}` {v:.0%}" for k, v in top) + ".",
        ]
    with open(os.path.join(RESULTS, "REPORT.md"), "w") as f_:
        f_.write("\n".join(L) + "\n")
    print("wrote results/REPORT.md")


def cmd_compare(a):
    from .experiment import load_run
    from .metrics import paired_test

    ra, rb = load_run(a.a), load_run(a.b)
    import numpy as np

    for metric, fn in (
        ("success@1", lambda r: (r <= 1).astype(float)),
        ("mrr@10", lambda r: np.where(r <= 10, 1.0 / r, 0.0)),
    ):
        t = paired_test(fn(ra["ranks"]), fn(rb["ranks"]))
        print(
            f"{metric:10s} {a.a} - {a.b} = {t['diff']:+.4f}  95% CI {t['ci95'][0]:+.4f}..{t['ci95'][1]:+.4f}  p={t['p_value']:.4g}"
        )


def cmd_gate(a):
    from .experiment import run_config

    R = run_config(a.config)
    if a.update:
        base = {n: {m: e["metrics"][m]["mean"] for m in a.metrics} for n, e in R["experiments"].items()}
        with open(a.baseline, "w") as f:
            json.dump(base, f, indent=2)
        print(f"baseline updated -> {a.baseline}")
        return
    with open(a.baseline) as f:
        base = json.load(f)
    failed = []
    for n, metrics in base.items():
        for m, ref in metrics.items():
            got = R["experiments"][n]["metrics"][m]["mean"]
            ok = got >= ref - a.tolerance
            print(
                f"{'PASS' if ok else 'FAIL'}  {n:20s} {m:12s} {got:.4f} (baseline {ref:.4f}, tolerance {a.tolerance})"
            )
            if not ok:
                failed.append((n, m))
    if failed:
        print(f"\n{len(failed)} metric(s) regressed beyond tolerance")
        sys.exit(1)
    print("\nno regressions")


def cmd_generate(a):
    import numpy as np

    from .generation import get_provider
    from .pipeline import Pipeline

    pipe = Pipeline("dev", with_reranker=a.system == "bm25+rerank")
    qs = pipe.ds.subset(a.n, seed=a.seed).queries
    prov = get_provider(a.provider, a.model)
    rows = []
    for i, q in enumerate(qs, 1):
        r = pipe.ask(q.text, prov, a.k, a.system, gold_answers=q.answers)
        hit = any(h["chunk_id"] == q.gold_pid for h in r["contexts"])
        rows.append({**r["scores"], "retrieval_hit": float(hit), "llm_ms": r["llm_ms"]})
        if i % 50 == 0:
            print(f"{i}/{len(qs)}")
    keys = ["em", "f1", "grounded", "abstained", "retrieval_hit"]
    summ = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    hit = [r for r in rows if r["retrieval_hit"]]
    miss = [r for r in rows if not r["retrieval_hit"]]
    summ["f1_when_retrieved"] = round(float(np.mean([r["f1"] for r in hit])), 4) if hit else None
    summ["f1_when_missed"] = round(float(np.mean([r["f1"] for r in miss])), 4) if miss else None
    summ["abstain_when_missed"] = round(float(np.mean([r["abstained"] for r in miss])), 4) if miss else None
    out = {
        "provider": prov.name,
        "model": getattr(prov, "model", None),
        "system": a.system,
        "k": a.k,
        "questions": len(rows),
        "summary": summ,
    }
    path = os.path.join(RESULTS, f"generation_{prov.name}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


def cmd_export_site(a):
    from .data import load_squad
    from .text import STOP

    os.makedirs(SITE_DATA, exist_ok=True)
    for name in ("experiments.json", "analysis.json"):
        with open(os.path.join(RESULTS, name)) as f, open(os.path.join(SITE_DATA, name), "w") as g:
            g.write(f.read())
    for name in os.listdir(RESULTS):
        if name.startswith("generation_"):
            with open(os.path.join(RESULTS, name)) as f, open(os.path.join(SITE_DATA, name), "w") as g:
                g.write(f.read())
    ds = load_squad("dev")
    corpus = [[p.title, p.text] for p in ds.passages]
    sample = random.Random(1).sample(ds.queries, 400)
    questions = [[q.text, q.gold_pid, sorted(set(q.answers))[:2]] for q in sample]
    with open(os.path.join(SITE_DATA, "corpus.json"), "w") as f:
        json.dump(
            {
                "license": "SQuAD v1.1, CC BY-SA 4.0 (Rajpurkar et al., 2016)",
                "stopwords": sorted(STOP),
                "passages": corpus,
                "questions": questions,
            },
            f,
            separators=(",", ":"),
        )
    print(f"exported to {SITE_DATA}")


def cmd_serve(a):
    import uvicorn

    uvicorn.run("rageval.api:app", host=a.host, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rageval")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("download")
    s.add_argument("splits", nargs="*", default=["dev", "train"])
    s.set_defaults(fn=cmd_download)
    s = sub.add_parser("run")
    s.add_argument("config")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("analyze")
    s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("report")
    s.set_defaults(fn=cmd_report)
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("gate")
    s.add_argument("config")
    s.add_argument("--baseline", default="eval/baseline.json")
    s.add_argument("--tolerance", type=float, default=0.01)
    s.add_argument("--metrics", nargs="*", default=["mrr@10", "success@1", "success@5"])
    s.add_argument("--update", action="store_true")
    s.set_defaults(fn=cmd_gate)
    s = sub.add_parser("generate")
    s.add_argument("--provider", default="openai")
    s.add_argument("--model")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--system", default="bm25+rerank")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_generate)
    s = sub.add_parser("export-site")
    s.set_defaults(fn=cmd_export_site)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
