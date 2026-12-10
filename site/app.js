// RAG Eval Platform dashboard. Plain JS, no dependencies; all data comes from ./data/*.json,
// which is exported by `python -m rageval export-site` from the benchmark results.
"use strict";

const $ = (s) => document.querySelector(s);
const fmt = (x, d = 1) => (100 * x).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const tip = document.createElement("div");
tip.className = "tip"; tip.hidden = true; document.body.appendChild(tip);
const showTip = (e, html) => { tip.innerHTML = html; tip.hidden = false; tip.style.left = e.clientX + 14 + "px"; tip.style.top = e.clientY + 14 + "px"; };
const hideTip = () => { tip.hidden = true; };

const BEST = "bm25-ltr-rerank", BASE = "bm25-default", TUNED = "bm25-tuned";

Promise.all(["experiments", "analysis", "corpus"].map((n) => fetch(`data/${n}.json`).then((r) => r.json())))
  .then(([E, A, C]) => { kpis(E, A); chart(E); board(E); slices(A); callouts(E, A); failures(A); demo(C); meta(E); })
  .catch((err) => { document.querySelector("main").insertAdjacentHTML("afterbegin", `<p class="neg">Could not load data: ${esc(err)}</p>`); });

function kpis(E, A) {
  const best = E.experiments[BEST], base = E.experiments[BASE];
  const cmp = E.vs_baseline[BEST]["mrr@10"];
  const missBase = 1 - base.metrics["success@1"].mean, missBest = 1 - best.metrics["success@1"].mean;
  $("#nq").textContent = E.meta.dataset.queries.toLocaleString();
  $("#np").textContent = E.meta.dataset.passages.toLocaleString();
  const k = [
    [fmt(best.metrics["mrr@10"].mean), "MRR@10, best system (BM25 + LambdaMART)"],
    [`+${(cmp.diff * 100).toFixed(1)} pts`, `MRR vs default BM25 (p < 0.001, n = ${E.meta.dataset.queries.toLocaleString()})`],
    [`−${fmt((missBase - missBest) / missBase, 0)}%`, "fewer questions where the top-1 passage is wrong"],
    [`${fmt(best.metrics["answer_recall@5"].mean)}%`, "of questions have the answer in the top 5"],
  ];
  $("#kpis").innerHTML = k.map(([v, l]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
}

function chart(E) {
  const rows = Object.entries(E.experiments).sort((a, b) => b[1].metrics["mrr@10"].mean - a[1].metrics["mrr@10"].mean);
  const W = 900, rowH = 28, top = 10, left = 190, right = 70, H = top + rows.length * rowH + 30;
  const lo = 0.6, hi = 0.9, x = (v) => left + ((v - lo) / (hi - lo)) * (W - left - right);
  let s = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let t = lo; t <= hi + 1e-9; t += 0.05) {
    s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 24}"/><text x="${x(t)}" y="${H - 8}" text-anchor="middle">${fmt(t, 0)}</text>`;
  }
  rows.forEach(([n, e], i) => {
    const m = e.metrics["mrr@10"], y = top + i * rowH + rowH / 2;
    const cls = n === BEST ? "best" : n === BASE ? "base" : "";
    s += `<text class="lab" x="${left - 10}" y="${y + 4}" text-anchor="end">${esc(n)}</text>`;
    s += `<line class="ci" x1="${x(m.ci95[0])}" x2="${x(m.ci95[1])}" y1="${y}" y2="${y}"/>`;
    s += `<circle class="bar ${cls}" cx="${x(m.mean)}" cy="${y}" r="6" stroke="var(--surface)" stroke-width="2"/>`;
    s += `<text x="${x(m.ci95[1]) + 8}" y="${y + 4}">${fmt(m.mean)}</text>`;
    s += `<rect class="hit" data-n="${esc(n)}" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}"/>`;
  });
  s += "</svg>";
  $("#chart").innerHTML = s;
  $("#chart").querySelectorAll(".hit").forEach((r) => {
    const e = E.experiments[r.dataset.n], m = e.metrics["mrr@10"];
    r.addEventListener("mousemove", (ev) => showTip(ev, `<b>${esc(r.dataset.n)}</b><br>MRR@10 ${fmt(m.mean)} (95% CI ${fmt(m.ci95[0])}–${fmt(m.ci95[1])})<br>${esc(e.description)}`));
    r.addEventListener("mouseleave", hideTip);
  });
}

function board(E) {
  const cols = [
    ["system", "System", (n) => n],
    ["mrr", "MRR@10", (n, e) => e.metrics["mrr@10"].mean],
    ["s1", "Success@1", (n, e) => e.metrics["success@1"].mean],
    ["s5", "Success@5", (n, e) => e.metrics["success@5"].mean],
    ["s20", "Success@20", (n, e) => e.metrics["success@20"].mean],
    ["ar5", "Answer recall@5", (n, e) => e.metrics["answer_recall@5"].mean],
    ["d", "Δ MRR", (n) => (E.vs_baseline[n] ? E.vs_baseline[n]["mrr@10"].diff : 0)],
    ["p", "p", (n) => (E.vs_baseline[n] ? E.vs_baseline[n]["mrr@10"].p_value : 1)],
    ["lat", "p50 latency", (n, e) => e.latency.p50_ms],
  ];
  let sortKey = 1, dir = -1;
  const rows = Object.entries(E.experiments);
  const render = () => {
    const sorted = [...rows].sort((a, b) => dir * (cols[sortKey][2](...a) > cols[sortKey][2](...b) ? 1 : -1));
    $("#board thead").innerHTML = "<tr>" + cols.map((c, i) => `<th data-i="${i}">${c[1]}${i === sortKey ? (dir < 0 ? " ↓" : " ↑") : ""}</th>`).join("") + "</tr>";
    $("#board tbody").innerHTML = sorted.map(([n, e]) => {
      const c = E.vs_baseline[n]?.["mrr@10"];
      const d = c ? `<span class="${c.diff > 0 ? "pos" : "neg"}">${c.diff > 0 ? "+" : ""}${(c.diff * 100).toFixed(2)}</span>` : "baseline";
      const p = c ? (c.p_value < 0.001 ? "&lt;0.001" : c.p_value.toFixed(3)) : "—";
      return `<tr><td><b>${esc(n)}</b><span class="desc">${esc(e.description)}</span></td>` +
        ["mrr@10", "success@1", "success@5", "success@20", "answer_recall@5"].map((m) => `<td>${fmt(e.metrics[m].mean)}</td>`).join("") +
        `<td>${d}</td><td>${p}</td><td>${e.latency.p50_ms.toFixed(2)} ms</td></tr>`;
    }).join("");
    $("#board thead").querySelectorAll("th").forEach((th) => th.addEventListener("click", () => {
      const i = +th.dataset.i; dir = i === sortKey ? -dir : (i === 0 ? 1 : -1); sortKey = i; render();
    }));
  };
  render();
}

function slices(A) {
  const systems = Object.keys(Object.values(A.by_overlap)[0]).filter((k) => k !== "queries");
  let h = "<thead><tr><th>Word overlap</th><th>Questions</th>" + systems.map((s) => `<th>${esc(s)}</th>`).join("") + "</tr></thead><tbody>";
  for (const [b, row] of Object.entries(A.by_overlap)) {
    h += `<tr><td>${esc(b)}</td><td>${row.queries.toLocaleString()}</td>` +
      systems.map((s) => `<td class="heat" style="background:rgba(37,125,224,${(row[s] * 0.45).toFixed(2)})">${fmt(row[s])}</td>`).join("") + "</tr>";
  }
  $("#overlap").innerHTML = h + "</tbody>";
}

function callouts(E, A) {
  const m = (n, k = "mrr@10") => E.experiments[n].metrics[k].mean;
  const f = A.failure_stats;
  const items = [
    ["Hybrid isn't free", `Fusing BM25 with a weak dense retriever <em>lowered</em> MRR from ${fmt(m(TUNED))} to ${fmt(m("hybrid-rrf"))}. Even with the dense side down-weighted to 0.3 it scored ${fmt(m("hybrid-rrf-weighted"))}. Fusion only helps when both retrievers are good.`],
    ["Most misses are near-misses", `${fmt(f.top1_from_same_article / f.top1_failures, 0)}% of the best system's top-1 failures picked a different passage from the <em>right article</em>. That's the gap a stronger reranker should target.`],
    ["The reranker isn't free either", `Against tuned BM25 it fixed ${f.rerank_fixed} questions but broke ${f.rerank_broke}, a net gain of ${f.rerank_fixed - f.rerank_broke}. Latency rises from ${E.experiments[TUNED].latency.p50_ms.toFixed(2)} ms to ${E.experiments[BEST].latency.p50_ms.toFixed(1)} ms per query.`],
  ];
  $("#callouts").innerHTML = items.map(([t, b]) => `<div class="callout"><b>${t}</b>${b}</div>`).join("");
}

function failures(A) {
  const types = [...new Set(A.failures.map((f) => f.type))].sort();
  $("#ftype").innerHTML += types.map((t) => `<option>${esc(t)}</option>`).join("");
  const render = () => {
    const t = $("#ftype").value;
    const list = A.failures.filter((f) => !t || f.type === t);
    $("#fcount").textContent = `${list.length} sampled failures`;
    $("#flist").innerHTML = list.slice(0, 40).map((f) => `
      <div class="fcard"><div class="q">${esc(f.question)}</div>
        <div class="meta">answer: ${esc(f.answers.join(" / "))} · type: ${esc(f.type)} · word overlap ${fmt(f.overlap, 0)}% · gold passage ranked #${f.gold_rank > 100 ? "100+" : f.gold_rank}</div>
        <div class="cols"><div class="col g"><h4>Gold · ${esc(f.gold.title)}</h4>${esc(f.gold.text)}</div>
        <div class="col w"><h4>Ranked #1 · ${esc(f.top1.title)}</h4>${esc(f.top1.text)}</div></div></div>`).join("");
  };
  $("#ftype").addEventListener("change", render);
  render();
}

// ---------------- in-browser BM25: a line-for-line port of rageval.text + rageval.retrievers.BM25
function demo(C) {
  const STOP = new Set(C.stopwords.concat(["s", "did", "does", "doing"]));
  const SUF = [["ies", "y"], ["sses", "ss"], ["ing", ""], ["ed", ""], ["es", "e"], ["s", ""]];
  const stem = (w) => {
    if (w.length <= 3 || /^\d+$/.test(w)) return w;
    for (const [s, r] of SUF) {
      if (w.endsWith(s) && w.length - s.length >= 3) {
        if (s === "s" && (w.endsWith("ss") || w.endsWith("us") || w.endsWith("is"))) return w;
        return w.slice(0, -s.length) + r;
      }
    }
    return w;
  };
  const fold = (t) => t.normalize("NFKD").replace(/\p{M}/gu, "");
  const tokenize = (t) => (fold(t).match(/[A-Za-z0-9]+(?:'[a-z]+)?/g) || []).map((x) => x.toLowerCase()).filter((x) => !STOP.has(x)).map(stem);

  const k1 = 0.6, b = 0.6, P = C.passages, N = P.length;
  const docs = P.map(([title, text]) => tokenize(`${title}. ${text}`));
  const avgdl = docs.reduce((a, d) => a + d.length, 0) / N;
  const index = new Map();
  docs.forEach((toks, i) => {
    const tf = new Map();
    toks.forEach((w) => tf.set(w, (tf.get(w) || 0) + 1));
    const norm = k1 * (1 - b + (b * toks.length) / avgdl);
    tf.forEach((c, w) => { if (!index.has(w)) index.set(w, []); index.get(w).push([i, (c * (k1 + 1)) / (c + norm)]); });
  });
  const idf = (w) => { const df = index.get(w).length; return Math.log1p((N - df + 0.5) / (df + 0.5)); };

  const search = (q, k = 5) => {
    const scores = new Float32Array(N), qt = tokenize(q);
    qt.forEach((w) => { if (index.has(w)) { const f = idf(w); for (const [d, wt] of index.get(w)) scores[d] += f * wt; } });
    const order = [...scores.keys()].filter((i) => scores[i] > 0).sort((a, c) => scores[c] - scores[a]);
    return { qt: new Set(qt), order, scores };
  };
  const highlight = (text, qt) => esc(text).replace(/[A-Za-zÀ-ÿ0-9]+/g, (w) => (qt.has(stem(fold(w).toLowerCase())) && !STOP.has(w.toLowerCase()) ? `<mark>${w}</mark>` : w));

  let gold = null;
  const run = (q) => {
    const t = performance.now();
    const { qt, order, scores } = search(q);
    const ms = performance.now() - t;
    const top = order.slice(0, 5);
    $("#hits").innerHTML = top.length ? top.map((i, r) => `<li class="${gold && i === gold.pid ? "is-gold" : ""}">
      <div class="hit-h"><strong>#${r + 1} · ${esc(P[i][0])}</strong><span>${gold && i === gold.pid ? '<span class="badge">gold passage</span> ' : ""}BM25 ${scores[i].toFixed(2)}</span></div>
      <p>${highlight(P[i][1], qt)}</p></li>`).join("") : "<li>No passage shares a content word with that query.</li>";
    if (gold) {
      const rank = order.indexOf(gold.pid) + 1;
      $("#gold").hidden = false;
      $("#gold").innerHTML = `SQuAD question · gold answer: <b>${esc(gold.answers.join(" / "))}</b> · gold passage ranked <b>#${rank || "not retrieved"}</b> of ${N.toLocaleString()} · searched in ${ms.toFixed(1)} ms`;
    } else {
      $("#gold").hidden = false;
      $("#gold").innerHTML = `Searched ${N.toLocaleString()} passages in ${ms.toFixed(1)} ms.`;
    }
  };
  $("#searchForm").addEventListener("submit", (e) => { e.preventDefault(); gold = null; if ($("#q").value.trim()) run($("#q").value); });
  $("#rand").addEventListener("click", () => {
    const [q, pid, answers] = C.questions[Math.floor(Math.random() * C.questions.length)];
    gold = { pid, answers }; $("#q").value = q; run(q);
  });
}

function meta(E) {
  const m = E.meta;
  $("#meta").textContent = `Results generated ${m.date} · config ${m.config} (sha ${m.config_sha}) · rageval ${m.version} · Python ${m.python}. ` +
    (E.reranker ? `Reranker: ${E.reranker.name}, trained on ${E.reranker.train_queries.toLocaleString()} train questions in ${E.reranker.train_seconds}s.` : "");
}
