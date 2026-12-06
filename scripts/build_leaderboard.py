"""Regenerate the README leaderboard tables from results/*.json.

Rewrites everything between <!-- LEADERBOARD:START --> and <!-- LEADERBOARD:END -->.
Usage: python scripts/build_leaderboard.py [--check]   (--check: exit 1 if README is stale)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
README = ROOT / "README.md"
START, END = "<!-- LEADERBOARD:START -->", "<!-- LEADERBOARD:END -->"

PIPELINE_ORDER = ["bm25", "dense", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank_minilm", "hybrid_rerank_bge"]
LABELS = {
    "bm25": "BM25",
    "dense": "Dense (bge-small, FAISS)",
    "hybrid_rrf": "Hybrid (RRF)",
    "hybrid_weighted": "Hybrid (weighted 0.3/0.7)",
    "hybrid_rerank_minilm": "Hybrid + MiniLM-L6 rerank",
    "hybrid_rerank_bge": "Hybrid + bge-reranker-base",
}
DATASETS = [("scifact", "SciFact"), ("fiqa", "FiQA-2018")]


def _order(name: str) -> int:
    return PIPELINE_ORDER.index(name) if name in PIPELINE_ORDER else len(PIPELINE_ORDER)


def _load(pattern: str) -> list[dict]:
    out = []
    for p in sorted(RESULTS.glob(pattern)):
        if p.name.endswith((".per_query.json", ".records.jsonl")) or p.name.startswith("judge_"):
            continue
        out.append(json.loads(p.read_text()))
    return sorted(out, key=lambda r: _order(r["pipeline"]))


def _f(x, nd=3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _ci(d: dict, nd=3, pct=False) -> str:
    m, (lo, hi) = d["mean"], d["ci95"]
    if m is None or math.isnan(m):
        return "–"
    if pct:
        return f"{100 * m:.0f}% <sub>[{100 * lo:.0f}, {100 * hi:.0f}]</sub>"
    return f"{m:.{nd}f} <sub>[{lo:.{nd}f}, {hi:.{nd}f}]</sub>"


def _bold_best(rows: list[list[str]], col: int, values: list[float], higher=True) -> None:
    valid = [v for v in values if v is not None]
    if not valid:
        return
    best = max(valid) if higher else min(valid)
    for r, v in zip(rows, values):
        if v == best:
            r[col] = f"**{r[col]}**"


def retrieval_tables() -> str:
    parts = []
    for key, title in DATASETS:
        res = _load(f"{key}__*.json")
        if not res:
            continue
        r0 = res[0]
        parts.append(f"#### {title} — {r0['n_docs']:,} docs, {r0['n_queries']} queries\n")
        parts.append("| Pipeline | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 ms | p95 ms |")
        parts.append("|---|---|---|---|---|---|---|")
        rows, nd = [], []
        for r in res:
            m, lat = r["metrics"], r["latency"]
            rows.append([LABELS.get(r["pipeline"], r["pipeline"]), _f(m["ndcg@10"]), _f(m["recall@10"]),
                         _f(m["mrr@10"]), _f(m["recall@100"]), _f(lat["p50_ms"], 1), _f(lat["p95_ms"], 1)])
            nd.append(m["ndcg@10"])
        _bold_best(rows, 1, nd)
        parts += ["| " + " | ".join(row) + " |" for row in rows]
        parts.append("")
    return "\n".join(parts)


def e2e_table() -> str:
    res = _load("hotpotqa__*.json")
    if not res:
        return ""
    k = res[0]["config"]["eval"]["context_k"]
    nj = res[0]["config"]["eval"]["judge_subset"]
    lines = [
        f"#### HotpotQA (distractor dev) — {res[0]['n_questions']} questions, pooled corpus, top-{k} passages to the generator\n",
        "Brackets are 95% bootstrap CIs.\n",
        f"| Pipeline | EM | F1 | Context recall@{k} | All gold in context@{k} | Citation precision | Abstain | p50 / p95 e2e ms | prompt tok/q |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res:
        a, c, lat, tok = r["answers"], r["context"], r["latency_ms"], r["tokens_per_query"]
        lines.append(
            f"| {LABELS.get(r['pipeline'], r['pipeline'])} | {_ci(a['em'])} | {_ci(a['f1'])} | "
            f"{_ci(c[f'context_recall@{k}'])} | {_ci(c[f'all_gold_in_context@{k}'])} | "
            f"{_ci(a['citation_precision'])} | {100 * a['abstention_rate']:.0f}% | "
            f"{lat['e2e_p50']:.0f} / {lat['e2e_p95']:.0f} | {tok['prompt']:.0f} |"
        )
    lines += [
        "",
        (f"**LLM-judged** (the same random {nj}-question subset for every pipeline, minus each pipeline's abstentions; "
         f"judge: `{res[0]['judged']['judge_model']}`)\n"),
        "| Pipeline | n judged | RAGAS faithfulness | Hallucination rate (RAGAS) | Hallucination rate (Phoenix) | Judge agreement (κ) | Judge errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res:
        j = r["judged"]
        kappa = "–" if j["judge_kappa"] is None else f"{j['judge_kappa']:.2f}"
        agree = "–" if j["judge_agreement"] is None else f"{100 * j['judge_agreement']:.0f}%"
        lines.append(
            f"| {LABELS.get(r['pipeline'], r['pipeline'])} | {j['n_judged']} | {_ci(j['ragas_faithfulness'], 2)} | "
            f"{_ci(j['ragas_hallucination_rate'], pct=True)} | {_ci(j['phoenix_hallucination_rate'], pct=True)} | "
            f"{agree} ({kappa}) | {j['ragas_errors']} / {j['phoenix_errors']} |"
        )
    return "\n".join(lines) + "\n"


def calibration_table() -> str:
    p = RESULTS / "judge_calibration.json"
    if not p.exists():
        return ""
    c = json.loads(p.read_text())
    lines = [
        f"#### Judge calibration — {c['n_items']} labelled items (half known-faithful, half known-hallucinated), judge `{c['judge_model']}`\n",
        "| Judge | Accuracy | Precision (hallucinated) | Recall (hallucinated) | Failed calls |",
        "|---|---|---|---|---|",
    ]
    for name, label in [("ragas", "RAGAS faithfulness < 0.5"), ("phoenix", "Phoenix faithfulness")]:
        r = c[name]
        lines.append(f"| {label} | {_f(r['accuracy'], 2)} | {_f(r['precision_hallucinated'], 2)} | "
                     f"{_f(r['recall_hallucinated'], 2)} | {r['n_failed']} |")
    return "\n".join(lines) + "\n"


def build() -> str:
    body = ["### Retrieval (BEIR)\n",
            "Latency: single-query calls, k=100, Apple M4 (16 GB), models on MPS. Best nDCG@10 in bold.\n",
            retrieval_tables(), "### End-to-end RAG\n", e2e_table(), calibration_table()]
    return "\n".join(x for x in body if x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = README.read_text()
    if START not in text or END not in text:
        sys.exit(f"README is missing {START} / {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{build()}\n{END}{tail}"
    if args.check:
        if new != text:
            sys.exit("README leaderboard is stale: run `make leaderboard`")
        print("README leaderboard is up to date")
        return
    README.write_text(new)
    print("README leaderboard regenerated")


if __name__ == "__main__":
    main()
