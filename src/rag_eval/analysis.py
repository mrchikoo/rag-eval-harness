"""Error analysis over committed results. Used by notebooks/error_analysis.ipynb and the README findings.

Run: python -m rag_eval.analysis   → writes results/analysis.md
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from rag_eval.eval.stats import paired_bootstrap_delta

RESULTS = Path("results")


def load_per_query(dataset: str, pipeline: str, results_dir: Path = RESULTS) -> dict[str, dict]:
    return json.loads((results_dir / f"{dataset}__{pipeline}.per_query.json").read_text())


def load_records(pipeline: str, results_dir: Path = RESULTS) -> list[dict]:
    p = results_dir / f"hotpotqa__{pipeline}.records.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def paired_comparison(dataset: str, a: str, b: str, metric: str = "ndcg@10",
                      results_dir: Path = RESULTS) -> dict:
    """b vs a on the same queries: mean delta, 95% CI, wins/ties/losses."""
    pa, pb = load_per_query(dataset, a, results_dir), load_per_query(dataset, b, results_dir)
    qids = sorted(set(pa) & set(pb))
    xa = [pa[q][metric] for q in qids]
    xb = [pb[q][metric] for q in qids]
    d, lo, hi, p_le0 = paired_bootstrap_delta(xa, xb)
    eps = 1e-9
    return {
        "dataset": dataset, "a": a, "b": b, "metric": metric, "n": len(qids),
        "delta": d, "ci95": (lo, hi), "p_b_not_better": p_le0,
        "wins": sum(y > x + eps for x, y in zip(xa, xb)),
        "ties": sum(abs(y - x) <= eps for x, y in zip(xa, xb)),
        "losses": sum(y < x - eps for x, y in zip(xa, xb)),
    }


def complementarity(dataset: str, a: str = "bm25", b: str = "dense", k: int = 10,
                    results_dir: Path = RESULTS) -> dict:
    """How often does only one retriever find any relevant doc in its top-k? (the case for hybrid)"""
    pa, pb = load_per_query(dataset, a, results_dir), load_per_query(dataset, b, results_dir)
    key = f"recall@{k}"
    c = Counter()
    for q in pa:
        ha, hb = pa[q][key] > 0, pb[q][key] > 0
        c["both" if ha and hb else a + "_only" if ha else b + "_only" if hb else "neither"] += 1
    return dict(c)


def failure_taxonomy(records: list[dict], k: int = 5) -> dict[str, float]:
    """Why was each HotpotQA answer wrong? Retrieval miss vs reasoning miss vs abstention."""
    c = Counter()
    for r in records:
        all_gold = set(r["gold_titles"]) <= set(r["context_ids"][:k])
        correct = r["f1"] >= 0.5
        if correct:
            c["correct"] += 1
        elif r["abstained"]:
            c["abstained (gold in context)" if all_gold else "abstained (retrieval miss)"] += 1
        elif all_gold:
            c["wrong, all gold in context (reader error)"] += 1
        else:
            c["wrong, gold missing (retrieval error)"] += 1
    n = len(records)
    return {key: round(v / n, 4) for key, v in sorted(c.items())}


def em_by(records: list[dict], field: str) -> dict[str, tuple[float, int]]:
    groups: dict[str, list[float]] = {}
    for r in records:
        groups.setdefault(r[field], []).append(r["em"])
    return {g: (round(float(np.mean(v)), 4), len(v)) for g, v in sorted(groups.items())}


def em_given_context(records: list[dict], k: int = 5) -> dict[str, tuple[float, int]]:
    """EM conditioned on whether retrieval put both gold paragraphs in the context."""
    yes = [r["em"] for r in records if set(r["gold_titles"]) <= set(r["context_ids"][:k])]
    no = [r["em"] for r in records if not set(r["gold_titles"]) <= set(r["context_ids"][:k])]
    return {"all gold in context": (round(float(np.mean(yes)), 4) if yes else None, len(yes)),
            "gold missing": (round(float(np.mean(no)), 4) if no else None, len(no))}


def judge_disagreements(records: list[dict], limit: int = 5) -> list[dict]:
    out = []
    for r in records:
        j = r.get("judge")
        if not j or j["ragas_hallucination"] is None or j["phoenix_hallucination"] is None:
            continue
        if j["ragas_hallucination"] != j["phoenix_hallucination"]:
            out.append({"question": r["question"], "answer": r["answer"], "gold": r["gold_answer"],
                        "ragas_faithfulness": j["ragas_faithfulness"], "phoenix": j["phoenix_label"],
                        "phoenix_explanation": (j["phoenix_explanation"] or "")[:200]})
    return out[:limit]


def judge_vs_correctness(records: list[dict]) -> dict:
    """Do judges flag wrong answers more often than right ones? (hallucination ≠ incorrectness)"""
    out = {}
    for name in ("ragas_hallucination", "phoenix_hallucination"):
        right = [r["judge"][name] for r in records if r.get("judge") and r["judge"][name] is not None and r["em"] == 1]
        wrong = [r["judge"][name] for r in records if r.get("judge") and r["judge"][name] is not None and r["em"] == 0]
        out[name] = {"flag_rate_when_correct": round(float(np.mean(right)), 4) if right else None, "n_correct": len(right),
                     "flag_rate_when_wrong": round(float(np.mean(wrong)), 4) if wrong else None, "n_wrong": len(wrong)}
    return out


def main() -> None:
    lines = ["# Error analysis (generated by `python -m rag_eval.analysis`)\n"]
    for ds in ("scifact", "fiqa"):
        if not (RESULTS / f"{ds}__bm25.per_query.json").exists():
            continue
        lines.append(f"## {ds}\n")
        lines.append(f"Complementarity (any relevant doc in top-10): `{complementarity(ds)}`\n")
        lines.append("| Comparison | Δ nDCG@10 | 95% CI | wins / ties / losses | P(not better) |")
        lines.append("|---|---|---|---|---|")
        for a, b in [("bm25", "dense"), ("dense", "hybrid_rrf"), ("hybrid_rrf", "hybrid_weighted"),
                     ("hybrid_rrf", "hybrid_rerank_minilm"), ("hybrid_rrf", "hybrid_rerank_bge")]:
            if not (RESULTS / f"{ds}__{b}.per_query.json").exists():
                continue
            c = paired_comparison(ds, a, b)
            lines.append(f"| {b} vs {a} | {c['delta']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | "
                         f"{c['wins']} / {c['ties']} / {c['losses']} | {c['p_b_not_better']:.3f} |")
        lines.append("")
    pipes = [p.name.split("__")[1].removesuffix(".records.jsonl")
             for p in sorted(RESULTS.glob("hotpotqa__*.records.jsonl"))]
    if pipes:
        lines.append("## HotpotQA\n")
        for p in pipes:
            recs = load_records(p)
            lines.append(f"### {p}\n")
            lines.append(f"- failure taxonomy: `{failure_taxonomy(recs)}`")
            lines.append(f"- EM by type: `{em_by(recs, 'type')}`")
            lines.append(f"- EM given context: `{em_given_context(recs)}`")
            lines.append(f"- judge flag rate vs correctness: `{judge_vs_correctness(recs)}`\n")
        if len(pipes) > 1:
            base = load_records(pipes[0])
            lines.append("Paired EM deltas vs " + pipes[0] + ":\n")
            for p in pipes[1:]:
                other = {r["qid"]: r for r in load_records(p)}
                pairs = [(r["em"], other[r["qid"]]["em"]) for r in base if r["qid"] in other]
                d, lo, hi, pl = paired_bootstrap_delta([a for a, _ in pairs], [b for _, b in pairs])
                lines.append(f"- {p}: ΔEM {d:+.4f} [{lo:+.4f}, {hi:+.4f}], P(not better)={pl:.3f}")
            lines.append("")
        recs = load_records(pipes[-1])
        lines.append(f"### Judge disagreements ({pipes[-1]})\n")
        for d in judge_disagreements(recs):
            lines.append(f"- **Q:** {d['question']}  \n  **A:** {d['answer']} (gold: {d['gold']}) — "
                         f"RAGAS={d['ragas_faithfulness']}, Phoenix={d['phoenix']}: {d['phoenix_explanation']}")
    out = RESULTS / "analysis.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
