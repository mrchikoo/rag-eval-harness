"""CI regression gate: evaluate BM25, dense and hybrid on the first 50 SciFact queries
(full corpus) and fail if nDCG@10 drops more than TOLERANCE below the committed baseline.

Update the baseline deliberately with:  python scripts/smoke_eval.py --update
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from rag_eval.data import load_beir
from rag_eval.eval.retrieval import evaluate_retrieval
from rag_eval.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "configs" / "smoke_baseline.json"
PIPELINES = ["bm25", "dense", "hybrid_rrf"]
N_QUERIES = 50
TOLERANCE = 0.02  # absolute nDCG@10 (CPU vs MPS numerics differ slightly)


def run() -> dict[str, float]:
    ds = load_beir("scifact", "test", ROOT / "data")
    qids = sorted(ds.queries)[:N_QUERIES]
    queries = {q: ds.queries[q] for q in qids}
    qrels = {q: ds.qrels[q] for q in qids}
    scores = {}
    for name in PIPELINES:
        cfg = yaml.safe_load((ROOT / "configs" / "pipelines" / f"{name}.yaml").read_text())
        p = build_pipeline(cfg)
        p.index(ds.corpus)
        m, _ = evaluate_retrieval(p.search_batch(queries, 100), qrels, [10])
        scores[name] = round(m["ndcg@10"], 4)
        print(f"{name:12s} nDCG@10 = {scores[name]:.4f}")
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    scores = run()
    if args.update:
        BASELINE.write_text(json.dumps(scores, indent=2) + "\n")
        print(f"baseline written to {BASELINE}")
        return
    base = json.loads(BASELINE.read_text())
    failed = [n for n in PIPELINES if scores[n] < base[n] - TOLERANCE]
    for n in PIPELINES:
        print(f"{n:12s} {scores[n]:.4f} vs baseline {base[n]:.4f} ({scores[n] - base[n]:+.4f})")
    if failed:
        sys.exit(f"nDCG@10 regression > {TOLERANCE} in: {', '.join(failed)}")
    print("smoke eval OK")


if __name__ == "__main__":
    main()
