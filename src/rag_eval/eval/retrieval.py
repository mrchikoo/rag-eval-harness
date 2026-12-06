"""Retrieval metrics: Recall@k, Precision@k, nDCG@k, MRR@k.

Definitions follow trec_eval / pytrec_eval (which BEIR uses):
  * a document is relevant if its qrel score > 0
  * nDCG uses linear gain (rel) and log2(rank + 1) discount; IDCG from the ideal ordering
    of all judged-relevant docs for that query
  * every query in `qrels` is scored; a query with no retrieved results scores 0
  * the ranking is taken exactly as given (callers sort best-first)
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from rag_eval.retrievers.base import Results


def recall_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    relevant = {d for d, r in rel.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return sum(1 for d in ranked[:k] if rel.get(d, 0) > 0) / k


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if rel.get(d, 0) > 0)
    ideal = sorted((r for r in rel.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


METRICS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "ndcg": ndcg_at_k,
    "mrr": mrr_at_k,
}


def evaluate_retrieval(
    results: Results,
    qrels: dict[str, dict[str, int]],
    k_values: Iterable[int] = (1, 5, 10, 100),
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Return (mean metrics, per-query metrics). Keys look like 'ndcg@10'."""
    k_values = sorted(set(k_values))
    per_query: dict[str, dict[str, float]] = {}
    for qid, rel in qrels.items():
        ranked = [d for d, _ in results.get(qid, [])]
        per_query[qid] = {
            f"{name}@{k}": fn(ranked, rel, k) for name, fn in METRICS.items() for k in k_values
        }
    n = len(per_query)
    keys = next(iter(per_query.values())).keys() if per_query else []
    means = {key: sum(q[key] for q in per_query.values()) / n for key in keys}
    return means, per_query
