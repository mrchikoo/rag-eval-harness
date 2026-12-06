"""Hybrid retrieval: fuse rankings from several retrievers.

Fusion methods
  * rrf       Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d)). Scale-free, no tuning.
  * weighted  Convex combination of per-query min-max normalised scores:
              score(d) = sum_i w_i * norm_i(d); docs a retriever didn't return get 0 from it.
"""

from __future__ import annotations

from rag_eval.data import Document
from rag_eval.retrievers.base import Results, Retriever


def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def weighted_fuse(
    rankings: list[list[tuple[str, float]]], weights: list[float]
) -> list[tuple[str, float]]:
    if len(weights) != len(rankings):
        raise ValueError("need one weight per retriever")
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        if not ranking:
            continue
        vals = [s for _, s in ranking]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        for doc_id, s in ranking:
            norm = (s - lo) / span if span > 0 else 1.0
            scores[doc_id] = scores.get(doc_id, 0.0) + w * norm
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    def __init__(
        self,
        retrievers: list[Retriever],
        fusion: str = "rrf",
        rrf_k: int = 60,
        weights: list[float] | None = None,
        candidates: int = 100,
        name: str = "hybrid",
    ) -> None:
        if fusion not in ("rrf", "weighted"):
            raise ValueError(f"unknown fusion {fusion!r}")
        self.name = name
        self.retrievers = retrievers
        self.fusion, self.rrf_k = fusion, rrf_k
        self.weights = weights or [1.0 / len(retrievers)] * len(retrievers)
        self.candidates = candidates

    def index(self, corpus: dict[str, Document]) -> None:
        for r in self.retrievers:
            r.index(corpus)

    def _fuse(self, rankings: list[list[tuple[str, float]]], k: int) -> list[tuple[str, float]]:
        if self.fusion == "rrf":
            fused = rrf_fuse(rankings, self.rrf_k)
        else:
            fused = weighted_fuse(rankings, self.weights)
        return fused[:k]

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        n = max(k, self.candidates)
        return self._fuse([r.search(query, n) for r in self.retrievers], k)

    def search_batch(self, queries: dict[str, str], k: int) -> Results:
        n = max(k, self.candidates)
        per_retriever = [r.search_batch(queries, n) for r in self.retrievers]
        return {q: self._fuse([res.get(q, []) for res in per_retriever], k) for q in queries}
