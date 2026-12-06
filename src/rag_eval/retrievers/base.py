"""Retriever interface. A pipeline is just a composition of these."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rag_eval.data import Document

# qid -> ranked list of (doc_id, score), best first
Results = dict[str, list[tuple[str, float]]]


@runtime_checkable
class Retriever(Protocol):
    name: str

    def index(self, corpus: dict[str, Document]) -> None:
        """Build the index over the full corpus."""

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, score) for a single query, best first."""

    def search_batch(self, queries: dict[str, str], k: int) -> Results:
        """Top-k for many queries. Implementations may batch for throughput."""
