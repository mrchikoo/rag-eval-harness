"""Build a retrieval pipeline (first stage + optional reranker) from a YAML config.

A RetrievalPipeline satisfies the Retriever protocol, so evaluation code doesn't care
whether it's talking to plain BM25 or hybrid + rerank.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from rag_eval.data import Document
from rag_eval.retrievers import build_retriever
from rag_eval.retrievers.base import Results, Retriever


class RetrievalPipeline:
    def __init__(self, name: str, first_stage: Retriever, reranker=None, candidates: int = 100):
        self.name = name
        self.first_stage = first_stage
        self.reranker = reranker
        self.candidates = candidates

    def index(self, corpus: dict[str, Document]) -> None:
        self.first_stage.index(corpus)
        if self.reranker is not None:
            self.reranker.set_corpus(corpus)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self.reranker is None:
            return self.first_stage.search(query, k)
        cands = self.first_stage.search(query, max(k, self.candidates))
        return self.reranker.rerank(query, cands, k)

    def search_batch(self, queries: dict[str, str], k: int) -> Results:
        if self.reranker is None:
            return self.first_stage.search_batch(queries, k)
        cands = self.first_stage.search_batch(queries, max(k, self.candidates))
        return {q: self.reranker.rerank(queries[q], cands.get(q, []), k) for q in queries}


def build_pipeline(cfg: dict) -> RetrievalPipeline:
    first = build_retriever(cfg["retriever"])
    reranker = None
    if cfg.get("reranker"):
        from rag_eval.rerankers.cross_encoder import CrossEncoderReranker

        reranker = CrossEncoderReranker(**cfg["reranker"])
    return RetrievalPipeline(
        cfg["name"], first, reranker, candidates=cfg.get("candidates", 100)
    )


def load_pipeline_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())
