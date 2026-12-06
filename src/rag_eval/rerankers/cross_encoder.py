"""Second-stage reranking with a cross-encoder over the first-stage candidates."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from rag_eval.data import Document
from rag_eval.retrievers.dense_faiss import _default_device


class CrossEncoderReranker:
    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 100,
        batch_size: int = 64,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_name = model
        self.top_n = top_n
        self.batch_size = batch_size
        self.model = CrossEncoder(model, max_length=max_length, device=device or _default_device())
        self._corpus: dict[str, Document] = {}

    def set_corpus(self, corpus: dict[str, Document]) -> None:
        self._corpus = corpus

    def rerank(
        self, query: str, candidates: list[tuple[str, float]], k: int
    ) -> list[tuple[str, float]]:
        head = candidates[: self.top_n]
        if not head:
            return []
        pairs = [(query, self._corpus[d].full_text) for d, _ in head]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        reranked = sorted(
            ((d, float(s)) for (d, _), s in zip(head, scores)), key=lambda x: (-x[1], x[0])
        )
        # Anything beyond top_n keeps its first-stage order, below the reranked block.
        floor = reranked[-1][1] if reranked else 0.0
        tail = [(d, floor - 1 - i) for i, (d, _) in enumerate(candidates[self.top_n :])]
        return (reranked + tail)[:k]
