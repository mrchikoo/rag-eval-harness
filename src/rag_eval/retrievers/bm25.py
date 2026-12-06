"""Sparse lexical retrieval via bm25s (fast numpy/scipy BM25)."""

from __future__ import annotations

import bm25s
import Stemmer

from rag_eval.data import Document
from rag_eval.retrievers.base import Results


class BM25Retriever:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        method: str = "lucene",
        stemmer: str | None = "english",
        stopwords: str | None = "en",
        name: str = "bm25",
    ) -> None:
        self.name = name
        self.k1, self.b, self.method = k1, b, method
        self.stopwords = stopwords
        self.stemmer = Stemmer.Stemmer(stemmer) if stemmer else None
        self._model: bm25s.BM25 | None = None
        self._doc_ids: list[str] = []

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(
            texts, stopwords=self.stopwords, stemmer=self.stemmer, show_progress=False
        )

    def index(self, corpus: dict[str, Document]) -> None:
        self._doc_ids = list(corpus)
        tokens = self._tokenize([corpus[d].full_text for d in self._doc_ids])
        self._model = bm25s.BM25(k1=self.k1, b=self.b, method=self.method)
        self._model.index(tokens, show_progress=False)

    def _retrieve(self, texts: list[str], k: int) -> list[list[tuple[str, float]]]:
        if self._model is None:
            raise RuntimeError("Call index() before search()")
        k = min(k, len(self._doc_ids))
        idx, scores = self._model.retrieve(
            self._tokenize(texts), k=k, show_progress=False, n_threads=1
        )
        out = []
        for row_idx, row_scores in zip(idx, scores):
            # Drop zero-score hits: a query with no term overlap shouldn't "retrieve" anything.
            out.append(
                [(self._doc_ids[i], float(s)) for i, s in zip(row_idx, row_scores) if s > 0]
            )
        return out

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        return self._retrieve([query], k)[0]

    def search_batch(self, queries: dict[str, str], k: int) -> Results:
        qids = list(queries)
        ranked = self._retrieve([queries[q] for q in qids], k)
        return dict(zip(qids, ranked))


