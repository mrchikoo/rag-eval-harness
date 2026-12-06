"""Dense retrieval: sentence-transformers embeddings + exact FAISS inner-product search."""

from __future__ import annotations

import hashlib
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from rag_eval.data import Document
from rag_eval.retrievers.base import Results


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DenseFaissRetriever:
    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "",
        doc_prefix: str = "",
        batch_size: int = 64,
        max_seq_length: int = 512,
        normalize: bool = True,
        cache_dir: str | Path = ".cache/embeddings",
        device: str | None = None,
        name: str = "dense",
    ) -> None:
        self.name = name
        self.model_name = model
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.batch_size, self.normalize = batch_size, normalize
        self.max_seq_length = max_seq_length
        self.cache_dir = Path(cache_dir)
        self.device = device or _default_device()
        self.encoder = SentenceTransformer(model, device=self.device)
        self.encoder.max_seq_length = max_seq_length
        self._index: faiss.Index | None = None
        self._doc_ids: list[str] = []

    def _encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        emb = self.encoder.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.ascontiguousarray(emb, dtype=np.float32)

    def _cache_path(self, doc_ids: list[str], texts: list[str]) -> Path:
        """Key the cache on model + encoding settings + exact corpus content."""
        h = hashlib.sha256()
        for part in (self.model_name, self.doc_prefix, str(self.max_seq_length), str(self.normalize)):
            h.update(part.encode() + b"\0")
        for d, t in zip(doc_ids, texts):
            h.update(d.encode() + b"\0" + t.encode() + b"\0")
        return self.cache_dir / f"{h.hexdigest()[:24]}.npy"

    def index(self, corpus: dict[str, Document]) -> None:
        self._doc_ids = list(corpus)
        texts = [self.doc_prefix + corpus[d].full_text for d in self._doc_ids]
        path = self._cache_path(self._doc_ids, texts)
        if path.exists():
            emb = np.load(path)
        else:
            emb = self._encode(texts, show_progress=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        self._index = faiss.IndexFlatIP(emb.shape[1])
        self._index.add(emb)

    def _search_vectors(self, q: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        if self._index is None:
            raise RuntimeError("Call index() before search()")
        scores, idx = self._index.search(q, min(k, len(self._doc_ids)))
        return [
            [(self._doc_ids[i], float(s)) for i, s in zip(row_i, row_s) if i != -1]
            for row_i, row_s in zip(idx, scores)
        ]

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        return self._search_vectors(self._encode([self.query_prefix + query]), k)[0]

    def search_batch(self, queries: dict[str, str], k: int) -> Results:
        qids = list(queries)
        q = self._encode([self.query_prefix + queries[x] for x in qids])
        return dict(zip(qids, self._search_vectors(q, k)))
