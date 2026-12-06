import pytest

from rag_eval.data import Document
from rag_eval.pipeline import RetrievalPipeline
from rag_eval.retrievers.hybrid import HybridRetriever, rrf_fuse, weighted_fuse


def test_rrf_hand_computed():
    a = [("d1", 9.0), ("d2", 5.0)]
    b = [("d2", 0.9), ("d3", 0.8)]
    fused = dict(rrf_fuse([a, b], k=60))
    assert fused["d2"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["d1"] == pytest.approx(1 / 61)
    assert fused["d3"] == pytest.approx(1 / 62)
    assert rrf_fuse([a, b], k=60)[0][0] == "d2"  # agreed-on doc wins


def test_rrf_ignores_score_scale():
    a = [("d1", 1e6), ("d2", 1.0)]
    b = [("d1", 0.001), ("d2", 0.0)]
    assert [d for d, _ in rrf_fuse([a, b])] == ["d1", "d2"]


def test_weighted_minmax():
    a = [("d1", 10.0), ("d2", 0.0)]   # norm: d1=1, d2=0
    b = [("d2", 0.8), ("d1", 0.4)]    # norm: d2=1, d1=0
    fused = dict(weighted_fuse([a, b], [0.3, 0.7]))
    assert fused["d1"] == pytest.approx(0.3)
    assert fused["d2"] == pytest.approx(0.7)
    with pytest.raises(ValueError):
        weighted_fuse([a, b], [1.0])


class _Fixed:
    """Stub retriever returning a fixed ranking."""

    def __init__(self, ranking):
        self.name, self.ranking = "fixed", ranking

    def index(self, corpus):
        pass

    def search(self, query, k):
        return self.ranking[:k]

    def search_batch(self, queries, k):
        return {q: self.ranking[:k] for q in queries}


def test_hybrid_search_and_batch_agree():
    h = HybridRetriever([_Fixed([("a", 2.0), ("b", 1.0)]), _Fixed([("b", 5.0), ("c", 1.0)])])
    assert h.search("q", 2) == h.search_batch({"q": "q"}, 2)["q"]
    assert h.search("q", 2)[0][0] == "b"


class _ReverseReranker:
    def set_corpus(self, corpus):
        pass

    def rerank(self, query, candidates, k):
        return list(reversed(candidates))[:k]


def test_pipeline_applies_reranker():
    p = RetrievalPipeline("t", _Fixed([("a", 3.0), ("b", 2.0), ("c", 1.0)]), _ReverseReranker())
    p.index({"a": Document("a", "", "x")})
    assert [d for d, _ in p.search("q", 3)] == ["c", "b", "a"]
    assert [d for d, _ in p.search_batch({"q": "q"}, 3)["q"]] == ["c", "b", "a"]
