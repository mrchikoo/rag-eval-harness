from rag_eval.retrievers.base import Results, Retriever

__all__ = ["Results", "Retriever", "build_retriever"]


def build_retriever(cfg: dict) -> Retriever:
    """Build a retriever from a pipeline config's `retriever:` block.

    Imports are lazy so BM25-only runs don't pay for loading torch.
    """
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "bm25":
        from rag_eval.retrievers.bm25 import BM25Retriever

        return BM25Retriever(**cfg)
    if kind == "dense_faiss":
        from rag_eval.retrievers.dense_faiss import DenseFaissRetriever

        return DenseFaissRetriever(**cfg)
    if kind == "hybrid":
        from rag_eval.retrievers.hybrid import HybridRetriever

        subs = [build_retriever(c) for c in cfg.pop("retrievers")]
        return HybridRetriever(subs, **cfg)
    raise ValueError(f"Unknown retriever type: {kind!r}")
