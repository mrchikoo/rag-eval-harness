"""Per-query latency measurement (single-query calls, as a live service would see them)."""

from __future__ import annotations

import time

import numpy as np

from rag_eval.retrievers.base import Retriever


def measure_latency(
    retriever: Retriever, queries: dict[str, str], k: int, warmup: int = 5, max_queries: int = 100
) -> dict[str, float]:
    """p50/p95 over the first `max_queries` queries (sorted by id, so the same subset every run)."""
    texts = [queries[q] for q in sorted(queries)][:max_queries]
    for q in texts[:warmup]:
        retriever.search(q, k)
    times_ms = []
    for q in texts:
        t0 = time.perf_counter()
        retriever.search(q, k)
        times_ms.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times_ms)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "n": len(arr),
    }
