import math

import pytest

from rag_eval.eval.retrieval import (
    evaluate_retrieval,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# Hand-worked example: relevant = {a, c}; ranking puts c at rank 2, a at rank 4.
RANKED = ["x", "c", "y", "a", "z"]
REL = {"a": 1, "c": 1, "n": 0}  # "n" is judged non-relevant


def test_recall():
    assert recall_at_k(RANKED, REL, 1) == 0.0
    assert recall_at_k(RANKED, REL, 2) == 0.5
    assert recall_at_k(RANKED, REL, 4) == 1.0


def test_precision():
    assert precision_at_k(RANKED, REL, 2) == 0.5
    assert precision_at_k(RANKED, REL, 5) == pytest.approx(2 / 5)


def test_mrr():
    assert mrr_at_k(RANKED, REL, 1) == 0.0
    assert mrr_at_k(RANKED, REL, 10) == 0.5


def test_ndcg_binary():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, REL, 5) == pytest.approx(dcg / idcg)
    # k=3: only c counts; IDCG still uses both relevant docs (min(k, |rel|) = 2)
    assert ndcg_at_k(RANKED, REL, 3) == pytest.approx((1 / math.log2(3)) / idcg)


def test_ndcg_graded():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], rel, 2) == pytest.approx(1.0)
    swapped = (1 / 1 + 2 / math.log2(3)) / (2 / 1 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], rel, 2) == pytest.approx(swapped)


def test_perfect_and_empty():
    assert ndcg_at_k(["a", "c"], REL, 10) == pytest.approx(1.0)
    assert ndcg_at_k([], REL, 10) == 0.0
    assert recall_at_k(["a"], {"a": 0}, 10) == 0.0  # no relevant docs


def test_evaluate_includes_unanswered_queries():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    results = {"q1": [("a", 3.0), ("z", 1.0)]}  # q2 retrieved nothing
    means, per_q = evaluate_retrieval(results, qrels, k_values=[10])
    assert per_q["q1"]["ndcg@10"] == 1.0
    assert per_q["q2"]["ndcg@10"] == 0.0
    assert means["ndcg@10"] == 0.5
    assert means["recall@10"] == 0.5
