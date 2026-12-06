import math

import pytest

from rag_eval.data.hotpotqa import QAExample, sample_ids
from rag_eval.eval.calibration import _binary_report, build_calibration_set
from rag_eval.eval.judges import cohen_kappa
from rag_eval.eval.qa_metrics import exact_match, f1_score, is_abstention, normalize_answer
from rag_eval.eval.stats import bootstrap_ci, paired_bootstrap_delta
from rag_eval.generation.ollama import format_passages, parse_answer


# --- QA metrics (official HotpotQA semantics) ---
def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"


def test_em_f1():
    assert exact_match("the Sydney", "Sydney") == 1.0
    assert f1_score("Gerry Adams", 'Gerard "Gerry" Adams') == pytest.approx(2 * 1 * (2 / 3) / (1 + 2 / 3))
    assert f1_score("no", "yes") == 0.0
    assert f1_score("yes it is", "yes") == 0.0  # yes/no must match exactly
    assert f1_score("", "Sydney") == 0.0


def test_abstention():
    assert is_abstention("I don't know.")
    assert is_abstention("i dont know")
    assert not is_abstention("Sydney")


# --- generation output parsing ---
def test_parse_answer_valid_and_filters_citations():
    ans, cites, ok = parse_answer('{"answer": "Sydney", "citations": [2, 2, 9, "1", "x"]}', 3)
    assert (ans, cites, ok) == ("Sydney", [2, 1], True)


def test_parse_answer_garbage_never_raises():
    assert parse_answer("Sydney, obviously", 3) == ("Sydney, obviously", [], False)


def test_format_passages_numbering():
    s = format_passages([("A", "x"), ("B", "y")])
    assert s.startswith("[1] A\nx") and "[2] B\ny" in s


# --- sampling is deterministic ---
def test_sample_ids_deterministic():
    ids = [str(i) for i in range(100)]
    assert sample_ids(ids, 10, 42) == sample_ids(list(reversed(ids)), 10, 42)


# --- calibration set ---
def _ex(qid, ans):
    return QAExample(qid, f"q{qid}", ans, "bridge", "hard", ("T",))


def test_calibration_set_labels_and_answers():
    examples = {"a": _ex("a", "Paris"), "b": _ex("b", "yes"), "c": _ex("c", "1990"), "d": _ex("d", "no")}
    items = build_calibration_set(examples, ["a", "b", "c", "d"], 4)
    assert [it["label_hallucinated"] for it in items] == [False, True, False, True]
    assert items[0]["answer"] == "Paris"   # faithful = gold
    assert items[1]["answer"] == "no"      # yes flipped
    assert items[3]["answer"] == "yes"     # no flipped


def test_calibration_swaps_to_other_entity():
    examples = {"a": _ex("a", "Paris"), "b": _ex("b", "Berlin"), "c": _ex("c", "Rome")}
    items = build_calibration_set(examples, ["a", "b", "c"], 3)
    assert items[1]["label_hallucinated"] and items[1]["answer"] not in ("Berlin", "yes", "no")


def test_binary_report():
    r = _binary_report([True, False, None, True], [True, False, True, False])
    assert r["n_scored"] == 3 and r["n_failed"] == 1
    assert r["confusion"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 1}
    assert r["accuracy"] == pytest.approx(2 / 3, abs=1e-4)  # rounded to 4 dp


# --- stats ---
def test_bootstrap_ci_contains_mean_and_drops_nan():
    m, lo, hi = bootstrap_ci([0.0, 1.0] * 50 + [math.nan])
    assert m == 0.5 and lo < 0.5 < hi


def test_paired_delta():
    d, lo, _hi, p = paired_bootstrap_delta([0.0] * 20, [1.0] * 20)
    assert d == 1.0 and lo == 1.0 and p == 0.0


def test_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)
