import json

import pytest

from rag_eval.data import Document, load_beir
from rag_eval.retrievers import build_retriever

CORPUS = {
    "d1": Document("d1", "Aspirin", "Aspirin reduces the risk of heart attacks."),
    "d2": Document("d2", "Vitamin D", "Vitamin D deficiency is linked to bone loss."),
    "d3": Document("d3", "Exercise", "Regular running improves cardiovascular health."),
}


def test_bm25_ranks_lexical_match_first():
    r = build_retriever({"type": "bm25"})
    r.index(CORPUS)
    hits = r.search("does aspirin prevent heart attacks", k=3)
    assert hits[0][0] == "d1"
    assert all(s > 0 for _, s in hits)  # zero-score docs are dropped
    batch = r.search_batch({"q": "vitamin d bones"}, k=2)
    assert batch["q"][0][0] == "d2"


def test_bm25_no_overlap_returns_nothing():
    r = build_retriever({"type": "bm25"})
    r.index(CORPUS)
    assert r.search("quantum chromodynamics", k=3) == []


def test_unknown_retriever_type():
    with pytest.raises(ValueError):
        build_retriever({"type": "nope"})


def test_load_beir_layout(tmp_path):
    root = tmp_path / "toy"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"_id": d.id, "title": d.title, "text": d.text}) for d in CORPUS.values())
    )
    (root / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "aspirin"}) + "\n" + json.dumps({"_id": "q9", "text": "unjudged"})
    )
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n")
    ds = load_beir("toy", data_dir=tmp_path)
    assert len(ds.corpus) == 3
    assert ds.queries == {"q1": "aspirin"}  # unjudged queries are excluded
    assert ds.qrels == {"q1": {"d1": 1}}
    assert ds.corpus["d1"].full_text.startswith("Aspirin Aspirin")
