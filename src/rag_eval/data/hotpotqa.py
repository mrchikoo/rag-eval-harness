"""HotpotQA (distractor, dev) as an end-to-end RAG benchmark.

Corpus construction ("pooled distractor corpus"):
  Each HotpotQA question ships with 10 Wikipedia paragraphs: 2 gold + 8 distractors that were
  picked by bigram TF-IDF to be lexically similar to the question. We sample N questions
  (fixed seed, ids committed to the repo) and pool *all* their paragraphs into one shared
  corpus (~10·N docs). Every question then retrieves from the whole pool, so it competes
  with its own hard distractors and everyone else's paragraphs.

Because gold supporting paragraphs are known, context precision/recall are computed
exactly from labels, with no LLM judge needed.
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from rag_eval.data.beir import Document, RetrievalDataset

HF_REPO = "hotpotqa/hotpot_qa"
HF_FILE = "distractor/validation-00000-of-00001.parquet"


@dataclass(frozen=True)
class QAExample:
    id: str
    question: str
    answer: str
    type: str            # "bridge" | "comparison"
    level: str           # "easy" | "medium" | "hard"
    gold_titles: tuple[str, ...]
    supporting_sentences: tuple[str, ...] = field(default=())


def download_hotpotqa(data_dir: str | Path = "data") -> Path:
    target = Path(data_dir) / "hotpotqa" / "validation.parquet"
    if target.exists():
        return target
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset")
    shutil.copy(src, target)
    return target


def _read_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def sample_ids(all_ids: list[str], n: int, seed: int) -> list[str]:
    return random.Random(seed).sample(sorted(all_ids), n)


def load_hotpotqa(
    ids_file: str | Path,
    n: int = 500,
    seed: int = 42,
    data_dir: str | Path = "data",
) -> tuple[RetrievalDataset, dict[str, QAExample]]:
    """Load the fixed sample. Creates `ids_file` on first use (commit it), then always reuses it."""
    rows = _read_rows(download_hotpotqa(data_dir))
    by_id = {r["id"]: r for r in rows}

    ids_path = Path(ids_file)
    if ids_path.exists():
        ids = [line.strip() for line in ids_path.read_text().splitlines() if line.strip()]
    else:
        ids = sample_ids(list(by_id), n, seed)
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text("\n".join(ids) + "\n")
    if len(ids) != n:
        raise ValueError(f"{ids_path} has {len(ids)} ids but config says n={n}")

    corpus: dict[str, Document] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    examples: dict[str, QAExample] = {}

    for qid in ids:
        r = by_id[qid]
        ctx_titles = r["context"]["title"]
        ctx_sents = r["context"]["sentences"]
        paragraphs = {t: "".join(s).strip() for t, s in zip(ctx_titles, ctx_sents)}
        for title, text in paragraphs.items():
            # Titles are Wikipedia page titles; same title → same lead paragraph.
            corpus.setdefault(title, Document(title, title, text))

        gold = tuple(dict.fromkeys(r["supporting_facts"]["title"]))  # ordered, unique
        support = []
        for t, sid in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]):
            sents = ctx_sents[ctx_titles.index(t)] if t in ctx_titles else []
            if 0 <= sid < len(sents):
                support.append(sents[sid].strip())

        queries[qid] = r["question"]
        qrels[qid] = {t: 1 for t in gold}
        examples[qid] = QAExample(
            qid, r["question"], r["answer"], r["type"], r["level"], gold, tuple(support)
        )

    ds = RetrievalDataset("hotpotqa", f"dev-{n}", corpus, queries, qrels)
    return ds, examples
