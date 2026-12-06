"""BEIR dataset download + loading into a common schema.

BEIR layout (per dataset):
    corpus.jsonl   {"_id", "title", "text", ...}
    queries.jsonl  {"_id", "text", ...}
    qrels/<split>.tsv   query-id \t corpus-id \t score   (with a header row)
"""

from __future__ import annotations

import csv
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

# Datasets this harness supports; keeps downloads to a known allowlist.
SUPPORTED = {"scifact", "fiqa", "nfcorpus"}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title} {self.text}".strip() if self.title else self.text


@dataclass
class RetrievalDataset:
    name: str
    split: str
    corpus: dict[str, Document]
    queries: dict[str, str]           # only queries that have qrels for this split
    qrels: dict[str, dict[str, int]]  # qid -> {doc_id: relevance}


def download_beir(name: str, data_dir: str | Path = "data") -> Path:
    """Download and extract a BEIR dataset. Returns the dataset directory. Idempotent."""
    if name not in SUPPORTED:
        raise ValueError(f"Unsupported dataset {name!r}; choose from {sorted(SUPPORTED)}")
    data_dir = Path(data_dir)
    target = data_dir / name
    if (target / "corpus.jsonl").exists():
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{name}.zip"
    print(f"Downloading {BEIR_URL.format(name=name)} -> {zip_path}")
    with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as resp, open(
        zip_path, "wb"
    ) as f:
        shutil.copyfileobj(resp, f)

    _safe_extract(zip_path, data_dir)
    zip_path.unlink()
    if not (target / "corpus.jsonl").exists():
        raise RuntimeError(f"Extraction did not produce {target / 'corpus.jsonl'}")
    return target


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract, refusing any member that would land outside `dest` (zip-slip)."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            out = (dest / member.filename).resolve()
            if dest != out and dest not in out.parents:
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
        zf.extractall(dest)


def load_beir(name: str, split: str = "test", data_dir: str | Path = "data") -> RetrievalDataset:
    root = Path(data_dir) / name
    if not root.exists():
        raise FileNotFoundError(f"{root} not found; run `rag-eval download --dataset {name}`")

    corpus: dict[str, Document] = {}
    with open(root / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row["_id"])
            corpus[doc_id] = Document(doc_id, row.get("title") or "", row.get("text") or "")

    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, doc_id, score in reader:
            qrels.setdefault(str(qid), {})[str(doc_id)] = int(score)

    queries: dict[str, str] = {}
    with open(root / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid in qrels:
                queries[qid] = row["text"]

    missing = set(qrels) - set(queries)
    if missing:
        raise ValueError(f"{len(missing)} qrels queries missing from queries.jsonl")
    return RetrievalDataset(name, split, corpus, queries, qrels)
