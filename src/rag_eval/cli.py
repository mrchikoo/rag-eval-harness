"""rag-eval CLI.

    rag-eval download --dataset scifact
    rag-eval run --pipeline configs/pipelines/bm25.yaml --eval configs/eval/beir_scifact.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

from rag_eval.data import download_beir, load_beir
from rag_eval.eval.latency import measure_latency
from rag_eval.eval.retrieval import evaluate_retrieval
from rag_eval.pipeline import build_pipeline

TRACKED_PACKAGES = ["bm25s", "faiss-cpu", "sentence-transformers", "torch", "numpy", "scipy"]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _versions() -> dict[str, str]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def _config_hash(*cfgs: dict) -> str:
    blob = json.dumps(cfgs, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def cmd_download(args: argparse.Namespace) -> None:
    path = download_beir(args.dataset, args.data_dir)
    ds = load_beir(args.dataset, "test", args.data_dir)
    print(f"{path}: {len(ds.corpus)} docs, {len(ds.queries)} test queries")


def cmd_run(args: argparse.Namespace) -> None:
    pipe_cfg = yaml.safe_load(Path(args.pipeline).read_text())
    eval_cfg = yaml.safe_load(Path(args.eval).read_text())
    k_values = eval_cfg.get("k_values", [1, 5, 10, 100])
    retrieve_k = eval_cfg.get("retrieve_k", max(k_values))

    ds = load_beir(eval_cfg["dataset"], eval_cfg.get("split", "test"), eval_cfg.get("data_dir", "data"))
    print(f"[{pipe_cfg['name']}] {ds.name}/{ds.split}: {len(ds.corpus)} docs, {len(ds.queries)} queries")

    retriever = build_pipeline(pipe_cfg)
    t0 = time.perf_counter()
    retriever.index(ds.corpus)
    index_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    results = retriever.search_batch(ds.queries, retrieve_k)
    batch_s = time.perf_counter() - t0

    metrics, per_query = evaluate_retrieval(results, ds.qrels, k_values)
    latency = measure_latency(retriever, ds.queries, retrieve_k)

    record = {
        "pipeline": pipe_cfg["name"],
        "dataset": ds.name,
        "split": ds.split,
        "n_docs": len(ds.corpus),
        "n_queries": len(ds.queries),
        "metrics": {k: round(v, 5) for k, v in metrics.items()},
        "latency": {k: round(v, 3) for k, v in latency.items()},
        "timing_s": {"index": round(index_s, 2), "batch_search": round(batch_s, 3)},
        "config": {"pipeline": pipe_cfg, "eval": eval_cfg},
        "config_hash": _config_hash(pipe_cfg, eval_cfg),
        "git_sha": _git_sha(),
        "versions": _versions(),
        "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                     "system": f"{platform.system()} {platform.release()}",
                     "python": platform.python_version()},
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{ds.name}__{pipe_cfg['name']}.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    if args.per_query:
        (out_dir / f"{ds.name}__{pipe_cfg['name']}.per_query.json").write_text(
            json.dumps(per_query, indent=1) + "\n"
        )

    headline = {k: metrics[k] for k in ("ndcg@10", "recall@10", "mrr@10", "recall@100") if k in metrics}
    print("  " + "  ".join(f"{k}={v:.4f}" for k, v in headline.items()))
    print(f"  latency p50={latency['p50_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms  index={index_s:.1f}s")
    print(f"  wrote {out}")


def cmd_run_e2e(args: argparse.Namespace) -> None:
    from rag_eval.e2e import run_e2e

    pipe_cfg = yaml.safe_load(Path(args.pipeline).read_text())
    cfg = yaml.safe_load(Path(args.eval).read_text())
    s = run_e2e(pipe_cfg, cfg, args.results_dir, trace=args.trace, limit=args.limit,
                judge=not args.no_judge)
    a, c, j, lat = s["answers"], s["context"], s["judged"], s["latency_ms"]
    k = cfg["context_k"]
    print(f"  EM={a['em']['mean']:.3f} F1={a['f1']['mean']:.3f} abstain={a['abstention_rate']:.3f}  "
          f"ctxP@{k}={c[f'context_precision@{k}']['mean']:.3f} ctxR@{k}={c[f'context_recall@{k}']['mean']:.3f}")
    print(f"  judged={j['n_judged']} ragas_faith={j['ragas_faithfulness']['mean']} "
          f"halluc(ragas)={j['ragas_hallucination_rate']['mean']} halluc(phoenix)={j['phoenix_hallucination_rate']['mean']} "
          f"kappa={j['judge_kappa']}")
    print(f"  e2e p50={lat['e2e_p50']}ms p95={lat['e2e_p95']}ms")


def cmd_calibrate(args: argparse.Namespace) -> None:
    from rag_eval.eval.calibration import run_calibration

    cfg = yaml.safe_load(Path(args.eval).read_text())
    print(json.dumps(run_calibration(cfg, args.results_dir), indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rag-eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download a BEIR dataset")
    d.add_argument("--dataset", required=True)
    d.add_argument("--data-dir", default="data")
    d.set_defaults(func=cmd_download)

    r = sub.add_parser("run", help="evaluate one pipeline on one eval config")
    r.add_argument("--pipeline", required=True)
    r.add_argument("--eval", required=True)
    r.add_argument("--results-dir", default="results")
    r.add_argument("--per-query", action="store_true", help="also write per-query metrics")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("run-e2e", help="end-to-end RAG eval (retrieve, generate, judge)")
    e.add_argument("--pipeline", required=True)
    e.add_argument("--eval", default="configs/eval/hotpotqa_500.yaml")
    e.add_argument("--results-dir", default="results")
    e.add_argument("--trace", action="store_true", help="export OpenTelemetry spans to Phoenix")
    e.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    e.add_argument("--no-judge", action="store_true", help="skip LLM judges")
    e.set_defaults(func=cmd_run_e2e)

    c = sub.add_parser("calibrate-judges", help="measure judge accuracy on labelled items")
    c.add_argument("--eval", default="configs/eval/hotpotqa_500.yaml")
    c.add_argument("--results-dir", default="results")
    c.set_defaults(func=cmd_calibrate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
