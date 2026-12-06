"""End-to-end RAG evaluation on HotpotQA: retrieve → generate → score → judge.

Per-question records are written to results/hotpotqa__<pipeline>.records.jsonl after every
question, so a multi-hour run can be interrupted and resumed. A record is reused only if the
pipeline/generator config hash matches; judge outputs are keyed on the judge config too.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from rag_eval import tracing
from rag_eval.data.hotpotqa import load_hotpotqa
from rag_eval.eval.judges import JudgeConfig, Judges, cohen_kappa
from rag_eval.eval.qa_metrics import exact_match, f1_score, is_abstention
from rag_eval.eval.retrieval import evaluate_retrieval
from rag_eval.eval.stats import bootstrap_ci
from rag_eval.generation.ollama import OllamaGenerator
from rag_eval.pipeline import build_pipeline


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def _load_records(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["qid"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def _save_records(path: Path, records: dict[str, dict], order: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(records[q]) + "\n" for q in order if q in records))
    tmp.replace(path)


def _pct(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else math.nan


def run_e2e(pipe_cfg: dict, cfg: dict, results_dir: str | Path = "results", trace: bool = False,
            limit: int | None = None, judge: bool = True) -> dict:
    ds, examples = load_hotpotqa(cfg["ids_file"], cfg["n_questions"], cfg["seed"], cfg.get("data_dir", "data"))
    ids = list(ds.queries)  # sampled order (random), so ids[:judge_subset] is a random subset
    if limit:
        ids = ids[:limit]
    judge_ids = set(ids[: cfg["judge_subset"]]) if judge else set()
    retrieve_k, context_k = cfg["retrieve_k"], cfg["context_k"]

    gen_hash = _hash([pipe_cfg, cfg["generator"], context_k, retrieve_k])
    judge_cfg = JudgeConfig(**cfg["judge"])
    judge_hash = _hash(cfg["judge"])

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"hotpotqa__{pipe_cfg['name']}.records.jsonl"
    records = {q: r for q, r in _load_records(rec_path).items() if r.get("gen_hash") == gen_hash}

    tracer = tracing.get_tracer(enabled=trace)
    print(f"[{pipe_cfg['name']}] hotpotqa: {len(ds.corpus)} docs, {len(ids)} questions "
          f"({len(records)} cached), judging {len(judge_ids)}")

    pipeline = build_pipeline(pipe_cfg)
    pipeline.index(ds.corpus)
    generator = OllamaGenerator(**cfg["generator"])
    judges = None

    t_start = time.time()
    for i, qid in enumerate(ids, 1):
        ex = examples[qid]
        rec = records.get(qid)
        with tracer.start_as_current_span("rag.query") as span:
            span.set_attribute("input.value", ex.question)
            if rec is None:
                with tracer.start_as_current_span("rag.retrieve") as rs:
                    t0 = time.perf_counter()
                    hits = pipeline.search(ex.question, retrieve_k)
                    retrieval_ms = (time.perf_counter() - t0) * 1000
                    rs.set_attribute("retrieval.documents", json.dumps([d for d, _ in hits[:context_k]]))
                passages = [(d, ds.corpus[d].text) for d, _ in hits[:context_k]]
                with tracer.start_as_current_span("rag.generate") as gs:
                    g = generator.generate(ex.question, passages)
                    gs.set_attribute("llm.token_count.prompt", g.prompt_tokens)
                    gs.set_attribute("llm.token_count.completion", g.completion_tokens)
                rec = {
                    "qid": qid, "gen_hash": gen_hash, "question": ex.question,
                    "gold_answer": ex.answer, "type": ex.type, "gold_titles": list(ex.gold_titles),
                    "retrieved": [[d, round(s, 5)] for d, s in hits],
                    "context_ids": [d for d, _ in passages],
                    "answer": g.answer, "citations": g.citations, "parse_ok": g.parse_ok,
                    "em": exact_match(g.answer, ex.answer), "f1": f1_score(g.answer, ex.answer),
                    "abstained": is_abstention(g.answer),
                    "retrieval_ms": retrieval_ms, "generation_ms": g.latency_ms,
                    "prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                }
                records[qid] = rec
            span.set_attribute("output.value", rec["answer"])

        _save_records(rec_path, records, ids)
        if i % 25 == 0 or i == len(ids):
            el = time.time() - t_start
            print(f"  generate {i}/{len(ids)}  {el / 60:.1f} min elapsed", flush=True)

    # Pass 2: judging, kept separate so Ollama doesn't swap generator/judge models per question.
    to_judge = [q for q in ids if q in judge_ids and not records[q]["abstained"]
                and records[q].get("judge_hash") != judge_hash]
    for i, qid in enumerate(to_judge, 1):
        rec = records[qid]
        judges = judges or Judges(judge_cfg)
        with tracer.start_as_current_span("rag.judge") as js:
            js.set_attribute("input.value", rec["question"])
            contexts = [ds.corpus[d].full_text for d in rec["context_ids"]]
            rec["judge"] = judges.judge(rec["question"], rec["answer"], contexts)
            rec["judge_hash"] = judge_hash
        _save_records(rec_path, records, ids)
        if i % 10 == 0 or i == len(to_judge):
            print(f"  judge {i}/{len(to_judge)}  {(time.time() - t_start) / 60:.1f} min elapsed", flush=True)

    summary = summarize(pipe_cfg, cfg, ds, [records[q] for q in ids], judge_cfg)
    (out_dir / f"hotpotqa__{pipe_cfg['name']}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def summarize(pipe_cfg: dict, cfg: dict, ds, recs: list[dict], judge_cfg: JudgeConfig) -> dict:
    results = {r["qid"]: [(d, s) for d, s in r["retrieved"]] for r in recs}
    qrels = {r["qid"]: ds.qrels[r["qid"]] for r in recs}
    ret, ret_pq = evaluate_retrieval(results, qrels, k_values=[2, cfg["context_k"], 10])
    k = cfg["context_k"]

    def ci(vals):
        m, lo, hi = bootstrap_ci(vals)
        return {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    both_gold = [float(ret_pq[r["qid"]][f"recall@{k}"] == 1.0) for r in recs]
    cited = [r for r in recs if r["citations"]]
    cite_precision = [sum(c in r["gold_titles"] for c in r["citations"]) / len(r["citations"]) for r in cited]

    judged = [r for r in recs if r.get("judge")]
    ragas_scores = [r["judge"]["ragas_faithfulness"] for r in judged]
    ragas_h = [r["judge"]["ragas_hallucination"] for r in judged if r["judge"]["ragas_hallucination"] is not None]
    phx_h = [r["judge"]["phoenix_hallucination"] for r in judged if r["judge"]["phoenix_hallucination"] is not None]
    both = [(r["judge"]["ragas_hallucination"], r["judge"]["phoenix_hallucination"]) for r in judged
            if r["judge"]["ragas_hallucination"] is not None and r["judge"]["phoenix_hallucination"] is not None]

    ret_ms = [r["retrieval_ms"] for r in recs]
    gen_ms = [r["generation_ms"] for r in recs]
    e2e_ms = [a + b for a, b in zip(ret_ms, gen_ms)]

    return {
        "pipeline": pipe_cfg["name"],
        "dataset": "hotpotqa",
        "n_questions": len(recs),
        "answers": {
            "em": ci([r["em"] for r in recs]),
            "f1": ci([r["f1"] for r in recs]),
            "abstention_rate": round(float(np.mean([r["abstained"] for r in recs])), 4),
            "parse_failure_rate": round(float(np.mean([not r["parse_ok"] for r in recs])), 4),
            "citation_precision": ci(cite_precision),
            "citation_rate": round(len(cited) / len(recs), 4),
        },
        "context": {
            f"context_precision@{k}": ci([ret_pq[r['qid']][f'precision@{k}'] for r in recs]),
            f"context_recall@{k}": ci([ret_pq[r['qid']][f'recall@{k}'] for r in recs]),
            f"all_gold_in_context@{k}": ci(both_gold),
            "ndcg@10": round(ret["ndcg@10"], 4),
            "mrr@10": round(ret["mrr@10"], 4),
        },
        "judged": {
            "n_judged": len(judged),
            "judge_model": judge_cfg.model,
            "ragas_faithfulness": ci(ragas_scores),
            "ragas_hallucination_rate": ci([float(x) for x in ragas_h]),
            "phoenix_hallucination_rate": ci([float(x) for x in phx_h]),
            "judge_agreement": round(float(np.mean([a == b for a, b in both])), 4) if both else None,
            "judge_kappa": round(cohen_kappa([a for a, _ in both], [b for _, b in both]), 4) if both else None,
            "ragas_errors": sum(1 for r in judged if r["judge"]["ragas_error"]),
            "phoenix_errors": sum(1 for r in judged if r["judge"]["phoenix_error"]),
        },
        "latency_ms": {
            "retrieval_p50": round(_pct(ret_ms, 50), 1), "retrieval_p95": round(_pct(ret_ms, 95), 1),
            "generation_p50": round(_pct(gen_ms, 50), 1), "generation_p95": round(_pct(gen_ms, 95), 1),
            "e2e_p50": round(_pct(e2e_ms, 50), 1), "e2e_p95": round(_pct(e2e_ms, 95), 1),
        },
        "tokens_per_query": {
            "prompt": round(float(np.mean([r["prompt_tokens"] for r in recs])), 1),
            "completion": round(float(np.mean([r["completion_tokens"] for r in recs])), 1),
        },
        "config": {"pipeline": pipe_cfg, "eval": cfg},
    }
