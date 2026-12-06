"""Judge calibration: how accurate are the hallucination judges on answers with known labels?

Built from HotpotQA questions that are *not* in the judged subset:
  * faithful     = the gold answer, judged against the gold supporting paragraphs
  * hallucinated = a wrong answer against the same paragraphs: yes↔no flipped for yes/no
                   questions, otherwise the gold answer of a different question
                   (a fluent, plausible, entity-shaped answer the context doesn't support)
Half of the items are each kind. The labels are known by construction, so judge accuracy, precision
and recall on "hallucinated" can be measured directly.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag_eval.data.hotpotqa import load_hotpotqa
from rag_eval.eval.judges import JudgeConfig, Judges


def build_calibration_set(examples: dict, ids: list[str], n: int) -> list[dict]:
    pool = ids[-n:]  # tail of the random sample; disjoint from the judged head
    items = []
    for i, qid in enumerate(pool):
        ex = examples[qid]
        hallucinated = i % 2 == 1
        answer = ex.answer
        if hallucinated:
            if answer.lower() in ("yes", "no"):
                answer = "no" if answer.lower() == "yes" else "yes"
            else:
                # walk forward to the next non-yes/no answer that differs
                j = 1
                while True:
                    other = examples[pool[(i + j) % len(pool)]].answer
                    if other.lower() not in ("yes", "no") and other.lower() != answer.lower():
                        answer = other
                        break
                    j += 1
        items.append({"qid": qid, "question": ex.question, "answer": answer,
                      "gold_titles": list(ex.gold_titles), "label_hallucinated": hallucinated})
    return items


def _binary_report(pred: list[bool | None], gold: list[bool]) -> dict:
    pairs = [(p, g) for p, g in zip(pred, gold) if p is not None]
    tp = sum(p and g for p, g in pairs)
    fp = sum(p and not g for p, g in pairs)
    fn = sum((not p) and g for p, g in pairs)
    tn = sum((not p) and (not g) for p, g in pairs)
    n = len(pairs)
    return {
        "n_scored": n, "n_failed": len(pred) - n,
        "accuracy": round((tp + tn) / n, 4) if n else None,
        "precision_hallucinated": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall_hallucinated": round(tp / (tp + fn), 4) if tp + fn else None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def run_calibration(cfg: dict, results_dir: str | Path = "results") -> dict:
    ds, examples = load_hotpotqa(cfg["ids_file"], cfg["n_questions"], cfg["seed"], cfg.get("data_dir", "data"))
    items = build_calibration_set(examples, list(ds.queries), cfg["calibration_n"])
    judge_cfg = JudgeConfig(**cfg["judge"])
    judges = Judges(judge_cfg)

    for i, it in enumerate(items, 1):
        contexts = [ds.corpus[t].full_text for t in it["gold_titles"]]
        it.update(judges.judge(it["question"], it["answer"], contexts))
        if i % 10 == 0:
            print(f"  calibration {i}/{len(items)}", flush=True)

    gold = [it["label_hallucinated"] for it in items]
    report = {
        "judge_model": judge_cfg.model,
        "n_items": len(items),
        "ragas": _binary_report([it["ragas_hallucination"] for it in items], gold),
        "phoenix": _binary_report([it["phoenix_hallucination"] for it in items], gold),
    }
    out = Path(results_dir)
    (out / "judge_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "judge_calibration.items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    return report
