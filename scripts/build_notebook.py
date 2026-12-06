"""Generate (and execute) notebooks/error_analysis.ipynb from committed results.

    python scripts/build_notebook.py          # build + execute, outputs saved in the notebook
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "error_analysis.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md("# Error analysis\n\nWhere does each pipeline win or lose, and why? Every number here is computed "
       "from the committed `results/` files, so you don't need to re-run the eval to read or check it."),
    code("""import json, os
from pathlib import Path
os.chdir(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rag_eval import analysis as A
pd.set_option("display.max_colwidth", 120)
PIPES = ["bm25", "dense", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank_minilm", "hybrid_rerank_bge"]"""),
    md("## 1. Retrieval: is each step up the ladder actually significant?\n\n"
       "Paired bootstrap over queries (2,000 resamples). `P(not better)` is the share of resamples where "
       "the challenger's mean Δ ≤ 0. Treat anything above about 0.05 as not shown."),
    code("""rows = []
for ds in ["scifact", "fiqa"]:
    for a, b in [("bm25", "dense"), ("dense", "hybrid_rrf"), ("hybrid_rrf", "hybrid_weighted"),
                 ("hybrid_rrf", "hybrid_rerank_minilm"), ("hybrid_rrf", "hybrid_rerank_bge")]:
        c = A.paired_comparison(ds, a, b)
        rows.append({"dataset": ds, "challenger": b, "baseline": a, "Δ nDCG@10": round(c["delta"], 4),
                     "CI95": f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]",
                     "W/T/L": f"{c['wins']}/{c['ties']}/{c['losses']}", "P(not better)": round(c["p_b_not_better"], 3)})
pd.DataFrame(rows)"""),
    md("## 2. Are BM25 and dense complementary?\n\nHybrid search only pays off if each retriever finds "
       "things the other misses. Counts are queries with ≥1 relevant doc in the top 10."),
    code("""pd.DataFrame({ds: A.complementarity(ds) for ds in ["scifact", "fiqa"]}).fillna(0).astype(int)"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, ds in zip(axes, ["scifact", "fiqa"]):
    a, b = A.load_per_query(ds, "bm25"), A.load_per_query(ds, "dense")
    q = sorted(a)
    x = np.array([a[i]["ndcg@10"] for i in q]); y = np.array([b[i]["ndcg@10"] for i in q])
    ax.scatter(x, y, s=10, alpha=0.4)
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    ax.set(title=f"{ds}: per-query nDCG@10", xlabel="BM25", ylabel="Dense (bge-small)", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    ax.text(0.03, 0.93, f"dense better: {(y > x).sum()}\\nBM25 better: {(x > y).sum()}", transform=ax.transAxes, va="top")
plt.tight_layout(); plt.show()"""),
    md("## 3. HotpotQA: retrieval error or reader error?\n\n"
       "Each answer is put in one bucket. *Correct* means F1 ≥ 0.5. A *retrieval error* means a gold paragraph never "
       "reached the generator. A *reader error* means both gold paragraphs were in the context and the 3B "
       "generator still got it wrong."),
    code("""e2e = [p for p in PIPES if Path(f"results/hotpotqa__{p}.records.jsonl").exists()]
recs = {p: A.load_records(p) for p in e2e}
tax = pd.DataFrame({p: A.failure_taxonomy(recs[p]) for p in e2e}).fillna(0).T
tax"""),
    code("""ax = (tax * 100).plot.barh(stacked=True, figsize=(10, 3.5), colormap="tab20c")
ax.set_xlabel("% of 500 questions"); ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
plt.tight_layout(); plt.show()"""),
    code("""pd.DataFrame({p: {f"EM | {k} (n)": f"{v[0]} ({v[1]})" for k, v in A.em_given_context(recs[p]).items()} |
                  {f"EM | {k} (n)": f"{v[0]} ({v[1]})" for k, v in A.em_by(recs[p], "type").items()}
              for p in e2e}).T"""),
    md("## 4. Can we trust the hallucination judges?\n\nFirst, accuracy on 40 items with known labels "
       "(half are the gold answer, half are a planted wrong answer). Second, whether judges flag wrong answers "
       "more often than right ones in the real runs. Being unfaithful to the context is not the same as being wrong, "
       "but a working judge should still separate the two groups."),
    code("""cal = json.loads(Path("results/judge_calibration.json").read_text())
pd.DataFrame({k: {m: cal[k][m] for m in ["accuracy", "precision_hallucinated", "recall_hallucinated", "n_failed"]}
              for k in ["ragas", "phoenix"]}).T"""),
    code("""rows = []
for p in e2e:
    for judge, v in A.judge_vs_correctness(recs[p]).items():
        rows.append({"pipeline": p, "judge": judge.split("_")[0], **v})
pd.DataFrame(rows)"""),
    md("### Where the two judges disagree"),
    code("""pd.DataFrame(A.judge_disagreements(recs[e2e[-1]], limit=8))"""),
]

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
OUT.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
nbformat.write(nb, OUT)
print(f"wrote {OUT}")
