# rag-eval-harness

**Hybrid RAG (BM25 + FAISS + cross-encoder rerank) with a reproducible evaluation suite:
retrieval quality, answer accuracy, hallucination rate and latency on public benchmarks, with confidence intervals.**

Every number below comes from committed result files, and `./scripts/run_all.sh` regenerates all of them.
Everything runs locally: the generator and the LLM judges are open-weights models served by
[Ollama](https://ollama.com), so reproducing the results needs no API key and costs nothing.

<!-- FINDINGS:START -->
### Key findings

1. **Hybrid search is not a free win: it depends on how good the weaker retriever is.** On SciFact,
   RRF hybrid beats dense by +0.011 nDCG@10, but the 95% CI crosses zero (P(not better) = 0.14). On FiQA,
   BM25 is so much weaker (0.251 vs 0.404) that RRF *hurts*, at −0.038 [−0.056, −0.021] vs dense alone.
   Weighted fusion (0.3 BM25 / 0.7 dense, fixed in advance and not tuned on test) recovers this and is
   the best pipeline on both datasets.
2. **Generic cross-encoders did not beat plain hybrid on BEIR.** MiniLM-L6 is significantly worse on SciFact
   (−0.036 [−0.067, −0.007]). bge-reranker-base is significantly worse on FiQA (−0.034 [−0.052, −0.016]).
   Both add a lot of latency: 0.7–0.9 s (MiniLM) and 3.6–5.2 s (bge) p50 per query, vs ~10 ms for hybrid.
3. **The same reranker *does* help multi-hop QA.** On HotpotQA, bge-reranker-base raises "both gold
   paragraphs in the top 5" from 0.74 to 0.86 and EM from 0.376 to 0.406, at 2× the end-to-end latency.
   All dense-based pipelines beat BM25 on EM (paired bootstrap, P < 0.001). The best retrieval benchmark
   score didn't predict the best end-to-end result.
4. **Once retrieval is good, the 3B reader is the bottleneck.** With the reranker, retrieval errors drop to
   10% of questions, but 30% are wrong *with both gold paragraphs in context*. Even with perfect context,
   EM is only 0.45–0.48 on every pipeline.
5. **A local 7B judge is too noisy to rank pipelines on hallucination.** On 40 labelled items, Phoenix
   catches every planted hallucination (recall 1.00), but it also flags 40% of known-faithful answers.
   RAGAS reaches 0.68 accuracy. The two judges agree only modestly (κ 0.21–0.39). Every pipeline's
   hallucination rate falls in 47–58% with overlapping CIs, so these numbers show the judges' noise floor,
   not a real difference between pipelines. Calibrating the judges first is what makes that visible.
<!-- FINDINGS:END -->

---

## Leaderboard

Generated from `results/*.json` by `make leaderboard` (CI fails if this section is stale). Don't edit by hand.

<!-- LEADERBOARD:START -->
### Retrieval (BEIR)

Latency: single-query calls, k=100, Apple M4 (16 GB), models on MPS. Best nDCG@10 in bold.

#### SciFact — 5,183 docs, 300 queries

| Pipeline | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| BM25 | 0.686 | 0.819 | 0.649 | 0.913 | 0.2 | 0.2 |
| Dense (bge-small, FAISS) | 0.713 | 0.836 | 0.682 | 0.942 | 8.3 | 12.0 |
| Hybrid (RRF) | 0.724 | 0.855 | 0.688 | 0.965 | 9.2 | 13.4 |
| Hybrid (weighted 0.3/0.7) | **0.725** | 0.840 | 0.695 | 0.967 | 8.9 | 11.8 |
| Hybrid + MiniLM-L6 rerank | 0.688 | 0.806 | 0.659 | 0.965 | 898.5 | 1508.1 |
| Hybrid + bge-reranker-base | 0.715 | 0.844 | 0.681 | 0.965 | 5236.8 | 5738.6 |

#### FiQA-2018 — 57,638 docs, 648 queries

| Pipeline | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| BM25 | 0.251 | 0.318 | 0.307 | 0.559 | 0.5 | 0.7 |
| Dense (bge-small, FAISS) | 0.403 | 0.464 | 0.488 | 0.696 | 8.9 | 9.5 |
| Hybrid (RRF) | 0.365 | 0.439 | 0.437 | 0.693 | 9.5 | 10.8 |
| Hybrid (weighted 0.3/0.7) | **0.415** | 0.479 | 0.493 | 0.697 | 9.5 | 10.4 |
| Hybrid + MiniLM-L6 rerank | 0.370 | 0.448 | 0.441 | 0.693 | 717.1 | 872.5 |
| Hybrid + bge-reranker-base | 0.331 | 0.408 | 0.401 | 0.693 | 3561.7 | 4205.8 |

### End-to-end RAG

#### HotpotQA (distractor dev) — 500 questions, pooled corpus, top-5 passages to the generator

Brackets are 95% bootstrap CIs.

| Pipeline | EM | F1 | Context recall@5 | All gold in context@5 | Citation precision | Abstain | p50 / p95 e2e ms | prompt tok/q |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.324 <sub>[0.284, 0.364]</sub> | 0.412 <sub>[0.372, 0.451]</sub> | 0.743 <sub>[0.720, 0.768]</sub> | 0.518 <sub>[0.478, 0.562]</sub> | 0.832 <sub>[0.800, 0.863]</sub> | 13% | 2814 / 3823 | 697 |
| Dense (bge-small, FAISS) | 0.388 <sub>[0.348, 0.430]</sub> | 0.499 <sub>[0.459, 0.537]</sub> | 0.865 <sub>[0.843, 0.885]</sub> | 0.744 <sub>[0.704, 0.780]</sub> | 0.871 <sub>[0.842, 0.899]</sub> | 6% | 3058 / 3967 | 752 |
| Hybrid (RRF) | 0.376 <sub>[0.336, 0.418]</sub> | 0.486 <sub>[0.448, 0.525]</sub> | 0.865 <sub>[0.844, 0.886]</sub> | 0.744 <sub>[0.704, 0.782]</sub> | 0.876 <sub>[0.848, 0.902]</sub> | 6% | 2833 / 3962 | 723 |
| Hybrid + bge-reranker-base | 0.406 <sub>[0.364, 0.446]</sub> | 0.521 <sub>[0.482, 0.560]</sub> | 0.925 <sub>[0.908, 0.941]</sub> | 0.858 <sub>[0.826, 0.888]</sub> | 0.869 <sub>[0.841, 0.895]</sub> | 4% | 6178 / 7501 | 753 |

**LLM-judged** (the same random 60-question subset for every pipeline, minus each pipeline's abstentions; judge: `mistral:latest`)

| Pipeline | n judged | RAGAS faithfulness | Hallucination rate (RAGAS) | Hallucination rate (Phoenix) | Judge agreement (κ) | Judge errors |
|---|---|---|---|---|---|---|
| BM25 | 50 | 0.44 <sub>[0.31, 0.57]</sub> | 56% <sub>[42, 70]</sub> | 52% <sub>[38, 66]</sub> | 64% (0.28) | 0 / 0 |
| Dense (bge-small, FAISS) | 56 | 0.47 <sub>[0.35, 0.60]</sub> | 50% <sub>[37, 62]</sub> | 48% <sub>[36, 61]</sub> | 70% (0.39) | 0 / 0 |
| Hybrid (RRF) | 55 | 0.42 <sub>[0.29, 0.55]</sub> | 58% <sub>[45, 71]</sub> | 47% <sub>[35, 60]</sub> | 60% (0.21) | 0 / 0 |
| Hybrid + bge-reranker-base | 57 | 0.43 <sub>[0.31, 0.55]</sub> | 56% <sub>[44, 68]</sub> | 53% <sub>[40, 65]</sub> | 68% (0.36) | 0 / 0 |

#### Judge calibration — 40 labelled items (half known-faithful, half known-hallucinated), judge `mistral:latest`

| Judge | Accuracy | Precision (hallucinated) | Recall (hallucinated) | Failed calls |
|---|---|---|---|---|
| RAGAS faithfulness < 0.5 | 0.68 | 0.64 | 0.80 | 0 |
| Phoenix faithfulness | 0.80 | 0.71 | 1.00 | 0 |

<!-- LEADERBOARD:END -->

---

## What's being compared

```
                ┌───────────────┐
  query ──┬───▶ │ BM25 (bm25s)  │ ──┐  top-100
          │     └───────────────┘   │            ┌───────────────────┐     ┌────────────┐
          │                         ├─ fusion ─▶ │ cross-encoder     │ ──▶ │ generator  │ ──▶ answer + cited passages
          │     ┌───────────────┐   │  RRF or    │ rerank (optional) │     │ llama3.2:3b│
          └───▶ │ FAISS (dense) │ ──┘  weighted  └───────────────────┘     └────────────┘
                └───────────────┘                                            │
                                         judges (mistral 7B): RAGAS + Phoenix faithfulness
                     every stage emits OpenTelemetry spans → Arize Phoenix (optional, --trace)
```

| Pipeline | First stage | Rerank |
|---|---|---|
| `bm25` | bm25s, Lucene BM25 (k1 = 1.5, b = 0.75), Snowball stemming, English stopwords | – |
| `dense` | `BAAI/bge-small-en-v1.5`, exact inner-product FAISS index | – |
| `hybrid_rrf` | BM25 ∪ dense top-100, Reciprocal Rank Fusion (k = 60) | – |
| `hybrid_weighted` | same, min-max-normalised score fusion with weights 0.3 / 0.7, **fixed in advance, not tuned on test** | – |
| `hybrid_rerank_minilm` | `hybrid_rrf` | `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 100 |
| `hybrid_rerank_bge` | `hybrid_rrf` | `BAAI/bge-reranker-base` over the top 100 |

Each pipeline is a YAML file in `configs/pipelines/`. Components sit behind one `Retriever` interface,
so a new variant is a new config, not new code.

## Benchmarks and methodology

| Benchmark | What it measures | Size |
|---|---|---|
| **BEIR SciFact** | Retrieval of scientific abstracts for claims. Human relevance labels, no LLM involved. | 5,183 docs / 300 queries |
| **BEIR FiQA-2018** | Retrieval of financial forum answers. Informal, opinionated text, closer to enterprise documents. | 57,638 docs / 648 queries |
| **HotpotQA** (distractor dev) | End-to-end multi-hop QA: retrieve two linked paragraphs, then answer. | 500 questions / 4,948 pooled paragraphs |

**HotpotQA "pooled distractor" corpus.** Each HotpotQA question comes with 2 gold paragraphs and
8 lexically similar distractors. A fixed random sample of 500 questions (seed 42, ids committed in
`configs/eval/hotpotqa_500.ids`) is drawn, and all of their paragraphs are pooled into one corpus. Every question then
retrieves from the full pool, so it competes with its own hard distractors and everyone else's paragraphs.

**Design choices that keep the numbers honest:**

- **Gold-label context metrics, not LLM-estimated ones.** HotpotQA labels which paragraphs are needed, so
  context precision and recall are computed exactly against those labels. RAGAS's LLM-estimated context metrics
  would only add judge noise to a quantity we can measure directly.
- **The judges are calibrated before they're trusted.** Before reporting hallucination rates, both judges
  (RAGAS faithfulness and Phoenix faithfulness) are scored on 40 items with known labels: half are the gold answer,
  half are a planted wrong answer. A judge with poor calibration accuracy makes its hallucination rate a weak signal,
  and the README says so.
- **Two independent judges, with agreement reported** as raw agreement and Cohen's κ.
- **Generator and judge come from different model families** (Llama vs Mistral), which avoids self-grading bias.
- **Confidence intervals everywhere.** Leaderboard means carry 95% bootstrap CIs, and pipeline-vs-pipeline
  claims use paired bootstraps over the same queries (`results/analysis.md`).
- **Abstentions are counted, not hidden.** "I don't know" answers aren't judged for faithfulness. They're reported as their
  own rate, so a pipeline can't look faithful just by refusing to answer.
- **Sequential runs on an idle machine** keep latency columns comparable. The latency sample is the same 100 queries
  for every pipeline.

## Reproducing

```bash
make install                         # .venv + editable install  (pip install -e ".[dev,analysis]" for notebooks)
ollama pull llama3.2:3b && ollama pull mistral   # generator + judge
./scripts/run_all.sh                 # every result in this README (~5 h on an M4, mostly local LLM judging)
```

Or run individual pieces:

```bash
make eval PIPELINE=hybrid_rrf DATASET=fiqa                                 # one retrieval run
rag-eval run-e2e --pipeline configs/pipelines/dense.yaml --limit 20        # quick end-to-end smoke test
rag-eval calibrate-judges                                                  # judge accuracy on labelled items
make leaderboard && python -m rag_eval.analysis                            # rebuild tables + analysis
python scripts/build_notebook.py                                           # re-execute the error-analysis notebook
```

Swapping in a hosted model needs only config changes: `generator`/`judge` in `configs/eval/hotpotqa_500.yaml`. The judges
talk to any OpenAI-compatible endpoint (`base_url`, `api_key`).

**Tracing.** `make trace-ui` starts Phoenix on `localhost:6006`. Then `rag-eval run-e2e ... --trace` exports one trace per
question: `rag.query` → `rag.retrieve` (retrieved doc ids) → `rag.generate` (token counts) → `rag.judge`.

**Every result file records** the config and its hash, git SHA, package versions, hardware and timestamp. End-to-end runs
write per-question records (`results/hotpotqa__*.records.jsonl`) after every question, so long runs can be resumed and
every answer can be inspected.

## Quality gates

- `ci.yml`: ruff, 29 unit tests (metrics checked against hand-computed values, fusion, parsing, calibration
  construction, bootstrap, κ), and a check that the README leaderboard matches the committed results.
- `smoke-eval.yml`: a real BM25 / dense / hybrid eval on 50 SciFact queries that fails the PR if nDCG@10 drops more than
  0.02 below `configs/smoke_baseline.json`. It catches tokenisation, fusion or metric regressions that unit tests can't see.

## Sanity checks against published numbers

These confirm that loaders, retrievers and metrics are wired correctly before any new result is trusted.

| Component | Ours | Published | |
|---|---|---|---|
| BM25 (bm25s), SciFact nDCG@10 | 0.686 | 0.686 (bm25s README); 0.665 (BEIR paper, Anserini) | ✅ |
| bge-small-en-v1.5, SciFact nDCG@10 | 0.713 | 0.720 (MTEB) | ✅ −0.7 |
| bge-small-en-v1.5, FiQA nDCG@10 | 0.404 | 0.403 (MTEB) | ✅ |
| MiniLM-L6 cross-encoder rerank, SciFact nDCG@10 | 0.688 (hybrid top-100 → CE) | 0.688 (BEIR paper, BM25 top-100 → CE) | ✅ |

## Repo layout

```
configs/pipelines/*.yaml      one file per pipeline
configs/eval/*.yaml           benchmark configs (+ hotpotqa_500.ids, the fixed sample)
src/rag_eval/
  data/                       BEIR + HotpotQA loaders → one shared Corpus / Queries / Qrels schema
  retrievers/                 bm25.py, dense_faiss.py (embedding cache), hybrid.py (RRF + weighted)
  rerankers/cross_encoder.py
  generation/ollama.py        grounded generation, JSON-schema structured output, citation validation
  eval/                       retrieval.py, qa_metrics.py, judges.py, calibration.py, stats.py, latency.py
  pipeline.py  e2e.py  tracing.py  analysis.py  cli.py
scripts/                      run_all.sh, build_leaderboard.py, smoke_eval.py, build_notebook.py
results/                      committed result JSON, per-query metrics, per-question records, analysis.md
notebooks/error_analysis.ipynb
```

## Limitations

- **Small local models.** A 3B generator and a 7B judge keep the suite free and reproducible, but they put absolute EM
  and judge accuracy well below what GPT-4-class models reach. Pipeline *comparisons* still hold, because every pipeline uses the same
  generator and judge.
- **LLM-judged metrics are measured on a subset** (60 questions per pipeline), because local judging takes ~40 s per answer. Their CIs
  are correspondingly wide.
- **HotpotQA's pooled corpus is small** (~5k paragraphs) compared with full Wikipedia. It tests ranking among hard distractors,
  not recall at web scale.
- Latencies come from one machine (Apple M4, 16 GB, MPS). Compare them relative to each other, not as absolute values.

## License

MIT
