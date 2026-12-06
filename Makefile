PY       ?= .venv/bin/python
CLI      ?= .venv/bin/rag-eval
DATASET  ?= scifact
PIPELINE ?= bm25

RETRIEVAL_PIPELINES := bm25 dense hybrid_rrf hybrid_weighted hybrid_rerank_minilm hybrid_rerank_bge
RETRIEVAL_DATASETS  := scifact fiqa
E2E_PIPELINES       := bm25 dense hybrid_rrf hybrid_rerank_bge

.PHONY: install data eval retrieval e2e calibrate leaderboard all test lint smoke trace-ui

install:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

data:
	$(CLI) download --dataset $(DATASET)

## one pipeline on one BEIR dataset
eval:
	$(CLI) run --pipeline configs/pipelines/$(PIPELINE).yaml --eval configs/eval/beir_$(DATASET).yaml --per-query

## every retrieval pipeline on every BEIR dataset (sequential, so latency numbers are clean)
retrieval:
	@for d in $(RETRIEVAL_DATASETS); do $(CLI) download --dataset $$d; \
	  for p in $(RETRIEVAL_PIPELINES); do $(MAKE) --no-print-directory eval PIPELINE=$$p DATASET=$$d; done; done

## end-to-end RAG on HotpotQA (needs a local Ollama with the generator + judge models pulled)
e2e:
	@for p in $(E2E_PIPELINES); do $(CLI) run-e2e --pipeline configs/pipelines/$$p.yaml; done

calibrate:
	$(CLI) calibrate-judges

leaderboard:
	$(PY) scripts/build_leaderboard.py

all: retrieval e2e calibrate leaderboard

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts

smoke:
	$(PY) scripts/smoke_eval.py

## start Phoenix locally, then run e.g. `rag-eval run-e2e --pipeline ... --trace --limit 20`
trace-ui:
	@test -x .cache/phoenix-venv/bin/phoenix || (python3 -m venv .cache/phoenix-venv && .cache/phoenix-venv/bin/pip install -q arize-phoenix "scipy>=1.13,<1.15")
	.cache/phoenix-venv/bin/phoenix serve
