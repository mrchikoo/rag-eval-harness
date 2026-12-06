#!/usr/bin/env bash
# Full reproducible run: every retrieval pipeline on every BEIR dataset, the end-to-end
# HotpotQA eval, judge calibration, then the leaderboard + analysis. Run on an otherwise idle
# machine; everything is sequential so latency numbers are not contaminated.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
make retrieval
make e2e
make calibrate
make leaderboard
.venv/bin/python -m rag_eval.analysis
echo "ALL DONE"
