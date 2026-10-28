#!/usr/bin/env bash
# Run (or resume) the end-to-end evaluation with the current `python` (activate your env first),
# against an already-running model server. `--offline` disables literature search only;
# routing still uses Jev, falling back to local Laya when Jev is unavailable.
# Safe to rerun after a disconnect: finished questions are skipped.
#   bash eval/end2end/run_e2e.sh [results-file] [per-category] [run-name]
#   tmux new -s harmness-auto
#   bash eval/end2end/run_e2e.sh ninerouter_auto.jsonl 10000 harmness-auto-4k
set -euo pipefail
cd "$(dirname "$0")/../.."
RESULTS="${1:-results_qwen27b.jsonl}"
PER_CATEGORY="${2:-10}"
RUN_NAME="${3:-${RESULTS%.jsonl}}"
LOG="eval/end2end/${RESULTS%.jsonl}.log"

echo "[$(date --iso-8601=seconds)] [$RUN_NAME] starting/resuming -> $RESULTS" | tee -a "$LOG"
PYTHONUNBUFFERED=1 python -u eval/end2end/eval_e2e.py \
    --results "$RESULTS" --per-category "$PER_CATEGORY" --run-name "$RUN_NAME" --offline \
    2>&1 | tee -a "$LOG"
echo "[$(date --iso-8601=seconds)] [$RUN_NAME] finished" | tee -a "$LOG"
