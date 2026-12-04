#!/usr/bin/env bash
# Vague-QA (390 Vietnamese questions, 20 users) end to end against one running Qwen server, every system in turn:
#   1 harness   2 PHIA   3 PHA   4 Codex SDK   5 Antigravity SDK
# All get the same input (the user's daily records up to `today`, the question, 10 options) and must end with
# METRIC / DATE_RANGE / Answer lines; eval/vague_qa/score.py scores answer, metric, time IoU and all-correct.
# Rerun the same command after any stop: finished questions are skipped.
#   STEPS="1 4"   only these steps      VAGUE_LIMIT=40   the first 40 questions (types interleaved)
# Steps 4-5 need: pip install openai-codex google-antigravity mcp   (Codex calls the server's /v1/responses)
# Results: results/vague_qa/{harness,phia,pha,codex,antigravity}_qwen27b_vague.jsonl + _score.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results/vague_qa
LOG=results/vague_qa/run_all.log
PY="${PHIA_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x .venv_phia/bin/python ]; then PY=.venv_phia/bin/python; else PY=python; fi
fi
export PHIA_PYTHON="$PY" PHA_PYTHON="$PY"
export PYTHONPATH="$PWD/vendor"
export LOCAL_LLM_BASE_URL="${LOCAL_LLM_BASE_URL:-http://127.0.0.1:8080/v1}"
export LOCAL_LLM_API_KEY="${LOCAL_LLM_API_KEY:-sk-1}"
export LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-qwen3.8-27b}"
export E2E_PROVIDER=local HARNESS_PROVIDER=local LOCAL_LLM_THINKING=off HARNESS_THINKING=off
WORKERS="${HPC_WORKERS:-4}"
LIMIT="${VAGUE_LIMIT:-0}"
export LOCAL_LLM_MAX_PARALLEL="${LOCAL_LLM_MAX_PARALLEL:-$WORKERS}"
echo "$(date '+%F %T') | server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | workers $WORKERS | questions ${LIMIT/#0/all}" | tee -a "$LOG"

sdk() {   # $1 = codex_sdk | antigravity_sdk
    PYTHONUNBUFFERED=1 QWEN_BASE_URL="$LOCAL_LLM_BASE_URL" QWEN_API_KEY="$LOCAL_LLM_API_KEY" QWEN_MODEL="$LOCAL_LLM_MODEL" \
        SDK_AGENT_BACKEND=local SDK_AGENT_API_KEYS= BENCHMARK_SDKS="$1" SDK_WORKERS="$WORKERS" VAGUE_LIMIT="$LIMIT" \
        SDK_CONTEXT_WINDOW="${LOCAL_LLM_CONTEXT:-32768}" "$PY" -u baselines/sdk/run_sdk_vague.py 2>&1 | tee -a "$LOG"
}
for step in ${STEPS:-1 2 3 4 5}; do
    echo "=== $(date '+%F %T') step $step" | tee -a "$LOG"
    case $step in
        1) PYTHONUNBUFFERED=1 VAGUE_OUT=results/vague_qa/harness_qwen27b_vague.jsonl VAGUE_WORKERS="$WORKERS" \
               VAGUE_LIMIT="$LIMIT" "$PY" -u scripts/run_vague_qa.py 2>&1 | tee -a "$LOG" ;;
        2) PHIA_DATASET=vague_qa PHIA_LIMIT="$LIMIT" PHIA_WORKERS="$WORKERS" PHIA_OUT=phia_qwen27b_vague.jsonl \
               bash baselines/phia/run_phia.sh 2>&1 | tee -a "$LOG" ;;
        3) PHA_DATASET=vague_qa PHA_LIMIT="$LIMIT" PHA_WORKERS="$WORKERS" PHA_OUT=pha_qwen27b_vague.jsonl \
               bash baselines/pha/run_pha.sh 2>&1 | tee -a "$LOG" ;;
        4) sdk codex_sdk ;;
        5) sdk antigravity_sdk ;;
        *) echo "unknown step $step" ;;
    esac
done
echo "=== $(date '+%F %T') done; scores: results/vague_qa/*_score.txt" | tee -a "$LOG"
for f in results/vague_qa/*_qwen27b_vague_score.txt; do [ -f "$f" ] && { echo "--- $f"; head -8 "$f"; }; done | tee -a "$LOG"
