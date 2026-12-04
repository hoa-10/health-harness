#!/usr/bin/env bash
# PLAN ablation on the WearableQA test set, local Qwen3.8-27B served by llama-server (thinking off).
#   single     : the lead works alone, no delegation      (never PLAN)
#   force_plan : the lead must delegate before answering  (always PLAN)
# Run ON THE GPU NODE where llama-server runs (not hpc-gw), inside tmux:
#   export PYTHONPATH=~/pydantic2
#   bash eval/hpc/run_plan_ablation.sh                  # all 4,084 questions: single first, then force_plan
#   HPC_LIMIT=300 bash eval/hpc/run_plan_ablation.sh    # a 300-question trial
#   PROTOCOLS=single bash eval/hpc/run_plan_ablation.sh # one protocol only
# Rerun the same command to resume. Results: results/wearableqa/qwen27b_<protocol>[_<limit>].jsonl (+ _report.txt)
set -euo pipefail
cd "$(dirname "$0")/../.."
export HPC_LIMIT="${HPC_LIMIT:-0}"
suffix=$([ "$HPC_LIMIT" = 0 ] && echo "" || echo "_$HPC_LIMIT")
for p in ${PROTOCOLS:-single force_plan}; do
    echo "=== protocol $p ($HPC_LIMIT questions; 0 = all)"
    HPC_PROTOCOL="$p" HPC_RESULTS="qwen27b_${p}${suffix}.jsonl" bash eval/hpc/run_hpc.sh
done
