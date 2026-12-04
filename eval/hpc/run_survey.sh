#!/usr/bin/env bash
# Lead-design ablation with the local Qwen (llama-server already running, as for run_hpc.sh) on a fixed
# 1,000-question stratified sample of WearableQA (eval/hpc/survey_ids.txt, seed 0). The lead always runs its
# tool loop; the specialists keep their own tools in every protocol.
#   plan_only     lead has no measuring tools: it must delegate (plan) the analysis to specialists
#   survey_full   lead has the four survey tools and delegates when it judges it needs to
#   survey        lead has the four survey tools and answers itself (no delegation)
# Usage:
#   HPC_LIMIT=20 bash eval/hpc/run_survey.sh       # quick check on the first 20 questions
#   bash eval/hpc/run_survey.sh                    # all 1,000 (rerunning resumes; finished questions are kept)
#   SURVEY_PROTOCOLS="survey" bash eval/hpc/run_survey.sh
#   SURVEY_ALL=1 bash eval/hpc/run_survey.sh       # extend to all 4,084 (the 1,000 done are kept)
# Other protocols: survey_plan (survey + must delegate), survey_python, survey_no_{level,shape,deviations,relationships}.
# Results: results/wearableqa/survey/<protocol>.jsonl and <protocol>_report.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results/wearableqa/survey
# SURVEY_ALL=1: the whole test set (4,084); questions already in the results file are kept, not rerun
if [ "${SURVEY_ALL:-0}" = 1 ]; then unset HPC_IDS; else export HPC_IDS="$(cat eval/hpc/survey_ids.txt)"; fi
for p in ${SURVEY_PROTOCOLS:-plan_only survey_full survey}; do
    echo "=== $(date '+%F %T') protocol $p ==="
    HPC_PROTOCOL="$p" HPC_RESULTS="survey/$p.jsonl" bash eval/hpc/run_hpc.sh
done
