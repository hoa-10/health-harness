#!/usr/bin/env bash
# SensorQA-MC (1,412 label-verified questions) end to end against the llama-server already running on the GPU node
# (Qwen3.8 27B, thinking off), every system in turn:
#   1 harness full   2 harness single   3 harness force_plan        (the harness and its plan ablation)
#   4 nodata: the model with the question only   5 direct: the model with the recording in the prompt, no tools
#   6 PHIA   7 PHA                                                    (agent baselines)
# Once, offline (Python 3.12 + every wheel are in the bundle):   bash baselines/phia/setup_offline.sh
# Then on the GPU node, inside tmux:                             bash eval/hpc/run_all_sensorqa.sh
# Rerun the same command after any stop: every step resumes where it was (finished questions are skipped).
#   STEPS="1 2 3"          run only these steps
#   SQA_LIMIT=300          the first 300 questions (kinds interleaved) instead of all, for every step
#   LOCAL_LLM_BASE_URL=http://<node>:8080/v1   a server elsewhere
# Results: results/sensorqa/sqa_qwen27b_<step>_v3.jsonl + _report.txt (PHIA/PHA: phia_qwen27b_v3 / pha_qwen27b_v3;
# v3 = the 8-option set of build_mc.py, comparisons and yes/no with amounts),
# log: results/sensorqa/run_all.log. PHA wants >= 32k tokens of context per slot (llama-server -c = slots x 32768).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results/sensorqa
LOG=results/sensorqa/run_all.log
PY="${PHIA_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x .venv_phia/bin/python ]; then PY=.venv_phia/bin/python; else PY=python; fi
fi
export PHIA_PYTHON="$PY" PHA_PYTHON="$PY"
"$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 'Python 3.12+ needed: run bash baselines/phia/setup_offline.sh once')"
export PYTHONPATH="$PWD/vendor"
export EXTRASENSORY_DIR="$PWD/data/extrasensory_labels"
export LOCAL_LLM_BASE_URL="${LOCAL_LLM_BASE_URL:-http://127.0.0.1:8080/v1}"
export LOCAL_LLM_API_KEY="${LOCAL_LLM_API_KEY:-sk-1}"
host=$("$PY" -c "from urllib.parse import urlparse; print(urlparse('$LOCAL_LLM_BASE_URL').hostname)")
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$host,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
read -r MODEL SLOTS CTX < <("$PY" - <<'EOF'
import json, os, urllib.request
base, key = os.environ["LOCAL_LLM_BASE_URL"].rstrip("/"), os.environ["LOCAL_LLM_API_KEY"]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def get(url):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with opener.open(req, timeout=15) as r:
        return json.load(r)
models = get(f"{base}/models")
ids = [m.get("id") or m.get("model") or m.get("name") for m in models.get("data") or models.get("models") or []]
try:
    props = get(base.removesuffix("/v1") + "/props")
except Exception:
    props = {}
print(ids[0], props.get("total_slots", 1), props.get("default_generation_settings", {}).get("n_ctx", 0))
EOF
)
CTX="${CTX//[^0-9]/}"
export E2E_PROVIDER=local LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-$MODEL}"
export LOCAL_LLM_THINKING=off HARNESS_THINKING=off
export LOCAL_LLM_MAX_PARALLEL="${LOCAL_LLM_MAX_PARALLEL:-$SLOTS}"
if [ "${CTX:-0}" -gt 0 ]; then export LOCAL_LLM_CONTEXT="${LOCAL_LLM_CONTEXT:-$CTX}"; fi
WORKERS="${HPC_WORKERS:-$SLOTS}"
LIMIT="${SQA_LIMIT:-0}"
echo "$(date '+%F %T') | python $("$PY" --version 2>&1) | server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | slots $SLOTS | context/slot $CTX | workers $WORKERS | questions ${LIMIT/#0/all}" | tee -a "$LOG"
if [ "${CTX:-0}" -gt 0 ] && [ "$CTX" -lt 32000 ]; then
    echo "WARNING: $CTX tokens per slot; step 7 (PHA) can need ~30k" | tee -a "$LOG"
fi

harness() {   # $1 = mode, $2 = protocol, $3 = results name
    PYTHONUNBUFFERED=1 "$PY" -u eval/sensorqa/run_sensorqa.py --mode "$1" --protocol "$2" --limit "$LIMIT" \
        --workers "$WORKERS" --inner-parallel 2 --results "$3" 2>&1 | tee -a "$LOG"
}
for step in ${STEPS:-1 2 3 4 5 6 7}; do
    echo "=== $(date '+%F %T') step $step" | tee -a "$LOG"
    case $step in
        1) harness harness full sqa_qwen27b_full_v3.jsonl ;;
        2) harness harness single sqa_qwen27b_single_v3.jsonl ;;
        3) harness harness force_plan sqa_qwen27b_force_plan_v3.jsonl ;;
        4) harness nodata full sqa_qwen27b_nodata_v3.jsonl ;;
        5) harness direct full sqa_qwen27b_direct_v3.jsonl ;;
        6) PHIA_DATASET=sensorqa PHIA_LIMIT="$LIMIT" PHIA_WORKERS="$WORKERS" PHIA_OUT=phia_qwen27b_v3.jsonl \
               bash baselines/phia/run_phia.sh 2>&1 | tee -a "$LOG" ;;
        7) PHA_DATASET=sensorqa PHA_LIMIT="$LIMIT" PHA_WORKERS="$WORKERS" PHA_OUT=pha_qwen27b_v3.jsonl \
               bash baselines/pha/run_pha.sh 2>&1 | tee -a "$LOG" ;;
        *) echo "unknown step $step" ;;
    esac
done
echo "=== $(date '+%F %T') done; reports: results/sensorqa/*_report.txt" | tee -a "$LOG"
