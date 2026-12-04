#!/usr/bin/env bash
# Harness on the WearableQA test set against the llama-server already running on the HPC node (no arguments):
#   export PYTHONPATH=~/pydantic2      # pydantic 2 for the harness (gatrag_env ships pydantic 1)
#   tmux new -s harness
#   HPC_LIMIT=300 bash eval/hpc/run_hpc.sh     # a 300-question trial; drop HPC_LIMIT for all 4,084
# The served model id, its slot count and per-slot context are read from the server, so the same script works
# for whichever model is loaded (Qwen3.8 27B today). Results: results/wearableqa/hpc_harness_qwen27b.jsonl;
# rerunning the same command resumes. HPC_MODE=ablation runs the loop ablation (run_ablation.py) instead.
# Server elsewhere: LOCAL_LLM_BASE_URL=http://<node>:8080/v1 bash eval/hpc/run_hpc.sh
set -euo pipefail
mkdir -p "$(dirname "$0")/../../results/wearableqa"
cd "$(dirname "$0")/../.."
export LOCAL_LLM_BASE_URL="${LOCAL_LLM_BASE_URL:-http://127.0.0.1:8080/v1}"
export LOCAL_LLM_API_KEY="${LOCAL_LLM_API_KEY:-sk-1}"
# the model server is node-local: keep it away from the cluster's HTTP proxy (Jev routing still uses it)
host=$(python -c "from urllib.parse import urlparse; print(urlparse('$LOCAL_LLM_BASE_URL').hostname)")
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$host,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

read -r MODEL SLOTS CTX < <(python - <<'EOF'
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
CTX="${CTX//[^0-9]/}"   # keep digits only (Windows Python ends the line with a carriage return)
export E2E_PROVIDER=local LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-$MODEL}"
export LOCAL_LLM_THINKING=off HARNESS_THINKING=off      # Qwen answers directly: no hidden reasoning on any call
export E2E_REQUIRE_MODEL="$LOCAL_LLM_MODEL"            # never reuse answers saved from another model
export LOCAL_LLM_MAX_PARALLEL="${LOCAL_LLM_MAX_PARALLEL:-$SLOTS}"   # requests in flight = server slots
WORKERS="${HPC_WORKERS:-$(( SLOTS < 5 ? SLOTS : 5 ))}"             # questions at once (eval_e2e allows 1-5)
echo "server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | slots $SLOTS | context/slot $CTX | workers $WORKERS"
if [ "$CTX" -gt 0 ]; then
    export LOCAL_LLM_CONTEXT="${LOCAL_LLM_CONTEXT:-$CTX}"   # the agents compact their context to fit the server's slot
fi
echo "context used by the harness: ${LOCAL_LLM_CONTEXT:-32768} tokens per request"
if [ "${HPC_MODE:-bench}" = ablation ]; then
    export ABLATION_WORKERS="${ABLATION_WORKERS:-$WORKERS}"
    PYTHONUNBUFFERED=1 python -u eval/end2end/run_ablation.py 2>&1 | tee -a "results/wearableqa/run_hpc.log"
    exit
fi
# Whole test set (or HPC_LIMIT questions, categories interleaved), harness mode; rerun the same command to resume.
PYTHONUNBUFFERED=1 python -u eval/end2end/eval_e2e.py --modes "${HPC_MODES:-harness}" --per-category 100000 \
    --limit "${HPC_LIMIT:-0}" ${HPC_IDS:+--ids "$HPC_IDS"} --protocol "${HPC_PROTOCOL:-full}" --workers "$WORKERS" --inner-parallel 2 \
    --results "${HPC_RESULTS:-hpc_harness_qwen27b.jsonl}" 2>&1 | tee -a "results/wearableqa/run_hpc.log"
