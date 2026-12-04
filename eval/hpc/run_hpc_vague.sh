#!/usr/bin/env bash
# Harness on Vague-QA (390 questions, 20 users) against the llama-server already running on the HPC node:
#   export PYTHONPATH=~/pydantic2      # pydantic 2 for the harness (gatrag_env ships pydantic 1)
#   tmux new -s vague
#   VAGUE_LIMIT=20 bash eval/hpc/run_hpc_vague.sh     # a 20-question trial (types interleaved); drop VAGUE_LIMIT for all 390
# Model id, slot count and per-slot context are read from the server. Results: results/vague_qa/results_qwen27b.jsonl
# (+ _score.txt); rerunning the same command resumes. Server elsewhere: LOCAL_LLM_BASE_URL=http://<node>:8080/v1
set -euo pipefail
cd "$(dirname "$0")/../.."
export LOCAL_LLM_BASE_URL="${LOCAL_LLM_BASE_URL:-http://127.0.0.1:8080/v1}"
export LOCAL_LLM_API_KEY="${LOCAL_LLM_API_KEY:-sk-1}"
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
CTX="${CTX//[^0-9]/}"
export HARNESS_PROVIDER=local LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-$MODEL}"
export LOCAL_LLM_THINKING=off HARNESS_THINKING=off      # Qwen answers directly: no hidden reasoning
export LOCAL_LLM_MAX_PARALLEL="${LOCAL_LLM_MAX_PARALLEL:-$SLOTS}"
export VAGUE_WORKERS="${VAGUE_WORKERS:-$SLOTS}"
export VAGUE_OUT="${VAGUE_OUT:-results/vague_qa/results_qwen27b.jsonl}"
if [ "$CTX" -gt 0 ]; then
    export LOCAL_LLM_CONTEXT="${LOCAL_LLM_CONTEXT:-$CTX}"
fi
echo "server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | slots $SLOTS | context/slot ${LOCAL_LLM_CONTEXT:-32768} | workers $VAGUE_WORKERS | limit ${VAGUE_LIMIT:-all}"
mkdir -p results/vague_qa
PYTHONUNBUFFERED=1 python -u scripts/run_vague_qa.py 2>&1 | tee -a results/vague_qa/run_hpc_vague.log
