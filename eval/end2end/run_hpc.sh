#!/usr/bin/env bash
# Loop ablation on the HPC against an already-running llama-server (no arguments):
#   export PYTHONPATH=~/pydantic2      # pydantic 2 for the harness (gatrag_env ships pydantic 1)
#   tmux new -s ablation
#   bash eval/end2end/run_hpc.sh
# The served model id, its slot count and per-slot context are read from the server, so the same script works
# for whichever model is loaded (Qwen3.8 27B today). Results: eval/end2end/runs/<timestamp>-local/.
# Resume after a disconnect: ABLATION_RUN_DIR=<that folder name> bash eval/end2end/run_hpc.sh
# Server elsewhere: LOCAL_LLM_BASE_URL=http://<node>:8080/v1 bash eval/end2end/run_hpc.sh
set -euo pipefail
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
export E2E_REQUIRE_MODEL="$LOCAL_LLM_MODEL"            # never reuse answers saved from another model
export ABLATION_WORKERS="${ABLATION_WORKERS:-$SLOTS}"   # one question per server slot
echo "server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | slots $SLOTS | context/slot $CTX"
if [ "$CTX" -gt 0 ] && [ "$CTX" -lt 32768 ]; then
    echo "WARNING: the harness assumes a 32768-token context per slot; restart the server with -c $((32768 * SLOTS))"
fi
PYTHONUNBUFFERED=1 python -u eval/end2end/run_ablation.py 2>&1 | tee -a "eval/end2end/run_hpc.log"
