#!/usr/bin/env bash
# PHA (Personal Health Agent, Nature 2026) baseline on WearableQA against the llama-server already running on the HPC
# node (Qwen3.8 27B, thinking off). Same offline environment as PHIA; once:
#   bash baselines/phia/setup_offline.sh
# Then ON THE GPU NODE where llama-server runs (not hpc-gw), inside tmux, from any conda env:
#   bash baselines/pha/run_pha.sh                    # a 2-question test
#   PHA_LIMIT=300 bash baselines/pha/run_pha.sh      # the 300-question sample (same ids as the ablations)
#   PHA_LIMIT=0 bash baselines/pha/run_pha.sh        # all 4,084
# Rerun the same command to resume. Results: results/wearableqa/pha_qwen27b.jsonl (+ _report.txt), log run_pha.log,
# PHA's own log of each question in results/wearableqa/pha_logs/<id>.log
# Server elsewhere: LOCAL_LLM_BASE_URL=http://<node>:8080/v1 bash baselines/pha/run_pha.sh
# The domain expert's ReAct prompt is ~15k tokens and grows per step: give each slot >= 32k context
# (llama-server -c = slots x 32768).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PHA_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x .venv_phia/bin/python ]; then PY=.venv_phia/bin/python; else PY=python; fi
fi
"$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else \"Python 3.12+ needed (onetwo); this is \" + sys.version.split()[0] + \": run bash baselines/phia/setup_offline.sh once\")"
mkdir -p results/wearableqa
export PYTHONPATH="$PWD/vendor"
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
if [ "${CTX:-0}" -gt 0 ] && [ "$CTX" -lt 32000 ]; then
    echo "WARNING: $CTX tokens of context per slot; PHA's domain expert can need ~30k (restart llama-server with -c = slots x 32768)"
fi
export LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-$MODEL}"
if [ -z "${PHA_EXTRA_BODY:-}" ]; then
    export PHA_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
fi
export PHA_WORKERS="${PHA_WORKERS:-$SLOTS}"
export PHA_LIMIT="${PHA_LIMIT:-2}"
export PHA_OUT="${PHA_OUT:-pha_qwen27b.jsonl}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
echo "python $("$PY" --version 2>&1) | server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | slots $SLOTS | context/slot $CTX | workers $PHA_WORKERS | limit $PHA_LIMIT (0 = all)"
PYTHONUNBUFFERED=1 "$PY" -u baselines/pha/pha_wearableqa.py 2>&1 | tee -a results/wearableqa/run_pha.log
