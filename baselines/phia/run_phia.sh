#!/usr/bin/env bash
# PHIA baseline on WearableQA against the llama-server already running on the HPC node (Qwen3.8 27B, thinking off).
# Once, offline (the bundle carries Python 3.12 and every wheel; no conda, no internet):
#   bash baselines/phia/setup_offline.sh
# Then ON THE GPU NODE where llama-server runs (not hpc-gw), inside tmux, from any conda env:
#   bash baselines/phia/run_phia.sh                    # a 2-question test
#   PHIA_LIMIT=300 bash baselines/phia/run_phia.sh     # the 300-question sample (same ids as the ablations)
#   PHIA_LIMIT=0 bash baselines/phia/run_phia.sh       # all 4,084
# Rerun the same command to resume. Results: results/wearableqa/phia_qwen27b.jsonl (+ _report.txt), log run_phia.log
# Server elsewhere: LOCAL_LLM_BASE_URL=http://<node>:8080/v1 bash baselines/phia/run_phia.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
# the bundled environment when set up, else whatever python is active (it must be >= 3.12: onetwo)
PY="${PHIA_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x .venv_phia/bin/python ]; then PY=.venv_phia/bin/python; else PY=python; fi
fi
"$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else \"Python 3.12+ needed (onetwo); this is \" + sys.version.split()[0] + \": run bash baselines/phia/setup_offline.sh once\")"
mkdir -p results/wearableqa
# onetwo ships in vendor/; any other PYTHONPATH (e.g. ~/pydantic2, built for Python 3.10) is dropped on purpose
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
export PHIA_BACKEND=chat LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-$MODEL}"
# thinking off, as for the harness (the server already runs --reasoning off; this also covers one that does not)
if [ -z "${PHIA_EXTRA_BODY:-}" ]; then
    export PHIA_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
fi
export PHIA_WORKERS="${PHIA_WORKERS:-$SLOTS}"
export PHIA_LIMIT="${PHIA_LIMIT:-2}"
export PHIA_OUT="${PHIA_OUT:-phia_qwen27b.jsonl}"
echo "python $("$PY" --version 2>&1) | server $LOCAL_LLM_BASE_URL | model $LOCAL_LLM_MODEL | slots $SLOTS | context/slot $CTX | workers $PHIA_WORKERS | limit $PHIA_LIMIT (0 = all)"
PYTHONUNBUFFERED=1 "$PY" -u baselines/phia/phia_wearableqa.py 2>&1 | tee -a results/wearableqa/run_phia.log
