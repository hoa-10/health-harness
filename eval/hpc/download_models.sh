#!/usr/bin/env bash
# Download the GGUF backbones for the extra runs on a slow, unstable link (run on the gateway, inside tmux):
#   tmux new -s dl
#   MODEL_DIR=/work/20010707/SAM_Xray_shared/model bash eval/hpc/download_models.sh
#   GEMMA_FILE=gemma-4-26B-A4B-it-UD-IQ4_XS.gguf bash eval/hpc/download_models.sh   # smaller Gemma quant
# Every download resumes where it stopped (rerun the same command after a disconnect) and retries forever.
# GGUF files are already compressed: do not zip them. The checksum is compared with the one Hugging Face lists.
set -uo pipefail
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
GEMMA_FILE="${GEMMA_FILE:-gemma-4-26B-A4B-it-UD-Q4_K_M.gguf}"
mkdir -p "$MODEL_DIR" && cd "$MODEL_DIR" || exit 1

FILES=(
  "unsloth/gemma-4-26B-A4B-it-GGUF $GEMMA_FILE"
  "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
)

fetch() {   # repo file: resumable, endless retries; aria2c (8 connections) when available, else curl
    local url="https://huggingface.co/$1/resolve/main/$2"
    if command -v aria2c >/dev/null; then
        until aria2c -c -x 8 -s 8 -k 10M --max-tries=0 --retry-wait=10 --timeout=60 \
                     --file-allocation=none -o "$2" "$url"; do sleep 10; done
    else
        until curl -L -C - --retry 1000 --retry-delay 10 --retry-all-errors --connect-timeout 30 \
                   -o "$2" "$url"; do sleep 10; done
    fi
}

expected_sha() {   # the sha256 Hugging Face lists for this file (git-lfs oid), empty if unreachable
    curl -s --max-time 60 -X POST "https://huggingface.co/api/models/$1/paths-info/main" \
         -d "paths=$2" 2>/dev/null | grep -o '"oid":"[0-9a-f]\{64\}"' | head -1 | cut -d'"' -f4
}

for entry in "${FILES[@]}"; do
    read -r repo file <<<"$entry"
    echo "=== $(date '+%F %T') $file"
    fetch "$repo" "$file"
    want=$(expected_sha "$repo" "$file")
    have=$(sha256sum "$file" | cut -d' ' -f1)
    if [ -z "$want" ]; then
        echo "downloaded $(du -h "$file" | cut -f1); expected checksum not reachable, local sha256: $have"
    elif [ "$want" = "$have" ]; then
        echo "OK  $file ($(du -h "$file" | cut -f1)), sha256 matches"
    else
        echo "BAD $file: sha256 $have, expected $want -> delete it and rerun"; exit 1
    fi
done
ls -lh "$MODEL_DIR"/*.gguf
