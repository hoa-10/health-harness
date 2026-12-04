#!/usr/bin/env bash
# One-time, OFFLINE setup of the PHIA baseline environment on the HPC (no internet needed):
#   bash baselines/phia/setup_offline.sh
# Uses the bundled standalone CPython 3.12 for Linux x86_64 (offline/python312, python-build-standalone) and the
# bundled wheels (offline/wheels, manylinux2014 = glibc >= 2.17) to create .venv_phia; run_phia.sh then uses it.
set -euo pipefail
cd "$(dirname "$0")/../.."
BIN=offline/python312/bin
chmod +x "$BIN"/* 2>/dev/null || true          # the zip was made on Windows: restore the executable bits
ln -sf python3.12 "$BIN/python3"
ln -sf python3.12 "$BIN/python"
"$BIN/python3.12" --version
"$BIN/python3.12" -m venv --clear .venv_phia
.venv_phia/bin/python -m pip install --no-index --find-links offline/wheels -r baselines/phia/requirements.txt
PYTHONPATH="$PWD/vendor" .venv_phia/bin/python -c "import pandas, onetwo.agents.react, openai; print('PHIA environment ready:', __import__('sys').version.split()[0])"
