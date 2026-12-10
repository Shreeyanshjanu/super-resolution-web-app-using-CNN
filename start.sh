#!/usr/bin/env bash
# Launcher for macOS/Linux. Usage: ./start.sh   or   ./start.sh demo
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements-dev.txt
fi
if [ "${1:-}" = "demo" ]; then
  export SRM_DEMO_MODE=1
elif [ ! -f opensr-ldsrs2_v1_0_0.ckpt ]; then
  .venv/bin/python -m scripts.download_model
fi
.venv/bin/python -m scripts.doctor
echo "Open http://127.0.0.1:8000 once the model has loaded."
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
