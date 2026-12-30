#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

echo "Starting Heuristic-JEPA 3D Pure-Vision Dual-Arm Playground..."
exec "$PY" -m mj_demo.playground_server --open-browser "$@"
