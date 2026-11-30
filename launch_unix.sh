#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
cesr_run_python="${CESR_PYTHON:-.venv/bin/python}"
if ! command -v "$cesr_run_python" >/dev/null 2>&1; then
  echo "CeSR's Python interpreter was not found: $cesr_run_python"
  echo "Open your existing CeSR folder, or set CESR_PYTHON to its Python interpreter."
  echo "For a first installation only: bash setup_unix.sh core"
  exit 1
fi
if ! "$cesr_run_python" scripts/check_runtime.py; then
  exit 1
fi
exec "$cesr_run_python" app.py "$@"
