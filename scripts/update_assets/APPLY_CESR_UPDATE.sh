#!/usr/bin/env bash
set -euo pipefail
cesr_update_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: bash APPLY_CESR_UPDATE.sh /path/to/your/existing/CeSR"
  echo "Close CeSR first. Existing dependencies and saved work are preserved."
  exit 0
fi
cesr_update_target="${1:-}"
if [[ -z "$cesr_update_target" && -f "$cesr_update_dir/../app.py" ]]; then
  cesr_update_target="$(cd -- "$cesr_update_dir/.." && pwd)"
fi
if [[ -z "$cesr_update_target" ]]; then
  if [[ ! -t 0 ]]; then
    echo "Pass the path to your existing CeSR folder as the first argument."
    exit 1
  fi
  read -r -p "Existing CeSR folder (contains app.py): " cesr_update_target
fi
if [[ ! -f "$cesr_update_target/app.py" || ! -f "$cesr_update_target/pyproject.toml" ]]; then
  echo "Choose the existing CeSR project folder containing app.py and pyproject.toml."
  exit 1
fi
cesr_update_python="${CESR_PYTHON:-$cesr_update_target/.venv/bin/python}"
if [[ -z "${CESR_PYTHON:-}" && ! -x "$cesr_update_python" ]]; then
  cesr_update_python="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$cesr_update_python" ]] || ! command -v "$cesr_update_python" >/dev/null 2>&1; then
  echo "No existing Python interpreter was found. Set CESR_PYTHON to your CeSR interpreter."
  exit 1
fi
exec "$cesr_update_python" "$cesr_update_dir/apply_update.py" --package "$cesr_update_dir" --target "$cesr_update_target" --launch
