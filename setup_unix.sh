#!/usr/bin/env bash
# Install or update CeSR in this folder's environment without deleting it.
set -euo pipefail
cd -- "$(dirname -- "$0")"

cesr_mode="${1:-core}"
cesr_extra=""
case "$cesr_mode" in
  -h|--help|help)
    echo "Usage: bash setup_unix.sh [core|signal|reference|hydra|deep|symbolic|signal-extra|full]"
    echo "Default: core. Optional modes add to the same .venv; they do not remove other extras."
    echo "Compatibility mode full means signal + symbolic, without Hydra or TensorFlow."
    exit 0 ;;
esac
if (( $# > 1 )); then
  echo "Choose one installation mode. Run separate modes to add several optional groups."
  exit 2
fi
case "$cesr_mode" in
  core|--core) ;;
  signal|--signal) cesr_extra="[signal]" ;;
  reference|--reference) cesr_extra="[reference]" ;;
  hydra|--hydra) cesr_extra="[hydra]" ;;
  deep|--deep) cesr_extra="[deep]" ;;
  symbolic|--symbolic) cesr_extra="[symbolic]" ;;
  signal-extra|signal_extra|--signal-extra) cesr_extra="[signal_extra]" ;;
  full|--full) cesr_extra="[signal,symbolic]" ;;
  *) echo "Unknown mode: $cesr_mode. Run bash setup_unix.sh --help for the choices."; exit 2 ;;
esac

echo "CeSR 0.16 - $cesr_mode setup"
echo "Core setup does not download TensorFlow, Torch, Julia, or a language model."
echo "Existing compatible environments and saved work are preserved."
if [[ -e .venv || -L .venv ]]; then
  if [[ ! -x .venv/bin/python ]]; then
    echo "The existing .venv has no usable Unix Python. It has been left unchanged."
    echo "Use a separate project folder or repair that environment before continuing."
    exit 1
  fi
  echo "Reusing this folder's .venv."
else
  cesr_bootstrap=""
  if [[ -n "${CESR_SETUP_PYTHON:-}" ]]; then
    cesr_bootstrap="$CESR_SETUP_PYTHON"
  else
    for cesr_candidate in python3.12 python3.11 python3 python; do
      if command -v "$cesr_candidate" >/dev/null 2>&1 &&
         "$cesr_candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) and sys.maxsize > 2**32 else 1)' >/dev/null 2>&1; then
        cesr_bootstrap="$cesr_candidate"
        break
      fi
    done
  fi
  if [[ -z "$cesr_bootstrap" ]] ||
     ! "$cesr_bootstrap" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) and sys.maxsize > 2**32 else 1)' >/dev/null 2>&1; then
    echo "A 64-bit Python 3.11 or newer is required. Python 3.12 is the validated release version."
    echo "Install Python, or set CESR_SETUP_PYTHON to the interpreter used to create a new .venv."
    exit 1
  fi
  if ! "$cesr_bootstrap" -m venv .venv; then
    echo "Could not create .venv. Check that your Python installation includes the venv module."
    echo "No existing environment or saved work was deleted."
    exit 1
  fi
fi

cesr_install_python=".venv/bin/python"
if ! "$cesr_install_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) and sys.maxsize > 2**32 else 1)'; then
  echo "The existing .venv needs 64-bit Python 3.11 or newer and has been left unchanged."
  echo "Keep it with its old project and use a separate project folder for a new environment."
  exit 1
fi
"$cesr_install_python" --version
if [[ -z "$cesr_extra" ]] &&
   "$cesr_install_python" scripts/check_runtime.py --all >/dev/null 2>&1 &&
   "$cesr_install_python" -c 'import importlib.metadata as m; m.version("cesr-workbench")' >/dev/null 2>&1; then
  echo "The existing core requirements are already satisfied. Package installation was skipped."
elif ! "$cesr_install_python" -m pip install -e ".${cesr_extra}"; then
  echo "Setup could not finish. Read the first package error above."
  echo "Your environment, datasets, and saved runs were not deleted."
  exit 1
fi
if ! "$cesr_install_python" -c 'import fastapi, uvicorn, multipart, numpy, pandas, sklearn, optuna; from PIL import Image; from paretosignal.studio.server import create_app; print("CeSR core ready.")'; then
  echo "The core import check failed. Review the error above before launching."
  exit 1
fi
echo "Setup finished. Start CeSR with: bash launch_unix.sh"
echo "Optional package detection is not a fit check; see docs/INSTALLATION_V16.md."
