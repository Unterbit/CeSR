#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PARETOSIGNAL_PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
"$PYTHON" -m pytest -q tests
"$PYTHON" -m pytest -q tests -m requires_flaml
"$PYTHON" -m pytest -q tests -m requires_pysr
"$PYTHON" -m paretosignal.comparison --datasets fitzhugh_nagumo_dv --arms sklearn_only,flaml_only,pysr_only,pysr_native,paretosignal_full --seeds 42 --budget 60 --out comparison_reports/matched_60s
"$PYTHON" -m paretosignal.comparison --datasets ALL --arms sklearn_only --seeds 42 --budget 20 --out comparison_reports/advanced_smoke
"$PYTHON" -m paretosignal.comparison --suite published_benchmarks --datasets feynman_I_16_6,mitdb_nv_small --arms sklearn_only,flaml_only,pysr_only,pysr_native,paretosignal_full --seeds 42 --budget 60 --out comparison_reports/published_smoke
"$PYTHON" -m paretosignal.comparison --suite published_benchmarks --datasets srbench_feynman_II_3_24,pmlb_1027_ESL --arms sklearn_only --seeds 42 --budget 20 --out comparison_reports/published_context
"$PYTHON" scripts/scientific_audit.py --runs comparison_reports/matched_60s
"$PYTHON" scripts/build_result_report.py
