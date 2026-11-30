@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title ParetoSignal v0.5 - Full discovery comparison
if not exist ".venv\Scripts\python.exe" (
 echo Run install_windows.bat first.
 pause
 exit /b 1
)
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
echo ================================================
echo Full discovery test: adaptive + FLAML + PySR
echo ================================================
echo Install all optional dependencies with install_windows.bat first.
echo If FLAML or PySR are unavailable, their skips appear in summary.json.
".venv\Scripts\python.exe" -m paretosignal.workbench_cli run --data benchmarks\quadratic.csv --features x --target target --truth ground_truth_target --backends adaptive,flaml,pysr,sklearn --views auto --adaptive-seconds 60 --adaptive-trials 55 --adaptive-top-k 5 --flaml-seconds 60 --pysr-iterations 50 --pysr-timeout-seconds 90 --out reports\full_discovery_test
if errorlevel 1 (
 echo One or more runs failed; see the traceback above.
) else (
 echo Finished. Open reports\full_discovery_test\seed_42\candidate_comparison.csv
 echo Also inspect adaptive_tuning_trials.csv and summary.json
)
pause
