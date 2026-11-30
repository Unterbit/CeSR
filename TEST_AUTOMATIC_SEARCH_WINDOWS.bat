@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title ParetoSignal v0.5 - Adaptive synthetic dataset tests
if not exist ".venv\Scripts\python.exe" (
 echo No Python virtual environment found. Run install_windows.bat first.
 pause
 exit /b 1
)
set "PY=.venv\Scripts\python.exe"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
echo =========================================================
echo  ParetoSignal v0.5 - Synthetic model discovery smoke tests
 echo =========================================================
echo.
echo Test 1/3: Quadratic - adaptive search vs FIXED benchmarks
"%PY%" -m paretosignal.workbench_cli run --data benchmarks\quadratic.csv --target target --truth ground_truth_target --features x --task regression --backends adaptive,sklearn --views auto --adaptive-seconds 45 --adaptive-trials 40 --adaptive-top-k 5 --repeat 1 --out reports\adaptive_demo\quadratic
if errorlevel 1 goto failed
echo.
echo Test 2/3: FitzHugh-Nagumo - adaptive search vs FIXED baselines
"%PY%" -m paretosignal.workbench_cli run --data advanced_benchmarks\fitzhugh_nagumo_dv.csv --features v,w --groups trajectory_id --target target --truth ground_truth_target --task regression --backends adaptive,sklearn --views auto --adaptive-seconds 45 --adaptive-trials 40 --adaptive-top-k 5 --repeat 1 --out reports\adaptive_demo\fitzhugh
if errorlevel 1 goto failed
echo.
echo Test 3/3: EMG windows - automatic signal analysis and classification
"%PY%" -m paretosignal.workbench_cli run --data advanced_benchmarks\emg_inspired_windows.csv --groups subject_id --target target --task classification --backends adaptive --views auto --input-kind signal_window --adaptive-seconds 45 --adaptive-trials 35 --adaptive-top-k 5 --repeat 1 --out reports\adaptive_demo\emg
if errorlevel 1 goto failed
echo.
echo SUCCESS. Open the reports\adaptive_demo folder to see:
echo   summary.json, candidate_comparison.csv,
echo   adaptive_tuning_trials.csv, adaptive_search_summary.json,
echo   test_predictions.csv, and selected_model.joblib.
echo Then launch_windows.bat for the GUI and optional FLAML/PySR runs.
pause
exit /b 0
:failed
echo.
echo ERROR: a smoke test failed. See the traceback above.
pause
exit /b 1
