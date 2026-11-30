@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run install_windows.bat first.
    pause
    exit /b 1
)
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "JULIA_NUM_THREADS=1"
".venv\Scripts\python.exe" -m paretosignal.comparison --datasets fitzhugh_nagumo_dv --arms sklearn_only,adaptive_only,flaml_only,pysr_only,pysr_native,paretosignal_full --seeds 42 --budget 60
if errorlevel 1 echo One or more comparisons failed. Check the results and logs.
pause
