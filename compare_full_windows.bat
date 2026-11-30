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
echo This comparison can take a long time: 4 datasets x 10 seeds x 5 arms.
echo Run compare_smoke_windows.bat first to verify dependencies and end-to-end execution.
".venv\Scripts\python.exe" -m paretosignal.comparison --datasets lorenz_dz,fitzhugh_nagumo_dv,van_der_pol_dw,emg_inspired_windows --arms sklearn_only,flaml_only,pysr_only,pysr_native,paretosignal_full --seeds 42,43,44,45,46,47,48,49,50,51 --budget 180
if errorlevel 1 echo One or more comparisons failed. Check the results and logs.
pause
