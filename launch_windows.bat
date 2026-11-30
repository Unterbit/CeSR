@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
title CeSR 0.16 - Model Studio
set "CESR_RUN_PY=.venv\Scripts\python.exe"
if defined CESR_PYTHON (
    set "CESR_RUN_PY=%CESR_PYTHON%"
    goto check
)
if exist "%CESR_RUN_PY%" goto check
echo CeSR's existing Python environment was not found in this folder.
echo Open the CeSR folder you already use, or set CESR_PYTHON to its Python.
echo For a first installation only, run install_windows.bat core.
pause
exit /b 1

:check
"%CESR_RUN_PY%" scripts\check_runtime.py
if errorlevel 1 (
    pause
    exit /b 1
)
"%CESR_RUN_PY%" app.py %*
if errorlevel 1 (
    echo The interface stopped with an error. Review the message above.
    pause
    exit /b 1
)
exit /b 0
