@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run install_windows.bat first.
  pause
  exit /b 1
)
echo Testing signal views, outer-fold evaluation and equation-search adapter.
echo The optional catch22 test is skipped when pycatch22 is not installed.
.venv\Scripts\python.exe -m pytest -q tests\test_cesr_v10.py
if errorlevel 1 (
  echo CeSR v0.10 checks failed. Read the messages above.
  pause
  exit /b 1
)
echo CeSR v0.10 checks passed.
pause
exit /b 0
