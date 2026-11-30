@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run install_windows.bat first.
  pause
  exit /b 1
)
echo Checking candidate rankings, train-only median imputation and model export.
.venv\Scripts\python.exe -m pytest -q tests\test_cesr_v09.py
if errorlevel 1 (
  echo CeSR v0.9 checks failed. Read the errors above.
  pause
  exit /b 1
)
echo CeSR v0.9 checks passed.
pause
exit /b 0
