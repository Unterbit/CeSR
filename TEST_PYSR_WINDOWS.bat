@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run install_windows.bat first.
  pause
  exit /b 1
)
echo Running a real two-seed PySR / Julia regression and export check.
echo First-time Julia setup and precompilation may take several minutes.
.venv\Scripts\python.exe scripts\verify_pysr.py --seconds 30 --iterations 20
if errorlevel 1 (
  echo PySR check failed. Read the error above and WINDOWS_TROUBLESHOOTING.md.
) else (
  echo PySR check passed. See reports\pysr_verify.
)
pause
