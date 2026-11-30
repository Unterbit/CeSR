@echo off
setlocal
cd /d "%~dp0"
echo ===== ParetoSignal Python diagnostic =====
echo.
echo Locations of Python commands:
where py 2>nul
where python 2>nul
where python3 2>nul
echo.
echo Installed-version checks:
py --version 2>nul
python --version 2>nul
python3 --version 2>nul
echo.
if exist ".venv\Scripts\python.exe" (
  echo Existing local environment:
  ".venv\Scripts\python.exe" --version
  ".venv\Scripts\python.exe" -m pip --version
) else (
  echo No project environment created yet.
)
echo.
echo Need 64-bit Python 3.11 or 3.12.
echo Official downloads: https://www.python.org/downloads/windows/
echo.
pause
