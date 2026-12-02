@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo CeSR's Python environment was not found. Run install_windows.bat core first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m forge.dashboard
if errorlevel 1 pause
