@echo off
setlocal EnableExtensions DisableDelayedExpansion
title CeSR - Source update, no reinstall
set "CESR_UPDATE_TARGET=%~1"
if /I "%CESR_UPDATE_TARGET%"=="--help" goto usage
if defined CESR_UPDATE_TARGET goto target_ready
echo Close the existing CeSR terminal before applying this update.
echo Select the CeSR folder you already use. Its Python environment will be reused.
for /f "usebackq delims=" %%I in (`powershell.exe -NoProfile -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = 'Select your existing CeSR folder containing app.py'; $d.ShowNewFolderButton = $false; if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::WriteLine($d.SelectedPath) }"`) do set "CESR_UPDATE_TARGET=%%I"
if not defined CESR_UPDATE_TARGET (
    echo Update cancelled. No application files were changed.
    pause
    exit /b 1
)

:target_ready
if not exist "%CESR_UPDATE_TARGET%\app.py" goto wrong_folder
if not exist "%CESR_UPDATE_TARGET%\pyproject.toml" goto wrong_folder
set "CESR_UPDATE_PY=%CESR_UPDATE_TARGET%\.venv\Scripts\python.exe"
if defined CESR_PYTHON set "CESR_UPDATE_PY=%CESR_PYTHON%"
if exist "%CESR_UPDATE_PY%" goto run_environment
if defined CESR_PYTHON (
    echo The interpreter selected by CESR_PYTHON was not found.
    goto failed
)
where py >nul 2>&1
if not errorlevel 1 goto run_launcher
where python >nul 2>&1
if not errorlevel 1 goto run_python
echo No existing Python interpreter was found in the selected folder.
echo Choose the original CeSR folder containing .venv, or set CESR_PYTHON.
goto failed

:run_environment
"%CESR_UPDATE_PY%" "%~dp0apply_update.py" --package "%~dp0." --target "%CESR_UPDATE_TARGET%" --launch
goto finished
:run_launcher
py -3 "%~dp0apply_update.py" --package "%~dp0." --target "%CESR_UPDATE_TARGET%" --launch
goto finished
:run_python
python "%~dp0apply_update.py" --package "%~dp0." --target "%CESR_UPDATE_TARGET%" --launch
goto finished

:finished
if errorlevel 1 goto failed
exit /b 0
:wrong_folder
echo Select the existing CeSR project folder containing app.py and pyproject.toml.
:failed
echo No packages were installed by this update. Read the specific message above.
pause
exit /b 1
:usage
echo Extract the complete update ZIP, close CeSR, and double-click this file.
echo Or run: APPLY_CESR_UPDATE.bat "C:\Path\To\Your\Existing\CeSR"
exit /b 0
