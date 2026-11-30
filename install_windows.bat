@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
title CeSR 0.16 - Initial setup or optional models

set "CESR_INSTALL_EXTRA="
set "CESR_INSTALL_MODE=%~1"
if not defined CESR_INSTALL_MODE set "CESR_INSTALL_MODE=core"
if /I "%CESR_INSTALL_MODE%"=="--help" goto usage
if /I "%CESR_INSTALL_MODE%"=="-h" goto usage
if /I "%CESR_INSTALL_MODE%"=="help" goto usage
if not "%~2"=="" goto bad_mode
if /I "%CESR_INSTALL_MODE%"=="core" goto mode_ready
if /I "%CESR_INSTALL_MODE%"=="signal" (
    set "CESR_INSTALL_EXTRA=[signal]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="reference" (
    set "CESR_INSTALL_EXTRA=[reference]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="hydra" (
    set "CESR_INSTALL_EXTRA=[hydra]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="deep" (
    set "CESR_INSTALL_EXTRA=[deep]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="symbolic" (
    set "CESR_INSTALL_EXTRA=[symbolic]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="signal-extra" (
    set "CESR_INSTALL_EXTRA=[signal_extra]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="signal_extra" (
    set "CESR_INSTALL_EXTRA=[signal_extra]"
    goto mode_ready
)
if /I "%CESR_INSTALL_MODE%"=="full" (
    rem Preserve the established meaning of this installer argument.
    set "CESR_INSTALL_EXTRA=[signal,symbolic]"
    goto mode_ready
)
goto bad_mode

:mode_ready
echo.
echo CeSR 0.16 - %CESR_INSTALL_MODE% setup
echo Existing compatible environments and saved work are preserved.
echo Core setup does not download TensorFlow, Torch, Julia, or a language model.
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3,11) and sys.maxsize > 2**32 else 1)" >nul 2>&1
    if errorlevel 1 goto wrong_venv
    echo Reusing this folder's .venv.
    goto venv_ready
)
if exist ".venv" goto wrong_venv
call :try_interpreter py -3.12
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
call :try_interpreter py -3.11
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
call :try_interpreter py -3
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
call :try_interpreter python
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
call :try_interpreter python3
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
call :try_interpreter "%LocalAppData%\Programs\Python\Python312\python.exe"
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
call :try_interpreter "%LocalAppData%\Programs\Python\Python311\python.exe"
if not errorlevel 1 goto venv_ready
if exist ".venv" goto incomplete_venv
goto missing_python

:venv_ready
set "CESR_INSTALL_PY=.venv\Scripts\python.exe"
"%CESR_INSTALL_PY%" --version
if errorlevel 1 goto fail
if /I "%CESR_INSTALL_MODE%"=="core" (
    "%CESR_INSTALL_PY%" scripts\check_runtime.py --all >nul 2>&1
    if not errorlevel 1 (
        "%CESR_INSTALL_PY%" -c "import importlib.metadata as m; m.version('cesr-workbench')" >nul 2>&1
        if not errorlevel 1 goto core_already_ready
    )
)
"%CESR_INSTALL_PY%" -m pip install -e ".%CESR_INSTALL_EXTRA%"
if errorlevel 1 goto fail
goto verify_core

:core_already_ready
echo The existing core requirements are already satisfied. Package installation was skipped.

:verify_core
"%CESR_INSTALL_PY%" -c "import fastapi, uvicorn, multipart, numpy, pandas, sklearn, optuna; from PIL import Image; from paretosignal.studio.server import create_app; print('CeSR core ready.')"
if errorlevel 1 goto fail
echo.
echo Setup finished. Double-click START_CESR_WINDOWS.bat.
echo Optional package detection is not a fit check. See docs\INSTALLATION_V16.md.
echo.
pause
exit /b 0

:missing_python
echo A 64-bit Python 3.11 or newer installation was not found.
echo Python 3.12 is the validated release version.
echo Download Python from https://www.python.org/downloads/windows/
echo Then run this script again.
pause
exit /b 1

:wrong_venv
echo The existing .venv has no compatible Windows Python interpreter.
echo It has been left unchanged. CeSR requires 64-bit Python 3.11 or newer.
echo Keep this environment with its old project and use a separate project folder,
echo or repair it deliberately before continuing.
pause
exit /b 1

:incomplete_venv
echo Python could not finish creating .venv. Read the interpreter error above.
echo The incomplete folder has been left in place for inspection.
pause
exit /b 1

:fail
echo Setup could not finish. The specific error is shown above.
echo Your environment, datasets, and saved runs were not deleted.
pause
exit /b 1

:bad_mode
echo Choose one supported installation mode. No environment changes were made.
call :print_usage
exit /b 2

:usage
call :print_usage
exit /b 0

:print_usage
echo Usage: install_windows.bat [core^|signal^|reference^|hydra^|deep^|symbolic^|signal-extra^|full]
echo Default: core. Run separate modes to add several optional groups to the same .venv.
echo Compatibility mode full means signal + symbolic, without Hydra or TensorFlow.
exit /b 0

:try_interpreter
setlocal
set "CESR_TRY_EXE=%~1"
set "CESR_TRY_ARG=%~2"
"%CESR_TRY_EXE%" %CESR_TRY_ARG% -c "import sys; sys.exit(0 if sys.version_info >= (3,11) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if errorlevel 1 (endlocal & exit /b 1)
"%CESR_TRY_EXE%" %CESR_TRY_ARG% -m venv .venv
if errorlevel 1 (endlocal & exit /b 1)
endlocal & exit /b 0
