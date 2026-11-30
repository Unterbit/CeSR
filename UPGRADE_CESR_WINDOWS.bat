@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo CeSR source updates no longer reinstall packages.
echo For a new release, use APPLY_CESR_UPDATE.bat from its Quick Update ZIP.
echo This shortcut now checks your existing environment and opens CeSR.
call "%~dp0launch_windows.bat" %*
exit /b %errorlevel%
