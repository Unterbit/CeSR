@echo off
rem Install or update Model Studio without heavyweight optional backends.
call "%~dp0install_windows.bat" core
exit /b %errorlevel%
