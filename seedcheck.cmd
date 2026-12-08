@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
python "%SCRIPT_DIR%seed-of-doubt\scripts\seedcheck.py" %*
exit /b %ERRORLEVEL%
