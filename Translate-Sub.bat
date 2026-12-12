@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="" goto :picker
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Translate-Sub.ps1" %*
goto :finish

:picker
powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0Translate-Sub-Picker.ps1"

:finish
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if not defined SUBLOOM_NO_PAUSE pause
endlocal & exit /b %EXIT_CODE%
