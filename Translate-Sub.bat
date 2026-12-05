@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0Translate-Sub-Picker.ps1"
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Translate-Sub.ps1" -FilePath "%~1"
)
if errorlevel 1 pause
endlocal
