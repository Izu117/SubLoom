@echo off
setlocal EnableExtensions
chcp 65001 >nul
title SubLoom - 1-Click Installer
cd /d "%~dp0"

if not exist "%~dp0setup.ps1" (
    echo [ERROR] setup.ps1 not found in "%~dp0".
    echo Please extract the complete SubLoom folder before running Install.bat.
    echo.
    if not defined SUBLOOM_NO_PAUSE pause
    exit /b 1
)

where powershell >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Windows PowerShell was not found in PATH.
    echo.
    if not defined SUBLOOM_NO_PAUSE pause
    exit /b 1
)

REM Forward explicit CLI arguments directly to setup.ps1 (e.g. Install.bat -Lite)
if not "%~1"=="" goto :explicit

echo ==========================================================
echo   SubLoom v1.3.0 Installer (Windows 10 / 11 x64)
echo   Live AI Subtitles (JA / KO / ZH / EN -^> 11 Languages)
echo   Auto-detects NVIDIA GPUs and no-GPU laptops
echo ==========================================================
echo.
echo Select installation mode:
echo   [1] Full Install (Live Overlay + Offline Video/SRT Pipeline) [Recommended]
echo   [2] Live-Only Install (Smaller download - Live Browser Overlay only)
echo   [0] Lite Install (CPU Whisper + Free Google Translate)
echo.
set "INSTALL_MODE="
set /p "INSTALL_MODE=Choose 0, 1, or 2 [default 1]: "

set "EXTRA_ARGS="
if "%INSTALL_MODE%"=="0" (
    set "EXTRA_ARGS=-Lite"
) else if "%INSTALL_MODE%"=="2" (
    set "EXTRA_ARGS=-LiveOnly"
    echo.
    echo [Install] Selected: Live-Only Install
) else (
    echo.
    echo [Install] Selected: Full Install
)

echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
goto :finish

:explicit
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

:finish
echo.
if "%EXIT_CODE%"=="0" (
    echo ==========================================================
    echo   SubLoom is ready!
    echo   - Double-click SubLoomTray.exe to launch the live server
    echo     Dashboard: http://127.0.0.1:8766
    echo   - Load the "Extension" folder in chrome://extensions
    echo ==========================================================
) else (
    echo ==========================================================
    echo   Setup exited with code %EXIT_CODE%.
    echo   Review the messages above or open an issue on GitHub.
    echo ==========================================================
)
echo.
if not defined SUBLOOM_NO_PAUSE pause
endlocal & exit /b %EXIT_CODE%
