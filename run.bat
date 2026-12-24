@echo off
setlocal
chcp 65001 >nul
if exist "%~dp0.venv\Scripts\python.exe" (
    powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" -Check >nul 2>&1
    if not errorlevel 1 goto launch
)
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" -SetupOnly
if errorlevel 1 (
    echo Environment setup failed. Review the error above.
    pause
    exit /b 1
)
:launch
"%~dp0.venv\Scripts\python.exe" -I -B "%~dp0scripts\launch.pyw"
if errorlevel 1 (
    echo PCB Evaluation failed to start. Review the error above or run setup_environment.bat.
    pause
    exit /b 1
)
