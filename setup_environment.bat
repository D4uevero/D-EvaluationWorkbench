@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" -SetupOnly
if errorlevel 1 (
    echo Environment setup failed. Review the error above.
    pause
    exit /b 1
)
echo Environment setup completed. Double-click PCB Workbench to start.
pause
