@echo off
setlocal
chcp 65001 >nul
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo The project .venv is not ready. Run setup_environment.bat first.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -I -B "%~dp0scripts\launch.pyw"
if errorlevel 1 (
    echo PCB Evaluation failed to start. Review the error above or run setup_environment.bat.
    pause
    exit /b 1
)
