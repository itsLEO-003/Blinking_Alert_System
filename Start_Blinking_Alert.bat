@echo off
cd /d "%~dp0"
venv\Scripts\python.exe staring_detection.py

if errorlevel 1 (
    echo.
    echo Application encountered an error.
    pause
)