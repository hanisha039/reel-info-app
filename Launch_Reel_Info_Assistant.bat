@echo off
title Reel Info Assistant
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found in %~dp0
    echo Please run:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting Reel Info Assistant at http://localhost:8501 ...
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error.
    pause
)
