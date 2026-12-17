@echo off
title Question Generator
cd /d "%~dp0"
if not exist venv\Scripts\activate.bat (
    echo The setup has not been run yet. Please double-click setup_windows.bat first.
    pause
    exit /b 1
)
call venv\Scripts\activate.bat
echo Starting the app... your browser will open at http://localhost:8501
echo (Close this window or press Ctrl+C to stop the app.)
streamlit run app.py
pause
