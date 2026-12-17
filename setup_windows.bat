@echo off
title Question Generator - first-time setup
cd /d "%~dp0"
echo ============================================================
echo  Automatic Question Generation System - first-time setup
echo ============================================================
echo.

set PY=python
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/
        echo         and tick "Add python.exe to PATH" during installation.
        pause
        exit /b 1
    )
    set PY=py
)

echo [1/4] Creating a virtual environment in the "venv" folder...
%PY% -m venv venv
if errorlevel 1 ( echo [ERROR] Could not create the virtual environment. & pause & exit /b 1 )

call venv\Scripts\activate.bat

echo [2/4] Upgrading pip...
python -m pip install --upgrade pip

echo [3/4] Installing the required packages (this can take several minutes)...
pip install -r requirements.txt
if errorlevel 1 ( echo [ERROR] Package installation failed. See the message above. & pause & exit /b 1 )

echo [4/4] Downloading the NLP models...
python setup_models.py
if errorlevel 1 ( echo [ERROR] Model download failed. & pause & exit /b 1 )

echo.
echo ============================================================
echo  Setup complete! Now double-click run_app.bat to start.
echo ============================================================
pause
