@echo off
REM Setup script for Test Case Generator (Windows)

echo ==========================================
echo    Test Case Generator - Setup Script
echo ==========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.9 or higher from https://python.org
    pause
    exit /b 1
)

echo [INFO] Python found
python --version
echo.

REM Create virtual environment
echo [INFO] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment
    pause
    exit /b 1
)

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo.
echo [INFO] Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)

REM Create directories
echo.
echo [INFO] Creating directories...
if not exist "data\pdfs" mkdir data\pdfs
if not exist "db" mkdir db

REM Success message
echo.
echo ==========================================
echo    Setup Complete!
echo ==========================================
echo.
echo Next steps:
echo   1. Place your PDF test documentation in: data\pdfs\
echo   2. Activate the virtual environment: venv\Scripts\activate
echo   3. Index your documents: python src\main.py ingest
echo   4. Generate test cases: python src\main.py generate "your query"
echo.
echo Or start the web UI:
echo   streamlit run src\app.py
echo.
pause
