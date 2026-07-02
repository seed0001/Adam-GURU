@echo off
REM Launcher batch file for Adam GURU bots
REM Starts both Adam bot and Music bot simultaneously

echo ============================================================
echo Adam GURU Bot Launcher
echo ============================================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.10+ and try again
    pause
    exit /b 1
)

echo Starting both bots...
echo.
echo Press Ctrl+C to stop both bots
echo ============================================================
echo.

REM Start both bots in separate windows
start "Adam Bot" python adam.py
timeout /t 2 /nobreak >nul
start "Music Bot" python bella.py

echo.
echo Both bots have been launched in separate windows.
echo Close this window or press any key to exit (bots will continue running).
pause
