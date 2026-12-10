@echo off
REM One-click launcher for Satellite SRM on Windows.
REM First run: creates .venv, installs dependencies and downloads the model (~1.1 GB).
REM Later runs: starts the server and opens http://127.0.0.1:8000 in your browser.
REM Pass "demo" to try the UI without the model:  start.bat demo
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment...
    where py >nul 2>nul
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3.13 -m venv .venv 2>nul || py -3 -m venv .venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [error] Could not create .venv. Install Python 3.13 from python.org and tick "Add to PATH".
        pause & exit /b 1
    )
    echo [setup] Installing dependencies - this takes a few minutes...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt || (echo [error] pip install failed. & pause & exit /b 1)
)

if /i "%~1"=="demo" (
    set SRM_DEMO_MODE=1
    echo [info] Demo mode: bicubic stand-in, no model needed.
) else (
    if not exist "opensr-ldsrs2_v1_0_0.ckpt" (
        echo [setup] Downloading the LDSR-S2 checkpoint, about 1.1 GB...
        ".venv\Scripts\python.exe" -m scripts.download_model || (echo [error] Download failed. & pause & exit /b 1)
    )
)

".venv\Scripts\python.exe" -m scripts.doctor
if errorlevel 1 (
    echo.
    echo [error] Fix the problems above, then run start.bat again.
    pause & exit /b 1
)

echo.
echo [run] Starting Satellite SRM. Loading the model takes about 20 seconds.
echo [run] Your browser opens at http://127.0.0.1:8000 - close this window to stop.
start "" /b cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
pause
