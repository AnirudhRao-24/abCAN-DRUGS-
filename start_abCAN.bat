@echo off
echo =========================================
echo Starting abCAN-DRUGS Servers...
echo =========================================

echo.
echo [1/3] Starting FastAPI Backend (Port 8000)...
start "abCAN-DRUGS Backend" cmd /k "python server.py"

echo.
echo [2/3] Starting Vite Frontend (Port 5173)...
cd frontend
start "abCAN-DRUGS Frontend" cmd /k "npm run dev"

echo.
echo [3/3] Waiting for backend model and Vite dev server to initialize...
set "BACKEND_READY=0"
for /l %%i in (1,1,45) do (
    curl.exe -sf http://127.0.0.1:8000/health >nul 2>&1
    if not errorlevel 1 (
        set "BACKEND_READY=1"
        goto :backend_ready
    )
    timeout /t 1 /nobreak >nul
)
:backend_ready
if "%BACKEND_READY%"=="0" (
    echo [WARN] Backend is still starting up on port 8000; dashboard will connect automatically once ready.
)
timeout /t 1 /nobreak >nul

echo.
echo Launching dashboard in your default browser!
start http://localhost:5173

echo.
echo Setup complete. You can safely close this launch window.
echo (To stop the servers later, simply close their respective terminal windows.)
pause
