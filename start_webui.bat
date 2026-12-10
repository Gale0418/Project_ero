@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%PROJECT_ERO_HOST%"=="" set "PROJECT_ERO_HOST=127.0.0.1"
if "%PROJECT_ERO_PORT%"=="" set "PROJECT_ERO_PORT=8000"
set "PROJECT_ERO_BROWSER_HOST=%PROJECT_ERO_HOST%"
if "%PROJECT_ERO_BROWSER_HOST%"=="0.0.0.0" set "PROJECT_ERO_BROWSER_HOST=localhost"

echo ===================================================
echo     PROJECT ERO - ATELIER LAUNCHER
echo ===================================================
echo.
echo Starting Atelier WebUI Backend Server...
echo URL: http://%PROJECT_ERO_BROWSER_HOST%:%PROJECT_ERO_PORT%
echo.

start /B powershell -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://%PROJECT_ERO_BROWSER_HOST%:%PROJECT_ERO_PORT%'"

python -m uvicorn webui.app:app --host %PROJECT_ERO_HOST% --port %PROJECT_ERO_PORT%

echo.
echo ==========================================
echo Server closed or crashed!
echo ==========================================
pause
