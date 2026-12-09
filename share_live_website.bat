@echo off
title Search the Scatter - Live Public Web Publisher
echo =======================================================
echo    Search the Scatter - Live Public Website Publisher
echo =======================================================
echo.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment ^(.venv^) not found in %~dp0
    pause
    exit /b 1
)

netstat -ano | findstr "LISTENING" | findstr ":8000 " >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [INFO] Backend server already running on port 8000.
) else (
    echo [1/2] Starting Search the Scatter AI Backend on port 8000...
    start "Search the Scatter Server" /min ".venv\Scripts\python.exe" main.py --no-browser
    echo Waiting for AI engine to initialize ^(this takes ~5-15 seconds^)...
    for /L %%i in (1,1,30) do (
        timeout /t 1 /nobreak >nul
        curl -s http://127.0.0.1:8000/api/status >nul 2>&1 && goto server_ready
    )
)

:server_ready
echo [2/2] Connecting to public HTTPS tunnel...
echo.
echo =======================================================
echo  YOUR LIVE PUBLIC URL WILL APPEAR BELOW IN SECONDS:
echo  ^(Share this link with anyone - works on any phone/PC^)
echo  Keep this terminal window open while sharing!
echo  ^(If asked for a password, just press ENTER^)
echo =======================================================
echo.

ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -o ServerAliveInterval=30 -p 443 -R0:127.0.0.1:8000 a.pinggy.io

if %ERRORLEVEL% neq 0 (
    echo.
    echo [INFO] Pinggy tunnel closed or unavailable. Trying localhost.run...
    ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
)

if %ERRORLEVEL% neq 0 (
    echo.
    echo [INFO] Trying fallback tunnel ^(serveo.net^)...
    ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 serveo.net
)

echo.
pause
