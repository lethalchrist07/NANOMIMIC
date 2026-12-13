@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo   NANOMIMIC v1.2.0 — PUBLIC DEMO LAUNCHER (SECURE SANDBOX)
echo   Target: ngrok / Tunnel Public Demonstration (Single-Worker In-Memory Auth)
echo   Security: CUDA_ENGINE_DEMO_MODE=1 (Hardware Safeguards Active)
echo ======================================================================

set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

:: Activate Demo Mode & single-worker environment variables
set "PYTHONDONTWRITEBYTECODE=1"
set "CUDA_ENGINE_ENV=production"
set "CUDA_ENGINE_DEMO_MODE=1"
set "CUDA_ENGINE_HOST=127.0.0.1"
set "CUDA_ENGINE_PORT=8000"
set "CUDA_ENGINE_TRUST_CF_HEADERS=0"
set "WEB_CONCURRENCY=1"

:: Locate Python in virtual environment
if exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"
) else if exist "%PROJECT_ROOT%.venv-phase3\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%.venv-phase3\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo [*] Using Python: %PYTHON_EXE%
echo [*] Public Demo Security Mode: ACTIVE (CUDA_ENGINE_DEMO_MODE=1)
if defined CUDA_ENGINE_OWNER_KEY (
    if defined CUDA_ENGINE_SESSION_SECRET (
        echo [*] Owner Mode: CONFIGURED ^(HttpOnly Session + CSRF Active^)
    ) else (
        echo [!] Owner Mode: DISABLED ^(CUDA_ENGINE_SESSION_SECRET not set; failing closed^)
    )
) else (
    echo [*] Owner Mode: DISABLED ^(Public Demo Read-Only Sandbox^)
)

"%PYTHON_EXE%" -c "import torch; print('[+] PyTorch:', torch.__version__, '| CUDA Available:', torch.cuda.is_available())"
if errorlevel 1 (
    echo [-] Python environment check failed.
    pause
    exit /b 1
)

:: Ensure frontend static production bundle and referenced assets exist
set "NEED_FRONTEND_BUILD=0"
if not exist "%PROJECT_ROOT%frontend\dist\index.html" set "NEED_FRONTEND_BUILD=1"
if "!NEED_FRONTEND_BUILD!"=="0" "%PYTHON_EXE%" -B -c "import re, sys; from pathlib import Path; dist = Path(sys.argv[1]); html = (dist / 'index.html').read_text(encoding='utf-8'); q = chr(34); refs = re.findall(r'(?:src|href)=' + q + r'(/assets/[^' + q + r']+)' + q, html); sys.exit(0 if refs and all((dist / r.lstrip('/')).is_file() for r in refs) else 1)" "%PROJECT_ROOT%frontend\dist"
if errorlevel 1 set "NEED_FRONTEND_BUILD=1"
if "!NEED_FRONTEND_BUILD!"=="1" echo [*] Production frontend bundle missing or incomplete. Building static assets...
set "NPM_MISSING=0"
if "!NEED_FRONTEND_BUILD!"=="1" where npm >nul 2>&1
if "!NEED_FRONTEND_BUILD!"=="1" if errorlevel 1 set "NPM_MISSING=1"
if "!NPM_MISSING!"=="1" (
    echo [-] Node.js / npm was not found on PATH. Please install Node.js 18+ and retry.
    pause
    exit /b 1
)
set "NEED_NPM_CI=0"
if "!NEED_FRONTEND_BUILD!"=="1" if not exist "%PROJECT_ROOT%frontend\node_modules" set "NEED_NPM_CI=1"
if "!NEED_NPM_CI!"=="1" echo [*] Frontend dependencies not found ^(frontend\node_modules^). Running npm ci...
set "NPM_CI_ERR=0"
if "!NEED_NPM_CI!"=="1" call npm --prefix "%PROJECT_ROOT%frontend" ci
if "!NEED_NPM_CI!"=="1" if errorlevel 1 set "NPM_CI_ERR=1"
if "!NPM_CI_ERR!"=="1" (
    echo [-] Frontend dependency installation ^(npm ci^) failed!
    pause
    exit /b 1
)
set "NPM_BUILD_ERR=0"
if "!NEED_FRONTEND_BUILD!"=="1" call npm --prefix "%PROJECT_ROOT%frontend" run build
if "!NEED_FRONTEND_BUILD!"=="1" if errorlevel 1 set "NPM_BUILD_ERR=1"
if "!NPM_BUILD_ERR!"=="1" (
    echo [-] Frontend build failed!
    pause
    exit /b 1
)
set "POST_BUILD_ERR=0"
if "!NEED_FRONTEND_BUILD!"=="1" "%PYTHON_EXE%" -B -c "import re, sys; from pathlib import Path; dist = Path(sys.argv[1]); idx = dist / 'index.html'; html = idx.read_text(encoding='utf-8') if idx.is_file() else ''; q = chr(34); refs = re.findall(r'(?:src|href)=' + q + r'(/assets/[^' + q + r']+)' + q, html); sys.exit(0 if refs and all((dist / r.lstrip('/')).is_file() for r in refs) else 1)" "%PROJECT_ROOT%frontend\dist"
if "!NEED_FRONTEND_BUILD!"=="1" if errorlevel 1 set "POST_BUILD_ERR=1"
if "!POST_BUILD_ERR!"=="1" (
    echo [-] Frontend build completed, but dist\index.html or referenced hashed assets are missing!
    pause
    exit /b 1
)

echo [*] Starting NANOMIMIC Demo Single-Server Daemon (--workers 1) on http://127.0.0.1:8000...
start "NANOMIMIC - Public Demo Server (Secure Mode)" cmd /c "cd /d "%PROJECT_ROOT%" && set "PYTHONPATH=%PROJECT_ROOT%" && set "PYTHONDONTWRITEBYTECODE=1" && set "CUDA_ENGINE_ENV=production" && set "CUDA_ENGINE_DEMO_MODE=1" && set "CUDA_ENGINE_TRUST_CF_HEADERS=0" && set "WEB_CONCURRENCY=1" && "%PYTHON_EXE%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1"

:: Brief wait for server port binding
timeout /t 3 /nobreak >nul

echo ======================================================================
echo [OK] NANOMIMIC Public Demo Mode Active:
echo   - Local Web Dashboard: http://127.0.0.1:8000/
echo   - Health Check:        http://127.0.0.1:8000/api/health
echo   - Security Policy:     RESTRICTED (Public Demo Mode)
echo ======================================================================

start http://127.0.0.1:8000/

exit /b 0
