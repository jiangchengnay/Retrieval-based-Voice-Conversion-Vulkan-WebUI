@echo off
rem ============================================================
rem  RVC-Vulkan Web backend launcher (double-click, like upstream go-webui.bat)
rem  Opens browser at http://127.0.0.1:7865
rem  NOTE: ASCII-only on purpose - non-ASCII bytes in .bat break cmd
rem        parsing when the system codepage is not UTF-8.
rem ============================================================
chcp 65001 >nul
title RVC-Vulkan Web Backend
cd /d "%~dp0"

if not exist "%~dp0_diag" mkdir "%~dp0_diag"

rem ---- 1) locate Python (prefer project venv) ----
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
%PY% -c "import sys" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python not found. Install Python 3.10+ and add it to PATH.
    pause
    exit /b 1
)

rem ---- 2) dependency check, auto-install on missing (tsinghua mirror) ----
%PY% -c "import fastapi,uvicorn,soundfile,numpy" >nul 2>nul
if errorlevel 1 (
    echo [SETUP] installing dependencies from requirements-vulkan.txt ...
    %PY% -m pip install -r requirements-vulkan.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [ERROR] dependency install failed. Run manually:
        echo         %PY% -m pip install -r requirements-vulkan.txt
        pause
        exit /b 1
    )
)

rem ---- 3) weight check (hints only, does not block startup) ----
if not exist "assets\hubert_base\pytorch_model.bin" (
    echo [HINT] missing hubert weights ^(inference required^):
    echo         python tools\download_weights.py --inference
)
if not exist "assets\rmvpe\rmvpe.pt" (
    echo [HINT] missing rmvpe weights ^(inference required^):
    echo         python tools\download_weights.py --inference
)
if not exist "assets\fcpe\fcpe_c_v001.pt" (
    echo [HINT] missing fcpe weights ^(optional f0 method^):
    echo         python tools\download_fcpe.py
)

rem ---- 3.5) GPU memory fit for 16GB card (_diag\infer_vkfailed_诊断.md) ----
rem Decoder-resident path + auto 38s blocks OOMs this card (VkFailed).
rem Values below match the config proven working on 2026-10-03.
set "RVC_VITS_DEC_RESIDENT=0"
set "RVC_VITS_DEC_ASYNC=0"

rem ---- 4) start web backend (port 7865, auto-open browser) ----
echo.
echo ============================================================
echo   Starting RVC-Vulkan web backend ...
echo   Browser will open http://127.0.0.1:7865
echo   Close this window or press Ctrl+C to stop
echo ============================================================
%PY% -m runtime.api --port 7865 --open 2> "%~dp0_diag\webui_error.log"

echo.
echo Service stopped.
echo If it failed, see _diag\webui_error.log
pause