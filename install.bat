@echo off
rem ============================================================
rem  RVC-Vulkan one-click installer (double-click: venv + deps + optional weights)
rem  NOTE: ASCII-only on purpose - non-ASCII bytes in .bat break cmd parsing.
rem ============================================================
chcp 65001 >nul
title RVC-Vulkan Installer
cd /d "%~dp0"

echo ============================================================
echo   RVC-Vulkan installer
echo   (Python 3.10+ required; Python 3.11/3.12 recommended)
echo ============================================================

rem ---- 1) check python ----
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python not found. Install Python 3.10+ and check "Add to PATH".
    pause
    exit /b 1
)
python --version

rem ---- 2) create venv ----
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] venv creation failed.
        pause
        exit /b 1
    )
) else (
    echo [1/4] venv already exists, skipping.
)
set "PY=.venv\Scripts\python.exe"

rem ---- 3) install dependencies ----
echo [2/4] installing dependencies (tsinghua mirror)...
%PY% -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
%PY% -m pip install -r requirements-vulkan.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [ERROR] dependency install failed. Check network and retry.
    pause
    exit /b 1
)

rem ---- 4) optional: download weights ----
echo [3/4] checking weights...
if exist "assets\hubert_base\pytorch_model.bin" (
    echo        hubert weights: present
) else (
    echo        hubert weights: MISSING
)
if exist "assets\rmvpe\rmvpe.pt" (
    echo        rmvpe weights: present
) else (
    echo        rmvpe weights: MISSING
)
echo [optional] Download inference weights now (hubert 189MB + rmvpe 181MB)?
echo         y = download, Enter = skip (run tools\download_weights.py --inference later)
set /p DL=Choice (y/N):
if /i "%DL%"=="y" (
    echo       downloading via hf-mirror, please wait ...
    %PY% tools\download_weights.py --inference
)

rem ---- 5) done ----
echo [4/4] done!
echo.
echo ============================================================
echo   Usage:
echo     1. double-click go-webui.bat    start web UI (auto-open browser)
echo     2. python -m runtime.cli        command-line voice conversion
echo     3. python -m runtime.api --port 7865 --open   web backend
echo ============================================================
pause