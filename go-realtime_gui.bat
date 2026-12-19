@echo off
rem ============================================================
rem  RVC-Vulkan Real-time GUI launcher (double-click)
rem  NOTE: ASCII-only on purpose - non-ASCII bytes in .bat break
rem        cmd parsing when the system codepage is not UTF-8.
rem  Root cause fix (A1):
rem    - old bat ran "runtime\python.exe" (does not exist) and
rem      "realtime_gui.py" from project root (script lives in
rem      runtime\), and used "-I" which strips cwd from sys.path
rem      so "import runtime.*" could never resolve.
rem    - now: cd to project root, launch via module form
rem      "python -m runtime.realtime_gui" (no -I) so the
rem      "runtime" package resolves; stderr is redirected to
rem      _diag\gui_error.log so double-click never vanishes.
rem ============================================================
chcp 65001 >nul
title RVC-Vulkan Real-time GUI
cd /d "%~dp0"

if not exist "%~dp0_diag" mkdir "%~dp0_diag"

rem ---- 1) locate Python: runtime vendor > project venv > py -3 > python ----
set "PYEXE="
if exist "%~dp0runtime\python.exe" (
    set "PYEXE=%~dp0runtime\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        set "PYEXE=py -3"
    ) else (
        where python >nul 2>nul
        if errorlevel 1 (
            echo [ERROR] Python 3.10+ not found. Install it and add it to PATH.
            pause
            exit /b 1
        )
        set "PYEXE=python"
    )
)

rem ---- 2) launch realtime GUI (module form; stderr captured) ----
echo 首次启动程序可能需要耐心等待20秒
call %PYEXE% -m runtime.realtime_gui 2> "%~dp0_diag\gui_error.log"
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" (
    echo [ERROR] realtime GUI exited with code %RC%.
    echo         If the window closed instantly, see the log below
    echo         or open _diag\gui_error.log
    echo.
    if exist "%~dp0_diag\gui_error.log" (
        echo -------- gui_error.log (tail) --------
        powershell -NoProfile -Command "Get-Content -Tail 20 '%~dp0_diag\gui_error.log'"
        echo --------------------------------------
    )
) else (
    echo GUI closed normally.
)
pause