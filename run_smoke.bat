@echo off
cd /d "%~dp0"
if "%RVC_SMOKE_MODEL%"=="" (
  echo Set RVC_SMOKE_MODEL to your .pth model path first.
  echo Example: set RVC_SMOKE_MODEL=assets\weights\your_model.pth
  exit /b 1
)
python\python.exe smoke_test.py
