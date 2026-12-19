@echo off
rem Fix python paths when portable folder moved (for venv-based packages).
rem This portable package uses bundled python\python.exe directly; normally not needed.
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo [ERROR] python\python.exe not found.
  exit /b 1
)
if exist ".venv\pyvenv.cfg" (
  echo Fixing .venv\pyvenv.cfg ...
  powershell -NoProfile -Command "$p=Resolve-Path '.\python\python.exe'; $home=Split-Path $p; $c=Get-Content '.venv\pyvenv.cfg'; $c = $c -replace '^home = .*', ('home = ' + $home); $c = $c -replace '^executable = .*', ('executable = ' + $p); $c | Set-Content '.venv\pyvenv.cfg' -Encoding ASCII"
)
echo Done. Use: python\python.exe smoke_test.py
