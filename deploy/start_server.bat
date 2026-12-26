@echo off
cd /d "%~dp0.."
set "PY_EXE=python"
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PY_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
)
echo Starting My Music My Choice (MMMC) Defense Studio...
"%PY_EXE%" run_web.py
pause
