@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
if defined CAT_M_PYTHON goto configured
if exist "%~dp0.venv\Scripts\python.exe" set "CAT_M_PYTHON=%~dp0.venv\Scripts\python.exe"
if defined CAT_M_PYTHON goto configured
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "CAT_M_PYTHON=%CONDA_PREFIX%\python.exe"
if defined CAT_M_PYTHON goto configured
echo Set CAT_M_PYTHON to the Python executable of your CAD-enabled environment.
pause
exit /b 1
:configured
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"%CAT_M_PYTHON%" -c "import httpx,sys; r=httpx.get('http://127.0.0.1:7862/api/health',timeout=2,trust_env=False); d=r.json(); sys.exit(0 if d.get('application')=='CAT-M' and d.get('version')=='5.0.0' else 1)" >nul 2>nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:7862"
  exit /b 0
)
"%CAT_M_PYTHON%" app.py --host 127.0.0.1 --port 7862 --inbrowser
if errorlevel 1 pause
