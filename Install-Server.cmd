@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deployment\install_lan_bundle.ps1" %*
set "CAT_M_INSTALL_STATUS=%ERRORLEVEL%"
pause
exit /b %CAT_M_INSTALL_STATUS%
