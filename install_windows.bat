@echo off
setlocal DisableDelayedExpansion
title H3Depth for WanGP - Windows Setup
pushd "%~dp0" || exit /b 1
echo Close WanGP before continuing. Setup requires an NVIDIA CUDA GPU.
echo Review LICENSE_MiniMax-H3.txt before installing the models.
choice /C YN /M "Do you already have WanGP installed"
if errorlevel 3 goto fail
if errorlevel 2 (set "MODE=new") else (set "MODE=existing")

where uv.exe >nul 2>nul && goto ready
echo Installing uv for an isolated setup interpreter...
winget install --exact --id astral-sh.uv --source winget || goto fail
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
where uv.exe >nul 2>nul || goto fail
:ready
uv run --no-config --no-project --isolated --python 3.11 python -X utf8 install_windows.py %MODE%
if errorlevel 1 goto fail
popd
pause
exit /b 0
:fail
echo Setup did not finish. Check the error above. If a tool was just installed, reopen the installer.
echo If winget is missing, install App Installer from the Microsoft Store.
popd
pause
exit /b 1
