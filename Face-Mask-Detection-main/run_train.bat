@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Run: powershell -ExecutionPolicy Bypass -File setup_windows.ps1
  exit /b 1
)

".venv\Scripts\python.exe" train_mask_detector.py
endlocal

