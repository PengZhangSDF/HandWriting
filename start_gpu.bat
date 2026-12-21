@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" studio_gpu.py
if errorlevel 1 pause
