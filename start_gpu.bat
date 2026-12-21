@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m handwriting.ui.studio_gpu
if errorlevel 1 pause
