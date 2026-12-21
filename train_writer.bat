@echo off
setlocal
cd /d "%~dp0"
for /f %%i in ('.venv\Scripts\python.exe -m handwriting.profiles') do set "HANDWRITING_PROFILE=%%i"
if not defined HANDWRITING_PROFILE goto end
".venv\Scripts\python.exe" -u -m handwriting.training.train_writer
if errorlevel 1 goto end
".venv\Scripts\python.exe" -c "import os; from handwriting import profiles; os.startfile(profiles.current.models/'comparison.png')"
choice /C YN /M "Train the editor model with all samples"
if errorlevel 2 goto end
".venv\Scripts\python.exe" -u -m handwriting.training.train_writer --final
:end
pause
