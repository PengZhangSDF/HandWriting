@echo off
setlocal
set "INK_R4_VARIANT=mini"
call "%~dp0start_gpu.bat"
exit /b %errorlevel%
