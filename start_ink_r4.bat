@echo off
setlocal
set "INK_R4_VARIANT=original"
call "%~dp0start.bat"
exit /b %errorlevel%
