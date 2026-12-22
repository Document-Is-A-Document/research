@echo off
rem Laptop kit: runs every pending measurement with the project's virtual environment. Arguments are passed on,
rem e.g.  laptop\run_all.bat --list     laptop\run_all.bat --quick     laptop\run_all.bat --only spec_gpu_135M
setlocal
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" goto venv
echo .venv\Scripts\python.exe not found - using the python on PATH
python laptop\run_all.py %*
goto end
:venv
".venv\Scripts\python.exe" laptop\run_all.py %*
:end
set RC=%ERRORLEVEL%
if "%~1"=="" pause
exit /b %RC%
