@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m src.train
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m src.build_deliverables
if errorlevel 1 exit /b 1
echo Setup and training complete. Run run_dashboard.bat.
pause

