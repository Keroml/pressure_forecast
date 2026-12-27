@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -m venv .venv
if errorlevel 1 goto failed
:install
if exist ".venv\pressure_forecast-ready" goto run
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
echo ready > ".venv\pressure_forecast-ready"
:run
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8523 --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python 3.11 x64, Python Launcher and Internet connection.
pause
exit /b 1
