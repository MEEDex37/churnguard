@echo off
rem Starts the ChurnGuard app. The first run installs the packages, after that it starts right away.
cd /d "%~dp0"
if not exist "app\app.py" goto notextracted

if exist ".venv\app_ready.txt" goto start

echo Setting up ChurnGuard for the first time. This takes a few minutes...
py -3.13 -m venv .venv 2>nul || python -m venv .venv
if errorlevel 1 goto nopython
.venv\Scripts\python.exe -c "import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 13))"
if errorlevel 1 goto wrongpython
.venv\Scripts\python.exe -m pip install -r app\requirements.txt
if errorlevel 1 goto failed
echo ok> .venv\app_ready.txt

:start
echo Starting ChurnGuard. The browser opens in a few seconds. Close this window to stop the app.
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
.venv\Scripts\python.exe -m streamlit run app\app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
pause
exit /b

:nopython
echo Python was not found. Install Python 3.13 from python.org (tick "Add python.exe to PATH") and run this again.
pause
exit /b 1

:wrongpython
echo This needs Python 3.12 or 3.13. Install Python 3.13 from python.org, delete the .venv folder here and run this again.
pause
exit /b 1

:failed
echo Installing the packages failed. Check your internet connection, or install Python 3.13 if you have another version, then run this again.
pause
exit /b 1

:notextracted
echo Extract the zip first (right-click it, Extract All), then run run_app.bat from the extracted folder.
pause
exit /b 1
