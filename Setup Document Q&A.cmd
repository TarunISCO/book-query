@echo off
setlocal
title Set up Document Q and A
cd /d "%~dp0" || goto failed
if not exist "app.py" goto not_extracted
if not exist "requirements.txt" goto not_extracted

echo.
echo Setting up Document Q and A. First-time setup needs internet.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -V >nul 2>&1
    if not errorlevel 1 goto install
)

call :find_python
if not errorlevel 1 goto create_env
where winget.exe >nul 2>&1
if errorlevel 1 goto python_missing

echo.
echo Installing Python 3.12 for your Windows account using Windows Package Manager.
echo If Windows asks you to review any terms, follow the on-screen instructions.
winget.exe install --id Python.Python.3.12 --exact --source winget --scope user --no-upgrade
if errorlevel 1 goto python_missing
call :find_python
if errorlevel 1 goto python_missing

:create_env
echo.
echo Preparing the app's private Python environment...
%PYTHON312% -m venv .venv || goto failed

:install
echo.
echo Checking and installing the app dependencies. This may take a few minutes.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y "requirements.txt" ".venv\requirements-installed" >nul || goto failed
echo Setup complete.
if /i "%~1"=="--prepare-only" exit /b 0
call "%~dp0Start Document Q&A.cmd"
exit /b %errorlevel%

:find_python
set "PYTHON312="
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON312=py -3.12"
    exit /b 0
)
if not defined LOCALAPPDATA exit /b 1
set "PYTHON_PATH=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PYTHON_PATH%" exit /b 1
"%PYTHON_PATH%" --version >nul 2>&1
if errorlevel 1 exit /b 1
set PYTHON312="%PYTHON_PATH%"
exit /b 0

:python_missing
echo.
echo Automatic Python setup could not finish.
echo Download the Windows installer from the Python website:
echo https://www.python.org/downloads/release/python-31210/
echo Keep the Python launcher option enabled, then run Setup Document Q^&A again.
start "" "https://www.python.org/downloads/release/python-31210/"
goto failed

:not_extracted
echo Extract the ZIP using Extract All, then run Setup from the extracted folder.

:failed
echo.
echo Setup did not finish. If you need help, send a photo of this window.
pause
exit /b 1
