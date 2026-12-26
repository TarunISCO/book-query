@echo off
setlocal
title Document Q and A
cd /d "%~dp0" || goto failed

if not exist "app.py" goto not_extracted
if not exist "requirements.txt" goto not_extracted
if not exist "Setup Document Q&A.cmd" goto not_extracted
if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -V >nul 2>&1
if errorlevel 1 goto setup
"%SystemRoot%\System32\fc.exe" /b "requirements.txt" ".venv\requirements-installed" >nul 2>&1
if not errorlevel 1 goto run

:setup
call "%~dp0Setup Document Q&A.cmd" --prepare-only
if errorlevel 1 exit /b 1

:run
echo.
echo Opening Document Q and A in your browser.
echo If it does not open automatically, use the URL printed below.
echo Keep this window open while using the app. Close it to stop the app.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0

:not_extracted
echo Extract the ZIP using Extract All, then open Start from the extracted folder.

:failed
echo.
echo The app could not start. Try Setup again. If you need help, send a photo of this window.
pause
exit /b 1
