@echo off
rem Approach 4: Version C (hand-made features + SVM, no deep learning).
rem The same app as app-run, only the stairs and rooms model is another one (src\models\approaches.py).
rem It uses the HAT CAMERA. Close the window (or press q) to stop.
rem %* passes extra options on, e.g.  app4.bat --device cpu
title Smart Hat app4
cd /d "%~dp0..\.."

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   Cannot start: the project's Python environment ".venv" is missing: see README.md.
    echo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py --method app4 --camera %*
if errorlevel 1 (
    echo.
    echo   app4 stopped with a problem: read the message above.
    echo   Common causes: the hat camera is not plugged in, a model file is missing, or Windows blocked a file: then start it again.
    echo.
    pause
    exit /b 1
)
exit /b 0
