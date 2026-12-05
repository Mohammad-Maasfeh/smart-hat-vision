@echo off
rem Approach 6: DINOv2 fine-tuned + softmax layer (comparison only): DINOv2's last 2 blocks and our new
rem layer (softmax) trained together on our photos, no SVM. Explained in results\app6_explained.md.
rem The same app as app-run, only the stairs and rooms model is another one (src\models\approaches.py).
rem It uses the HAT CAMERA. Close the window (or press q) to stop.
rem %* passes extra options on, e.g.  app6.bat --device cpu
title Smart Hat app6
cd /d "%~dp0..\.."

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   Cannot start: the project's Python environment ".venv" is missing: see README.md.
    echo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py --method app6 --camera %*
if errorlevel 1 (
    echo.
    echo   app6 stopped with a problem: read the message above.
    echo   Common causes: the hat camera is not plugged in, a model file is missing, or Windows blocked a file: then start it again.
    echo.
    pause
    exit /b 1
)
exit /b 0
