@echo off
rem Smart Hat: double-click to start the live app with the HAT CAMERA and the voice.
rem It runs from the project folder with the project's own Python (.venv). Closing the app window stops
rem everything (the models, the camera, the voice) and this window closes too. If something goes wrong, this
rem window stays open with the reason.
title Smart Hat
cd /d "%~dp0"

rem 1. the project's Python environment must exist
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   Cannot start: the project's Python environment ".venv" is missing.
    echo   Make it once, in this folder:
    echo       python -m venv .venv
    echo       .venv\Scripts\python -m pip install -r requirements.txt
    echo       .venv\Scripts\python scripts\2_training\13_export_models.py
    echo.
    pause
    exit /b 1
)

rem 2. the app with the hat camera (camera_index in config\app.yaml); it checks the camera, the models and the voice
".venv\Scripts\python.exe" app.py --camera
if errorlevel 1 (
    echo.
    echo   The Smart Hat stopped with a problem: read the message above.
    echo   Common causes: the hat camera is not plugged in, a model file is missing, or Windows blocked a file:
    echo   then simply start it again. README.md lists the common problems.
    echo.
    pause
    exit /b 1
)
exit /b 0
