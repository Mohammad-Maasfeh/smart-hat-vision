@echo off
rem Smart Hat, the BACKUP for the demo: double-click to start the live app on a test video (stairs and rooms)
rem instead of the camera, with the voice. Use it when the hat camera cannot be used. The video is
rem data\demo\demo_walk.mp4 (made by scripts\4_demo_and_tools\26_demo_video.py). Closing the app window stops everything and this
rem window closes too. If something goes wrong, this window stays open with the reason.
title Smart Hat (test video)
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

rem 2. the test video must exist
if not exist "data\demo\demo_walk.mp4" (
    echo.
    echo   Cannot start: the test video data\demo\demo_walk.mp4 is missing.
    echo   Make it once:   .venv\Scripts\python scripts\4_demo_and_tools\26_demo_video.py
    echo.
    pause
    exit /b 1
)

rem 3. the app on the test video, played in real time like a camera
".venv\Scripts\python.exe" app.py --video data\demo\demo_walk.mp4
if errorlevel 1 (
    echo.
    echo   The Smart Hat stopped with a problem: read the message above.
    echo   Common causes: a model file is missing, or Windows blocked a file: then simply start it again.
    echo   README.md lists the common problems.
    echo.
    pause
    exit /b 1
)
exit /b 0
