# app6: DINOv2 fine-tuned + softmax layer (comparison only)
USE_VIDEO = False   # False = the hat camera, True = the demo video data/demo/demo_walk.mp4

# What it is: the hat's network DINOv2, its last 2 blocks trained on our photos together with OUR new layer
# (scores = W x + b, softmax -> percentages) instead of the SVM: the network classifies by itself.
# Explained for students in results/app6_explained.md.
# Main file to open: scripts/2_training/32_dinov2_finetune.py
# How to run: open this file in VS Code and press Run (no options needed); close the window to stop.
# The camera is always the hat camera (camera_index in config/app.yaml). If it is not plugged in, this file
# stops before any camera is opened; set USE_VIDEO = True above to use the demo video instead.

import os
import runpy
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the project folder (this file is in approaches/)
PYTHON = os.path.join(ROOT, ".venv", *(["Scripts", "python.exe"] if os.name == "nt" else ["bin", "python"]))

# VS Code can use any Python: if it is not the project's own (.venv), start this file again with .venv's Python
if not os.path.exists(PYTHON):
    sys.exit("The project's Python environment .venv is missing: see README.md in the project folder.")
if not os.path.samefile(sys.prefix, os.path.join(ROOT, ".venv")):
    # -E: the other Python's own settings (PYTHONHOME, PYTHONPATH) must not leak into ours
    sys.exit(subprocess.call([PYTHON, "-E", os.path.abspath(__file__)] + sys.argv[1:]))

# work from the project folder, whatever folder VS Code started in
os.chdir(ROOT)
sys.path.insert(0, ROOT)
if USE_VIDEO:
    if not os.path.exists("data/demo/demo_walk.mp4"):
        sys.exit("data/demo/demo_walk.mp4 is missing: run scripts/4_demo_and_tools/26_demo_video.py once")
    source = ["--video", "data/demo/demo_walk.mp4"]
else:
    # only the hat camera (camera_index in config/app.yaml): if it is not plugged in, stop BEFORE any camera is
    # opened, so the laptop's own camera is never used by mistake
    from src.app.checks import hat_camera_plugged_in
    if hat_camera_plugged_in() is False:
        sys.exit("The hat camera is not plugged in: plug it in, or set USE_VIDEO = True at the top of this file.")
    source = ["--camera"]

# our app (app.py) with this approach; extra options are passed on (e.g. --device cpu)
sys.argv = ["app.py", "--method", "app6"] + source + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
