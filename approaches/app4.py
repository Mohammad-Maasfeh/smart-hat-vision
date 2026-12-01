# app4: Version C (hand-made features + SVM, no deep learning), with the HAT CAMERA
# Main file to open: src/models/version_c.py
# Press Run, close the window to stop.
import os
import runpy
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the project folder
PYTHON = os.path.join(ROOT, ".venv", *(["Scripts", "python.exe"] if os.name == "nt" else ["bin", "python"]))

# another Python (VS Code can pick any): start this file again with the project's own Python
if not os.path.exists(PYTHON):
    sys.exit("The project's Python environment .venv is missing: see README.md in the project folder.")
if not os.path.samefile(sys.prefix, os.path.join(ROOT, ".venv")):
    # -E: the other Python's own settings (PYTHONHOME, PYTHONPATH) must not leak into ours
    sys.exit(subprocess.call([PYTHON, "-E", os.path.abspath(__file__)] + sys.argv[1:]))

# our app with this approach, exactly like bat/app4.bat (extra options are passed on, e.g. --device cpu)
os.chdir(ROOT)
sys.argv = ["app.py", "--method", "app4", "--camera"] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
