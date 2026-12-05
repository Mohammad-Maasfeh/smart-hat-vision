# Smart Hat: the camera part (computer vision, Python)

A hard hat for blind users. A USB webcam on the forehead streams to a laptop, and the laptop says what is in front
of the wearer: **"stairs going down"**, **"corridor"**, **"chair ahead"**, by voice and on the screen.
Qatar University, Computer Vision course, team of 5.

- How it works, file by file, the dataset and how to retrain: [HOW_IT_WORKS.md](HOW_IT_WORKS.md)
- Every number of the report (accuracy, speed, overfitting, dataset): [results/FINAL_RESULTS.md](results/FINAL_RESULTS.md)
- What the hat says, in plain words: [docs/what_the_hat_detects.md](docs/what_the_hat_detects.md)

## Start the demo

Plug in the hat camera, open the project folder in VS Code, open **`app.py`** and press **Run**. No options are
needed: it starts the hat with the hat camera and the voice (with any Python VS Code picks, it starts itself again
with the project's `.venv`). The window opens after a few seconds and the hat says **"hat ready"**. Close the window
to stop everything. On Windows, if the hat camera is not plugged in, it stops before any camera is opened and says
how to fix it.

**Backup without the camera:** set `USE_VIDEO = True` at the top of `app.py` and press Run: the same app on a 48 s
test video (stairs up and down, rooms). Set it back to `False` for the camera. It needs `data/demo/demo_walk.mp4`;
make it once with `.venv\Scripts\python scripts\4_demo_and_tools\26_demo_video.py`.

**The six approaches we compared:** open `approaches/app1.py` ... `app6.py` and press Run, the same way
(`approaches/README.md`).

**Linux / Raspberry Pi:** the same in VS Code, or in a terminal: `.venv/bin/python app.py` (the camera) or
`.venv/bin/python app.py --video data/demo/demo_walk.mp4` (the test video).

In the window: the video with boxes and the answers with their %, a side panel, the list of spoken messages and
switches (voice, obstacles, stairs, place, and "show ignored objects": the other objects YOLO sees, never spoken).
From a terminal, `python` below means the project's Python: `.venv\Scripts\python` on Windows, `.venv/bin/python`
on Linux. `python app.py` (the camera), `python app.py --video <file>`, `python app.py --images <folder>`; all
options: `python app.py -h`.

**The folder view** shows only what the instructor needs: `app.py`, `approaches/`, `HOW_IT_WORKS.md`,
`src/`, `scripts/`, `tests/` and `data/`. Everything else (this README, `.venv`, `models`, `config`, `results`,
`docs`, ...) is hidden but still there and used: File Explorer, View -> Show -> Hidden items; in VS Code, the
list is `files.exclude` in `.vscode/settings.json`.

## Setup (once)

**Windows** (Python 3.12, in PowerShell, in the project folder):

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

**Linux / Raspberry Pi** (in a terminal, in the project folder):

    sudo apt install python3-venv python3-tk espeak-ng alsa-utils
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt

**Then, on both:**
1. **The models** are not in git (too big). Copy the `models/` folder from a team laptop. Or make the ONNX files
   with `scripts/2_training/13_export_models.py` (internet needed once) and train the two heads (HOW_IT_WORKS.md, section 5).
2. **Check it:** `python tests/test_scratch.py` (25 checks) and `python tests/test_app.py` (9 checks); every row
   must say PASS (the camera check only reports which camera it found). `python scripts/4_demo_and_tools/00_setup_check.py`
   checks a new laptop more widely (packages, datasets, disk).

One `requirements.txt` serves both systems: Windows gets `onnxruntime-directml` (CPU, and optionally the GPU),
Linux the normal `onnxruntime` (CPU). The training scripts also need the dataset (`data/`, not in git; see
HOW_IT_WORKS.md, section 4); the demo needs only the models.

## The camera

- The app opens `camera_index` from `config/app.yaml` (0 on our laptop = the hat camera, a Thronmax Stream Go
  Pro) at 1280 x 720, 30 FPS (MJPG).
- Before any camera is opened, `app.py` (and `approaches/appN.py`) asks Windows whether the hat camera (a
  Thronmax) is plugged in; if not, it stops with **"hat not ready"** and says to plug it in or to set
  `USE_VIDEO = True`. So the laptop's own camera is not used by mistake.
- At the start it checks that the camera is the hat camera and not the laptop's own camera (by the largest picture
  size it can give). If not, it says **"wrong camera"** and the screen shows how to fix it.
- To find the right index: `python scripts/4_demo_and_tools/03_camera_test.py` lists the cameras that open and shows a preview.
- If the cable comes loose while running, the hat says **"camera lost"** once and reconnects by itself.

## The GPU (optional, Windows)

- `device: auto` in `config/app.yaml` uses the GPU when there is one (DirectML, works with Windows Smart App
  Control on), else the CPU. `gpu_index: 1` is the NVIDIA GPU on our laptop (0 = the AMD graphics in the CPU).
- GPU: about 30 stairs answers per second; CPU: about 13, which is enough (the hat needs at least 3.3).
- A GPU that fails is replaced by the CPU automatically ("GPU FAILED" on the screen). To force the CPU for one run:
  `python app.py --device cpu`.
- Training runs on the CPU: PyTorch's CUDA build is blocked by Smart App Control (`docs/gpu_options.md`).

## Common problems

| what you see | what to do |
|---|---|
| "Cannot start: the project's Python environment .venv is missing" | do the setup above |
| "hat not ready", and a message that Windows Smart App Control blocked a file (WinError 4551) | start it again: it usually loads the next time |
| "hat not ready", a model "does not work (missing ...)" | copy the `models/` folder from a team laptop (setup step 1) |
| "wrong camera" | plug in the hat camera, or set `camera_index` in `config/app.yaml` (find it with `scripts/4_demo_and_tools/03_camera_test.py`) |
| the camera does not open | close other programs that use it (Camera app, Teams, Zoom), unplug and plug it in again |
| "HAT SLOW" / "hat slow" | plug in the charger, close heavy programs; the GPU path is about 2 times faster |
| "VOICE FAILED" and a beep | check the sound output; on Linux install `espeak-ng`; the app keeps trying by itself |
| the picture is darker than usual after `25_camera_fps.py` | that test changes the exposure and puts auto exposure back at its end; if it was stopped early, run it again to the end |
| "the hat camera is not plugged in" | plug it in, or set `USE_VIDEO = True` at the top of `app.py` (or of `approaches/appN.py`) for the test video |
| "the demo video data/demo/demo_walk.mp4 is missing" (`USE_VIDEO = True`) | `.venv\Scripts\python scripts\4_demo_and_tools\26_demo_video.py` |

## Licences and privacy

YOLO11n by Ultralytics is AGPL-3.0 (fine for a university project); DINOv2 by Meta is Apache-2.0; ResNet-18
(torchvision) BSD-3-Clause. The public datasets and their licences: `docs/datasets.md`. Our own QU photo files
(`data/qu_photos/`), the team-review packages and the demo video stay on the team's laptops and are not in git;
only small overview grids without people are (`docs/qu_places_*.jpg`, `results/dataset_qu.jpg`). No photo or
frame with a recognisable face is saved or committed.
