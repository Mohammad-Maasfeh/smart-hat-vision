# Smart Hat: Computer Vision (Python)

Webcam on the hat -> laptop -> "stairs going down", "corridor", "chair ahead" by voice and on screen.

## Run the app (one command)

    python app.py

(Windows: `.venv\Scripts\python app.py`.) It uses the hat camera (`camera_index` in `config/app.yaml`), the GPU
when there is one (Windows, DirectML) and otherwise the CPU, and says "hat ready" when everything has loaded. If
something is wrong it says so: "hat not ready" (the screen shows what failed), "wrong camera", "hat slow".
Testing without the camera: `python app.py --video walk.mp4` or `--images <folder>`. All options: `python app.py -h`.

## Install once (Windows or Linux)

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt        (Linux: .venv/bin/python -m pip ...)
    .venv\Scripts\python scripts\19_export_models.py               (YOLO11n and DINOv2 as ONNX into models/)

- One `requirements.txt` for both systems: Windows gets `onnxruntime-directml` (CPU and, optional, the GPU),
  Linux and the Raspberry Pi the normal `onnxruntime` (CPU). An older Windows `.venv` that has `onnxruntime`:
  first `pip uninstall onnxruntime` (both packages are the same `onnxruntime` module).
- Linux / Raspberry Pi also need the speech engine for the voice: `sudo apt install espeak-ng alsa-utils`.
- The trained heads (`models/<head>_svm_dinov2.joblib`) come from `scripts/20_train_svm.py` (after
  `22_choose_model.py`), or copy the `models/` folder from a team laptop (models are not in git).
- Check everything: `python tests/test_app.py` (every row must say PASS; the camera row only reports).

## The project

Start here:
1. Read `CLAUDE.md` (what we build, the rules) and `PLAN.md` (steps, outputs, time).
2. Open this folder in VS Code, start Claude Code, type:

       Read CLAUDE.md, then do prompts/00_check_datasets.md

3. Then steps 01, 02, ... in order (see PLAN.md). The stairs datasets are already in `data/raw/`.

Results: `results/accuracy.md` (the heads: classic vs ResNet-18 vs DINOv2), `results/live_test.md` (speed, walks),
`results/improvement_plan.md` (the plan of 2026-11-16 and what was decided).
