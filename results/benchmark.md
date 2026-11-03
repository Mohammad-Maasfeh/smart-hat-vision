# Step 1 benchmark

Date: 2026-11-03. Laptop plugged in. Measured with the built-in camera (the USB webcam is not bought yet).

**Load during the measurement:** another job (a Blender render with 2 Python workers, not part of this
project) was using about 50 % of the CPU. All CPU times below are therefore pessimistic. Re-run
`python scripts/02_yolo_live.py --cpu` and `python scripts/03_resnet_speed.py` on an idle laptop for the report.

## Hardware and software

| | |
|---|---|
| Laptop | Lenovo Legion 5 15ACH6 (82JW) |
| CPU | AMD Ryzen 7 5800H, 8 cores / 16 threads |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB, driver 546.30 (supports CUDA up to 12.3) |
| RAM | 16 GB (13.9 GB visible to Windows) |
| OS | Windows 11 Home 10.0.26200, **Smart App Control ON** |
| Python | 3.12.10 in `.venv` |
| Packages | torch 2.14.1 (CPU build), torchvision 0.29.1, ultralytics 8.4.199, opencv-python 5.0.0.93, numpy 2.5.4, scikit-learn 1.9.1, scikit-image 0.26.0, pillow 13.0.0, ImageHash 4.3.2, PyYAML 6.0.3, matplotlib 3.11.2, tqdm 4.70.1, pyttsx3 2.99, onnx 1.23.2, onnxruntime 1.31.1, huggingface_hub 2.4.0 |

## CUDA status: NOT working (blocked by Windows, not by the GPU)

- `torch 2.14.1+cu126` (the newest CUDA 12.x build; CUDA 13 builds need a newer driver) installs, but
  `import torch` fails: `OSError: [WinError 4551] An Application Control policy has blocked this file`.
- Cause: Windows **Smart App Control** is ON (enforce mode). It only allows unsigned DLLs that
  Microsoft's cloud already knows as "reputable". PyTorch's DLLs are unsigned; the CUDA one
  (`torch_cuda.dll`, about 1 GB) is blocked. Windows' Code Integrity log shows the block (events 3033 / 3077).
- An older, widely used build (`torch 2.7.1+cu126`) is blocked too (`torch_cuda.dll`, `torch_global_deps.dll`).
- The CPU build of torch 2.14.1 loads fine, so everything below is **CPU only**.
- Same cause, fixed: `ml_dtypes 0.6.0` (needed by onnx) was blocked; `0.5.4` loads, pinned in `requirements.txt`.

## Camera (built-in "Integrated Camera", index 0)

| | |
|---|---|
| Indexes that open (0 to 4) | 0 only |
| Asked for / real resolution | 1280x720 / **1280x720** |
| Capture FPS (100 frames) | **29.5** |
| Backend | DirectShow + MJPG (MJPG must be set after the size; before: 10 FPS). The default Windows backend took 32 s to open. |

Sample frame: `results/camera_test.jpg` (the two people in view are blurred, privacy rule).

## Model speed (one 1280x720 frame at a time, like the live app)

| Model | GPU | CPU |
|---|---|---|
| YOLO11n (COCO, 15 kept classes, conf 0.5), average of 100 frames | not available (CUDA blocked) | **69.1 ms** |
| ResNet-18 (ImageNet) -> 512 features, 224x224, average of 50 frames | not available (CUDA blocked) | **48.1 ms** |
| Live YOLO loop (capture + YOLO + drawing + window) | | **13.1 FPS** (76.3 ms per frame) |

Times include pre-processing and getting the result back as NumPy.

## Estimated overall FPS with the schedule in config/app.yaml

YOLO every frame, stairs head every 3rd frame, place head every 10th frame. Each head needs one
ResNet-18 pass (the SVM / linear part on 512 features costs well under 1 ms).

| Case | average ms per frame | overall FPS |
|---|---|---|
| one shared frozen ResNet-18 (SVM heads; runs on 40 % of frames) | 76.3 + 0.40 x 48.1 = 95.5 | **10.5** |
| two separate fine-tuned ResNet-18 (runs on 3/10 + 1/10 = 43 % of frames) | 76.3 + 0.43 x 48.1 = 97.1 | **10.3** |
| worst single frame (both heads at once, separate networks) | 76.3 + 2 x 48.1 = 172.5 | 5.8 for that frame |

## Verdict

**Target met on the CPU alone: about 10 FPS overall (target 5 FPS)**, even with half the CPU busy
with another job. The live app (step 5) does not need the GPU.
The GPU matters for **training** (step 3, fine-tuning ResNet-18). That needs a decision on Smart App
Control before step 3; the SVM baseline on frozen features runs fine on the CPU.
