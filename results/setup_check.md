# Setup check

Date: 2026-11-08 06:16, laptop: Mhmd, run: `python scripts/00_setup_check.py`

| result | check | details |
|---|---|---|
| PASS | CPU load | 23 % busy (top: Code.exe 2 %, MsMpEng.exe 2 %, explorer.exe 2 %) |
| PASS | Python | 3.12.10 (.venv\Scripts\python.exe) |
| PASS | import torch | 2.14.1 |
| PASS | import torchvision | 0.29.1 |
| PASS | import ultralytics | 8.4.199 |
| PASS | import opencv-python | 5.0.0.93 |
| PASS | import numpy | 2.5.4 |
| PASS | import scikit-learn | 1.9.1 |
| PASS | import joblib | 1.6.0 |
| PASS | import scikit-image | 0.26.0 |
| PASS | import pillow | 13.0.0 |
| PASS | import ImageHash | 4.3.2 |
| PASS | import PyYAML | 6.0.3 |
| PASS | import matplotlib | 3.11.2 |
| PASS | import tqdm | 4.70.1 |
| PASS | import pyttsx3 | 2.99 |
| PASS | import onnx | 1.23.2 |
| PASS | import onnxruntime | 1.31.1 |
| PASS | import huggingface_hub | 2.4.0 |
| PASS | import psutil | 7.2.2 |
| PASS | import ml_dtypes | 0.5.4 |
| PASS | import used submodules | 11 OK (sklearn.svm, sklearn.model_selection, sklearn.metrics, sklearn.preprocessing, skimage.feature, skimage.filters, skimage.morphology, skimage.transform, scipy.ndimage, torchvision.models, torchvision.transforms) |
| PASS | torch device | cpu (our decision: Smart App Control blocks CUDA, see docs/gpu_options.md) |
| PASS | config/app.yaml | loads, 12 settings |
| PASS | config/data.yaml | loads, 21 settings |
| PASS | config/train.yaml | loads, 11 settings |
| PASS | YOLO11n detects | camera_test.jpg: 0 objects [] in 221 ms (people blurred); bus.jpg: 5 objects ['bus', 'person'] in 120 ms |
| PASS | ResNet-18 features | shape (1, 512) |
| WARN | camera | index 0, 1280x720, MJPG, 21.2 FPS (expected MJPG at about 30 FPS; a dark room also lowers FPS) |
| PASS | text-to-speech | said 'setup check' (1.8 s) |
| PASS | data stairs_mendeley | 502 images (expected 502) |
| PASS | data stairs_roboflow/katti | 516 images (expected 516) |
| PASS | data stairs_roboflow/staircaseclassify | 1523 images (expected 1523) |
| PASS | data MIT Indoor 67 | 15620 image files, 15620 in samples.json (expected 15620) via data/raw/mit_indoor67 -> junction to D:\<folder>\mit_indoor67 |
| PASS | data Places365 val | 36500 image files (expected 36500) via data/raw/places365 -> junction to D:\<folder>\places365 |
| PASS | free disk C:\ | 33 GB |
| PASS | free disk D:\ | 56 GB |

**36 PASS, 1 WARN, 0 FAIL**