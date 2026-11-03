# Setup check

Date: 2026-11-03 13:21, laptop: Mhmd, run: `python scripts/00_setup_check.py`

| result | check | details |
|---|---|---|
| WARN | CPU load | 54 % busy (top: blender.exe 10 %, python.exe 8 %, python.exe 7 %); close heavy programs before timing anything |
| PASS | Python | 3.12.10 (.venv\Scripts\python.exe) |
| PASS | import torch | 2.14.1 |
| PASS | import torchvision | 0.29.1 |
| PASS | import ultralytics | 8.4.199 |
| PASS | import opencv-python | 5.0.0.93 |
| PASS | import numpy | 2.5.4 |
| PASS | import scikit-learn | 1.9.1 |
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
| PASS | config/data.yaml | loads, 14 settings |
| PASS | YOLO11n detects | camera_test.jpg: 0 objects [] in 487 ms (people blurred); bus.jpg: 5 objects ['bus', 'person'] in 190 ms |
| PASS | ResNet-18 features | shape (1, 512) |
| PASS | camera | index 0, 1280x720, MJPG, 30.5 FPS |
| PASS | text-to-speech | said 'setup check' (2.3 s) |
| PASS | data stairs_mendeley | 505 images (expected 505) |
| PASS | data stairs_roboflow/katti | 516 images (expected 516) |
| PASS | data MIT Indoor 67 | 15620 image files, 15620 in samples.json (expected 15620) via data/raw/mit_indoor67 -> junction to D:\<folder>\mit_indoor67 |
| PASS | free disk C:\ | 33 GB |
| PASS | free disk D:\ | 190 GB |

**32 PASS, 1 WARN, 0 FAIL**