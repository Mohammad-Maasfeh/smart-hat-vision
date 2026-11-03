"""
Step 1: how fast is ResNet-18 (ImageNet) as a feature extractor for our two heads?
  - grabs 50 webcam frames
  - each frame: 224x224, ImageNet normalisation -> ResNet-18 -> 512 global-average-pool features
  - reports ms per frame on the GPU and on the CPU (one frame at a time, like the live app)

Run: python scripts/03_resnet_speed.py
"""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.app.camera import open_camera              # noqa: E402

cfg = load_config("app")
torch.hub.set_dir(str(ROOT / "models"))             # downloaded weights go to models/ (git-ignored)

# 1. grab 50 frames from the webcam
cap = open_camera(cfg["camera_index"], cfg["width"], cfg["height"])
frames = []
while len(frames) < 50:
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"camera {cfg['camera_index']} does not open: change camera_index in config/app.yaml")
    frames.append(frame)
cap.release()
print(f"grabbed {len(frames)} frames of {frames[0].shape[1]}x{frames[0].shape[0]}")

# 2. ResNet-18 with the last layer (1000 ImageNet classes) removed -> output = the 512 pooled features
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Identity()
model.eval()

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet mean / std (RGB)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(frame_bgr):
    """BGR webcam frame -> 1x3x224x224 float tensor, ImageNet-normalised."""
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (224, 224)), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)  # HWC -> 1xCxHxW


def ms_per_frame(device):
    """Average time for preprocess + ResNet-18 + features back on the CPU, one frame at a time."""
    net = model.to(device)
    with torch.no_grad():
        for f in frames[:5]:                         # warm-up (first calls are slow)
            net(preprocess(f).to(device))
        t0 = time.perf_counter()
        for f in frames:
            feats = net(preprocess(f).to(device)).cpu().numpy()   # .cpu() waits for the GPU to finish
        ms = (time.perf_counter() - t0) * 1000 / len(frames)
    print(f"{device.upper()}: {ms:.1f} ms per frame, features shape {feats.shape}")
    return ms


# 3. GPU (if there is one) and CPU
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    ms_per_frame("cuda")
else:
    print("no CUDA GPU, CPU only")
ms_per_frame("cpu")
