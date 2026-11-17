"""
Step 5 prep: export the ready networks of the live app to ONNX, once. The app runs every network with onnxruntime
(src/app/onnx_models.py), so it needs neither PyTorch nor Ultralytics while it runs.
  - YOLO11n (COCO, models/yolo11n.pt) -> yolo_onnx in config/app.yaml, input yolo_onnx_size (416 x 256): our
    1280 x 720 frames shrink to 416 x 234 (+ grey bars). Measured 2026-11-16 (results/benchmark_v2.md): 52-58 ms
    per frame with PyTorch at 640 -> 19 ms; close obstacles are found as well (COCO, the app's 15 classes: AP of
    large objects 0.601 -> 0.595), small far-away ones less (the voice ignores those anyway).
Run again after an Ultralytics update. Ultralytics may not install packages by itself (YOLO_AUTOINSTALL off).

Run: python scripts/19_export_models.py
"""
import os
import sys
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402


def export_yolo(cfg):
    """YOLO11n -> ONNX with a fixed input of yolo_onnx_size (width x height)."""
    from ultralytics import YOLO
    width, height = cfg["yolo_onnx_size"]
    # Ultralytics writes the .onnx next to the .pt; then it gets its own name (the size is part of it)
    made = Path(YOLO(str(ROOT / cfg["yolo_model"])).export(format="onnx", imgsz=[height, width], dynamic=False,
                                                           simplify=False, opset=18))
    target = ROOT / cfg["yolo_onnx"]
    made.replace(target)
    print(f"saved {cfg['yolo_onnx']} (input {width} x {height})")


if __name__ == "__main__":
    export_yolo(load_config("app"))
