"""
Models: export the ready networks of the live app to ONNX, once. The app runs every network with onnxruntime
(src/app/onnx_models.py), so it needs neither PyTorch nor Ultralytics while it runs.
  - YOLO11n (COCO, models/yolo11n.pt) -> yolo_onnx in config/app.yaml, input yolo_onnx_size (416 x 256): our
    1280 x 720 frames shrink to 416 x 234 (+ grey bars). Measured 2026-11-16: 52-58 ms
    per frame with PyTorch at 640 -> 19 ms; close obstacles are found as well (COCO, the app's 15 classes: AP of
    large objects 0.601 -> 0.595), small far-away ones less (the voice ignores those anyway).
  - DINOv2 ViT-S/14 (Meta, Apache-2.0), the frozen network of both heads -> models/dinov2_vits14.onnx: photo
    224 x 224 -> 384 features (src/models/backbone.py). torch.hub downloads Meta's code and weights once into
    models/ (github.com/facebookresearch/dinov2). Checked: the ONNX file gives the same features as PyTorch.
  - the frozen ImageNet ResNet-18 -> models/resnet18_features.onnx (512 features): NOT used by the app, only by
    the speed comparison of 21_version_c.py (the ResNet-18 SVM, results/FINAL_RESULTS.md section 2).
Run again after an Ultralytics update. Ultralytics may not install packages by itself (YOLO_AUTOINSTALL off).
Run BEFORE 14_choose_model.py (it needs the DINOv2 features).

Run: python scripts/2_training/13_export_models.py
"""
import os
import sys
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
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


def export_dinov2():
    """DINOv2 ViT-S/14 -> ONNX (input 1 x 3 x 224 x 224, output 384 features), checked against PyTorch."""
    import numpy as np
    import torch
    from src.app.onnx_models import open_model
    from src.models.backbone import ONNX_PATH
    torch.hub.set_dir(str(ROOT / "models"))           # code + weights are downloaded into models/ once
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()

    class ImageOnly(torch.nn.Module):                  # DINOv2's forward(x, masks=None): export it with the image only
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model(x)                       # the class token after the last norm: 384 numbers
    torch.onnx.export(ImageOnly(net).eval(), torch.randn(1, 3, 224, 224), str(ONNX_PATH), input_names=["image"],
                      output_names=["features"], dynamo=False, opset_version=17)
    # check: the same features from the ONNX file as from PyTorch, on 3 random inputs
    session, worst = open_model(ONNX_PATH), 0.0
    for seed in range(3):
        x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            a = net(x).numpy()
        worst = max(worst, float(np.abs(a - session.run(None, {"image": x.numpy()})[0]).max()))
    print(f"saved {ONNX_PATH.relative_to(ROOT).as_posix()}; largest difference to PyTorch {worst:.1e}")


def export_resnet18_features(path=ROOT / "models" / "resnet18_features.onnx"):
    """The frozen ImageNet ResNet-18 -> ONNX (photo -> 512 features), checked against PyTorch. Not used by the app:
    only the speed comparison of the models in 21_version_c.py runs it (the ResNet-18 SVM)."""
    import numpy as np
    import torch
    from src.app.onnx_models import open_model
    from src.models.features import feature_extractor
    net = feature_extractor()
    torch.onnx.export(net, torch.randn(1, 3, 224, 224), str(path), input_names=["image"], output_names=["features"],
                      dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}}, dynamo=False)
    # check: the same features from the ONNX file as from PyTorch, on 3 random inputs
    session, worst = open_model(path), 0.0
    for seed in range(3):
        x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            a = net(x).numpy()
        worst = max(worst, float(np.abs(a - session.run(None, {"image": x.numpy()})[0]).max()))
    print(f"saved {path}; largest difference to PyTorch {worst:.1e}")


if __name__ == "__main__":
    export_yolo(load_config("app"))
    export_dinov2()
    export_resnet18_features()
