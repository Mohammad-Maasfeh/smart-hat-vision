"""Investigation (2026-11-16): the model files the speed tests need, all in .venv_bench/data/models
(models/ is only read, never written):
  - YOLO11n as ONNX and as OpenVINO, input 640x384, 416x256, 320x192 (16:9 frames: Ultralytics turns a 1280x720
    frame into 640x384 at imgsz 640, so these are the same shapes the app uses, not padded squares)
  - "shared trunk" heads: ResNet-18 conv1..layer3 ONCE (identical in both fine-tuned heads: only layer4 + fc were
    trained) + one small branch per head (layer4 + pool + fc). Checked against models/<head>_resnet18.onnx.
usage: .venv_bench\\Scripts\\python scripts/bench/export_models.py"""
import sys
import shutil
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".venv_bench" / "data" / "models"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from src.models.features import load_finetuned   # noqa: E402
from src.dataset import HEAD_CLASSES              # noqa: E402

SIZES = {640: (384, 640), 416: (256, 416), 320: (192, 320)}   # imgsz -> (height, width) for 16:9 frames


def export_yolo():
    from ultralytics import YOLO
    pt = OUT / "yolo11n.pt"
    if not pt.exists():
        shutil.copy(ROOT / "models" / "yolo11n.pt", pt)            # export writes next to the .pt: use a copy
    for size, hw in SIZES.items():
        for fmt in ("onnx", "openvino"):
            target = OUT / (f"yolo11n_{size}.onnx" if fmt == "onnx" else f"yolo11n_{size}_openvino_model")
            if target.exists():
                continue
            made = Path(YOLO(str(pt)).export(format=fmt, imgsz=list(hw), dynamic=False, simplify=True))
            made.rename(target)
            print("exported", target.name)


class Trunk(torch.nn.Module):
    """conv1 .. layer3 of a ResNet-18 (shared by both heads)"""
    def __init__(self, net):
        super().__init__()
        self.body = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)

    def forward(self, x):
        return self.body(x)


class Branch(torch.nn.Module):
    """layer4 + average pool + fc of one head"""
    def __init__(self, net):
        super().__init__()
        self.layer4, self.fc = net.layer4, net.fc

    def forward(self, x):
        return self.fc(torch.flatten(torch.nn.functional.adaptive_avg_pool2d(self.layer4(x), 1), 1))


def export_shared_heads():
    nets = {h: load_finetuned(h, len(HEAD_CLASSES[h])) for h in ("stairs", "place")}
    x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(Trunk(nets["stairs"]).eval(), x, str(OUT / "trunk_layer3.onnx"), input_names=["image"],
                      output_names=["trunk"], dynamo=False)
    t = Trunk(nets["stairs"]).eval()(x)
    for h, net in nets.items():
        torch.onnx.export(Branch(net).eval(), t, str(OUT / f"{h}_branch.onnx"), input_names=["trunk"],
                          output_names=["logits"], dynamo=False)
    # check: trunk + branch == the app's full model, on a few real-looking inputs
    trunk = ort.InferenceSession(str(OUT / "trunk_layer3.onnx"), providers=["CPUExecutionProvider"])
    for h in nets:
        full = ort.InferenceSession(str(ROOT / "models" / f"{h}_resnet18.onnx"), providers=["CPUExecutionProvider"])
        branch = ort.InferenceSession(str(OUT / f"{h}_branch.onnx"), providers=["CPUExecutionProvider"])
        diffs = []
        for seed in range(5):
            img = np.random.default_rng(seed).normal(0, 1, (1, 3, 224, 224)).astype(np.float32)
            a = full.run(None, {"image": img})[0]
            b = branch.run(None, {"trunk": trunk.run(None, {"image": img})[0]})[0]
            diffs.append(float(np.abs(a - b).max()))
        print(f"{h}: trunk + branch vs models/{h}_resnet18.onnx, largest logit difference {max(diffs):.2e}")


if __name__ == "__main__":
    export_shared_heads()
    export_yolo()
