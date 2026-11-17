"""Investigation (2026-11-16), items 3 and 4: the time of every model variant on its own (one frame at a time, like
the live app), on 60 frames of the test video: pre-processing, YOLO11n (format x input size x device), the two
heads (separate as today, or with the shared trunk) and lighter / stronger backbones, on the CPU (ONNX Runtime),
OpenVINO (CPU) and DirectML (GPU adapters 0 and 1). For DirectML it also records how busy the NVIDIA GPU was
(nvidia-smi), to know which adapter number is the NVIDIA one.
usage: .venv_bench\\Scripts\\python scripts/bench/variants_speed.py --label charger [--only yolo|heads|backbones|pre]"""
import argparse
import subprocess
import threading
import time
import numpy as np
import cv2
from PIL import Image

from bench_lib import (BENCH, ROOT, SIZES, environment, heads_runner, onnx_runner, save_run, stats, test_frames,
                       yolo_runner)
from src.app.config import load_config
from src.models.heads import to_input
from src.scratch.color import light_level

CFG = load_config("app")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def fast_input(frame):
    """A faster pre-processing to compare with the app's to_input: OpenCV resize + NumPy normalisation."""
    small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((small - MEAN) / STD).transpose(2, 0, 1)[None])


def gpu_busy(stop, samples):
    """Poll the NVIDIA GPU utilisation (%) every 0.2 s until stop is set."""
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            samples.append(int(out.splitlines()[0]))
        except Exception:
            pass
        time.sleep(0.2)


def timed(fn, inputs, warmup=10, watch_gpu=False):
    """median / mean / p90 ms of fn over the inputs (after warm-up); optionally the NVIDIA GPU use meanwhile."""
    for x in inputs[:warmup]:
        fn(x)
    stop, samples = threading.Event(), []
    if watch_gpu:
        threading.Thread(target=gpu_busy, args=(stop, samples), daemon=True).start()
    ms = []
    for x in inputs:
        t = time.perf_counter()
        fn(x)
        ms.append((time.perf_counter() - t) * 1000)
    stop.set()
    out = stats(ms)
    if watch_gpu:
        out["nvidia_util_max"] = max(samples) if samples else None
        out["nvidia_util_mean"] = round(float(np.mean(samples)), 1) if samples else None
    return out


def export_backbone(name):
    """ONNX of a frozen feature extractor (weights already downloaded by backbones_cv.py)."""
    import os
    os.environ["TORCH_HOME"] = str(BENCH / "weights")
    import torch
    path = BENCH / "models" / f"bb_{name}.onnx"
    if path.exists():
        return path
    import importlib.util
    spec = importlib.util.spec_from_file_location("bb", ROOT / "scripts" / "bench" / "backbones_cv.py")
    bb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bb)
    class ImageOnly(torch.nn.Module):            # DINOv2's forward(x, masks=None): export it with the image only
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)

    model = ImageOnly(bb.BACKBONES[name][0]()).eval()
    torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(path), input_names=["image"], output_names=["f"],
                      dynamo=False, opset_version=17)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--only", choices=["pre", "yolo", "heads", "backbones"])
    parser.add_argument("--devices", default="cpu,openvino,dml0,dml1")
    args = parser.parse_args()
    devices = args.devices.split(",")
    env = environment(args.label)
    print(env)
    frames = test_frames(60)
    images = [to_input(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames]
    from ultralytics import YOLO
    names = YOLO(str(ROOT / "models" / "yolo11n.pt")).names
    keep = [i for i, n in names.items() if n in CFG["keep_classes"]]
    rows = []

    def add(group, variant, device, result, note=""):
        rows.append({"group": group, "variant": variant, "device": device, **result, "note": note})
        print(f"{group:10s} {variant:34s} {device:9s} median {result.get('median')} ms  p90 {result.get('p90')}"
              + (f"  NVIDIA busy max {result.get('nvidia_util_max')}%" if "nvidia_util_max" in result else "")
              + (f"  {note}" if note else ""))

    if args.only in (None, "pre"):
        add("pre", "light_level (scratch, every 8th px)", "cpu",
            timed(lambda f: light_level(f[::8, ::8, ::-1], CFG["light_dark_below"], CFG["light_dim_below"]), frames))
        add("pre", "to_input (app: PIL + torchvision)", "cpu",
            timed(lambda f: to_input(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))), frames))
        add("pre", "fast_input (cv2.resize + NumPy)", "cpu", timed(fast_input, frames))
        jpg = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for f in frames]
        add("pre", "MJPG decode estimate (imdecode 720p q90)", "cpu", timed(lambda b: cv2.imdecode(b, 1), jpg))
        # does the faster pre-processing change the heads' answers? (top class + largest probability change)
        heads = heads_runner("separate", "cpu")
        soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        same, diff = 0, 0.0
        for f, x in zip(frames, images):
            a, b = heads(x), heads(fast_input(f))
            for za, zb in zip(a, b):
                pa, pb = soft(za[0]), soft(zb[0])
                same += int(pa.argmax() == pb.argmax())
                diff = max(diff, float(np.abs(pa - pb).max()))
        add("pre", "fast_input vs to_input: same top class", "cpu", {"median": None},
            f"{same} of {2 * len(frames)} head answers the same; largest probability change {diff:.3f}")

    if args.only in (None, "yolo"):
        for size in SIZES:
            add("yolo", f"ultralytics-pt {size} (app = 640)", "cpu",
                timed(yolo_runner("ultralytics-pt", size, classes=keep), frames))
            add("yolo", f"ultralytics-onnx {size}", "cpu", timed(yolo_runner("ultralytics-onnx", size, classes=keep), frames))
            add("yolo", f"ultralytics-openvino {size}", "cpu",
                timed(yolo_runner("ultralytics-openvino", size, classes=keep), frames))
            for dev in devices:
                try:
                    add("yolo", f"raw-onnx {size}", dev, timed(yolo_runner("raw-onnx", size, dev, classes=keep), frames,
                                                               watch_gpu=dev.startswith("dml")))
                except Exception as e:
                    add("yolo", f"raw-onnx {size}", dev, {"median": None}, f"FAILED {type(e).__name__}: {str(e)[:120]}")

    if args.only in (None, "heads"):
        for kind in ("separate", "shared"):
            for dev in devices:
                try:
                    add("heads", f"both heads, {kind}", dev, timed(heads_runner(kind, dev), images,
                                                                   watch_gpu=dev.startswith("dml")))
                except Exception as e:
                    add("heads", f"both heads, {kind}", dev, {"median": None}, f"FAILED {type(e).__name__}: {str(e)[:120]}")
        one = onnx_runner(ROOT / "models" / "stairs_resnet18.onnx", "cpu")
        add("heads", "one head (stairs, full ResNet-18)", "cpu", timed(one, images))

    if args.only in (None, "backbones"):
        for name in ("resnet18_imagenet", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0",
                     "dinov2_vits14", "clip_vitb32"):
            try:
                path = export_backbone(name)
            except Exception as e:
                add("backbone", name, "-", {"median": None}, f"ONNX export FAILED {type(e).__name__}: {str(e)[:100]}")
                continue
            for dev in devices:
                try:
                    add("backbone", name, dev, timed(onnx_runner(path, dev), images, watch_gpu=dev.startswith("dml")))
                except Exception as e:
                    add("backbone", name, dev, {"median": None}, f"FAILED {type(e).__name__}: {str(e)[:120]}")

    env_end = environment(args.label + " (end)")
    print("saved", save_run(f"variants_{args.label}", {"env": env, "env_end": env_end, "rows": rows}))
