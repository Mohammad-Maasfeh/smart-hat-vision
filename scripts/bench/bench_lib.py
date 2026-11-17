"""Investigation helpers for the speed scripts in scripts/bench (2026-11-16). NOT used by the app.
  - environment(): the conditions of a measurement (charger / battery, load of other programs, GPU state)
  - stats(): mean / median / p90 of a list of times
  - model variants: YOLO11n through Ultralytics (PyTorch / ONNX / OpenVINO) or our own small ONNX Runtime path
    (needed for DirectML, which Ultralytics does not support), the heads as today or with a shared trunk,
    on the CPU, OpenVINO or DirectML."""
import os
import sys
import json
import time
import subprocess
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # Ultralytics must never pip-install anything during the tests
ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / ".venv_bench" / "data"
BMODELS = BENCH / "models"
RUNS = BENCH / "runs"
sys.path.insert(0, str(ROOT))
import numpy as np                 # noqa: E402
import cv2                         # noqa: E402
import psutil                      # noqa: E402
import onnxruntime as ort          # noqa: E402

SIZES = {640: (384, 640), 416: (256, 416), 320: (192, 320)}   # YOLO imgsz -> (height, width) for 16:9 frames


def environment(label=""):
    """What else was going on: power, CPU load of the whole system for 2 s, busy processes, GPU state."""
    battery = psutil.sensors_battery()
    procs = {}
    for p in psutil.process_iter(["name"]):
        try:
            p.cpu_percent(None)
            procs[p.pid] = p
        except psutil.Error:
            pass
    load = psutil.cpu_percent(interval=2)
    busy = []
    for pid, p in procs.items():
        try:
            c = p.cpu_percent(None) / psutil.cpu_count()
            if c >= 3:
                busy.append(f"{p.info['name']} {c:.0f}%")
        except psutil.Error:
            pass
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=pstate,power.draw,utilization.gpu,clocks.sm",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:                             # no NVIDIA tool: just say so
        gpu = f"nvidia-smi failed: {e}"
    scheme = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    return {"label": label, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "on_charger": bool(battery.power_plugged) if battery else None,
            "battery_percent": battery.percent if battery else None,
            "cpu_load_percent_2s": load, "busy_processes": busy, "gpu": gpu,
            "power_scheme": scheme.split("(")[-1].rstrip(")") if "(" in scheme else scheme}


def stats(values):
    """mean / median / p90 / n of a list of milliseconds"""
    v = np.array(values, dtype=float)
    if not len(v):
        return {"n": 0}
    return {"mean": round(float(v.mean()), 2), "median": round(float(np.median(v)), 2),
            "p90": round(float(np.percentile(v, 90)), 2), "n": int(len(v))}


def save_run(name, data):
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{name}_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(data, indent=1))
    return path


# ---------- ONNX Runtime / OpenVINO sessions ----------
def providers(device):
    """cpu | dml0 | dml1 (DirectML adapter 0 / 1)"""
    if device.startswith("dml"):
        return [("DmlExecutionProvider", {"device_id": int(device[3:])}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def onnx_runner(path, device="cpu"):
    """A function x -> first output, on ONNX Runtime (cpu / dml0 / dml1) or OpenVINO (device "openvino")."""
    if device == "openvino":
        import openvino as ov
        compiled = ov.Core().compile_model(str(path), "CPU")
        return lambda x: compiled(x)[0]
    opts = ort.SessionOptions()
    if os.environ.get("BENCH_ORT_NO_SPIN") == "1":     # spin_test.py: spinning threads of several sessions collide
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if device.startswith("dml"):                       # DirectML wants these two off
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(str(path), sess_options=opts, providers=providers(device))
    if device.startswith("dml") and "DmlExecutionProvider" not in s.get_providers():
        raise RuntimeError(f"DirectML did not load for {path.name} on {device}")
    name = s.get_inputs()[0].name
    return lambda x: s.run(None, {name: x})[0]


# ---------- the heads ----------
def heads_runner(kind, device="cpu"):
    """kind "separate": the app's two full ResNet-18 (models/<head>_resnet18.onnx);
    kind "shared": the trunk (conv1..layer3) once + two branches (identical results, see export_models.py).
    Returns f(image) -> (stairs logits, place logits); image = the app's 1x3x224x224 input."""
    if kind == "separate":
        s = onnx_runner(ROOT / "models" / "stairs_resnet18.onnx", device)
        p = onnx_runner(ROOT / "models" / "place_resnet18.onnx", device)
        return lambda x: (s(x), p(x))
    trunk = onnx_runner(BMODELS / "trunk_layer3.onnx", device)
    s = onnx_runner(BMODELS / "stairs_branch.onnx", device)
    p = onnx_runner(BMODELS / "place_branch.onnx", device)

    def run(x):
        t = trunk(x)
        return s(t), p(t)
    return run


# ---------- YOLO ----------
def letterbox(frame, hw):
    """Shrink the frame into (h, w) keeping its shape, grey bars, RGB, 0..1, 1x3xhxw (like Ultralytics)."""
    h, w = hw
    scale = min(h / frame.shape[0], w / frame.shape[1])
    nh, nw = round(frame.shape[0] * scale), round(frame.shape[1] * scale)
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (h - nh) // 2, (w - nw) // 2
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), scale, left, top


def nms_boxes(out, conf, classes, scale, left, top):
    """YOLO11 raw output (1, 84, N) -> [(x1, y1, x2, y2, conf, class)] in frame pixels (Ultralytics' own NMS)."""
    import torch
    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression
    det = non_max_suppression(torch.from_numpy(out), conf_thres=conf, iou_thres=0.7, classes=classes)[0].numpy()
    det[:, [0, 2]] = (det[:, [0, 2]] - left) / scale
    det[:, [1, 3]] = (det[:, [1, 3]] - top) / scale
    return det


def yolo_runner(fmt, size, device="cpu", conf=0.25, classes=None):
    """f(frame) -> boxes array (x1, y1, x2, y2, conf, class).
    fmt "ultralytics-pt": the app's call (Ultralytics, PyTorch, CPU); "ultralytics-onnx" / "ultralytics-openvino":
    Ultralytics with the exported file; "raw-onnx": our own letterbox + ONNX Runtime (cpu / dml0 / dml1 /
    openvino) + Ultralytics' NMS."""
    hw = SIZES[size]
    if fmt.startswith("ultralytics"):
        from ultralytics import YOLO
        path = {"ultralytics-pt": ROOT / "models" / "yolo11n.pt",
                "ultralytics-onnx": BMODELS / f"yolo11n_{size}.onnx",
                "ultralytics-openvino": BMODELS / f"yolo11n_{size}_openvino_model"}[fmt]
        model = YOLO(str(path), task="detect")
        imgsz = size if fmt == "ultralytics-pt" else list(hw)

        def run(frame):
            r = model(frame, imgsz=imgsz, conf=conf, classes=classes, device="cpu", verbose=False)[0]
            return np.concatenate([r.boxes.xyxy.numpy(), r.boxes.conf.numpy()[:, None],
                                   r.boxes.cls.numpy()[:, None]], 1)
        return run
    net = onnx_runner(BMODELS / f"yolo11n_{size}.onnx", device)

    def run(frame):
        x, scale, left, top = letterbox(frame, hw)
        return nms_boxes(net(x), conf, classes, scale, left, top)
    return run


def test_frames(n=60, step=12):
    """n frames spread over the test video (1280x720), as BGR arrays."""
    cap = cv2.VideoCapture(str(BENCH / "walk_test_fill.mp4"))
    frames, i = [], 0
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    cap.release()
    return frames
