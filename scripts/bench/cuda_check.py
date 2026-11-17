"""Investigation (2026-11-16), item 4: does ONNX Runtime's CUDA execution provider work on this laptop with Smart
App Control ON? Runs in .venv_bench/cuda_env (onnxruntime-gpu 1.26.0, the last CUDA 12 build; CUDA and cuDNN
from NVIDIA's pip packages, no CUDA toolkit installed). Times YOLO11n (640 / 320) and the heads (full and shared
trunk) on CUDA vs CPU with the same inputs, and checks the outputs agree. Inputs are random arrays of the right
shape (timing only; the results are compared CUDA vs CPU).
usage: .venv_bench\\cuda_env\\Scripts\\python scripts/bench/cuda_check.py --label charger"""
import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
BM = ROOT / ".venv_bench" / "data" / "models"
MODELS = {"yolo11n 640x384": (BM / "yolo11n_640.onnx", (1, 3, 384, 640)),
          "yolo11n 320x192": (BM / "yolo11n_320.onnx", (1, 3, 192, 320)),
          "one head (stairs full ResNet-18)": (ROOT / "models" / "stairs_resnet18.onnx", (1, 3, 224, 224)),
          "shared trunk (conv1..layer3)": (BM / "trunk_layer3.onnx", (1, 3, 224, 224))}


def time_session(s, x, n=100):
    name = s.get_inputs()[0].name
    for _ in range(10):
        s.run(None, {name: x})
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = s.run(None, {name: x})[0]
        t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 2), round(float(np.percentile(t, 90)), 2), out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    res = {"label": args.label, "ort": ort.__version__, "time": time.strftime("%H:%M:%S")}
    try:
        ort.preload_dlls()                               # CUDA / cuDNN DLLs from the nvidia-* pip packages
        res["preload_dlls"] = "ok"
    except Exception as e:
        res["preload_dlls"] = f"FAILED {type(e).__name__}: {e}"
    res["providers_available"] = ort.get_available_providers()
    rows = []
    for name, (path, shape) in MODELS.items():
        x = np.random.default_rng(0).random(shape, dtype=np.float32)
        row = {"model": name}
        cpu = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        row["cpu_median_ms"], row["cpu_p90_ms"], ref = time_session(cpu, x)
        try:
            s = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            row["providers_used"] = s.get_providers()
            if "CUDAExecutionProvider" not in s.get_providers():
                raise RuntimeError("CUDA provider did not load (fell back to the CPU)")
            row["cuda_median_ms"], row["cuda_p90_ms"], out = time_session(s, x)
            row["max_diff_vs_cpu"] = float(np.abs(out - ref).max())
        except Exception as e:
            row["cuda"] = f"FAILED {type(e).__name__}: {str(e)[:300]}"
        rows.append(row)
        print(row)
    res["rows"] = rows
    res["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=pstate,power.draw,clocks.sm", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    out = ROOT / ".venv_bench" / "data" / "runs" / f"cuda_{args.label}_{time.strftime('%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(res["preload_dlls"], res["providers_available"], "saved", out)
