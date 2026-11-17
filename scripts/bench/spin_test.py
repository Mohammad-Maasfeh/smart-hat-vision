"""Investigation (2026-11-16), item 3: do the app's separate ONNX Runtime sessions (and YOLO's PyTorch threads) slow
each other down? After a run, ONNX Runtime's worker threads keep spinning for a while (default); with two sessions
taking turns, each one's spinning threads compete with the other's work. Measured on 60 test-video frames:
one head alone, both heads in turn (default / spinning off / 4 threads each), and the app's sequence
(YOLO PyTorch 640 -> stairs -> place) with ONNX Runtime spinning on and off.
usage: .venv_bench\\Scripts\\python scripts/bench/spin_test.py --label charger"""
import argparse
import time
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image

from bench_lib import ROOT, environment, save_run, stats, test_frames
from src.app.config import load_config
from src.models.heads import to_input


def session(path, spinning=True, threads=0):
    o = ort.SessionOptions()
    if not spinning:
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if threads:
        o.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), sess_options=o, providers=["CPUExecutionProvider"])
    return lambda x: s.run(None, {"image": x})[0]


def timed(fn, items, warmup=10):
    for x in items[:warmup]:
        fn(x)
    ms = []
    for x in items:
        t = time.perf_counter()
        fn(x)
        ms.append((time.perf_counter() - t) * 1000)
    return stats(ms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    cfg = load_config("app")
    env = environment(args.label)
    frames = test_frames(60)
    images = [to_input(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames]
    S, P = ROOT / "models" / "stairs_resnet18.onnx", ROOT / "models" / "place_resnet18.onnx"
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / "models" / "yolo11n.pt"))
    keep = [i for i, n in yolo.names.items() if n in cfg["keep_classes"]]
    yolo_call = lambda f: yolo(f, conf=cfg["yolo_conf"], classes=keep, device="cpu", verbose=False)
    # every configuration once per round, 3 rounds, interleaved: a burst of other load hits all of them alike
    pairs = list(zip(frames, images))
    tests = {}
    s1 = session(S)
    tests["one head alone (default)"] = (lambda fx: s1(fx[1]))
    for name, kw in (("default", {}), ("spinning off", {"spinning": False}), ("4 threads each", {"threads": 4}),
                     ("spinning off, 4 threads each", {"spinning": False, "threads": 4})):
        a, b = session(S, **kw), session(P, **kw)
        tests[f"both heads in turn ({name})"] = (lambda fx, a=a, b=b: (a(fx[1]), b(fx[1])))
    tests["YOLO PyTorch 640 alone"] = (lambda fx: yolo_call(fx[0]))
    for name, kw in (("default", {}), ("ORT spinning off", {"spinning": False})):
        a, b = session(S, **kw), session(P, **kw)
        tests[f"app sequence YOLO -> stairs -> place ({name})"] = (lambda fx, a=a, b=b: (yolo_call(fx[0]), a(fx[1]), b(fx[1])))
        tests[f"app sequence YOLO -> stairs only ({name})"] = (lambda fx, a=a: (yolo_call(fx[0]), a(fx[1])))
    samples = {k: [] for k in tests}
    for rnd in range(3):
        for k, fn in tests.items():
            for fx in pairs[:5]:
                fn(fx)                                       # warm-up of this configuration
            for fx in pairs[rnd * 20:(rnd + 1) * 20]:
                t = time.perf_counter()
                fn(fx)
                samples[k].append((time.perf_counter() - t) * 1000)
    rows = {k: stats(v) for k, v in samples.items()}
    for k, v in rows.items():
        print(f"{k:55s} median {v['median']} ms  p90 {v['p90']}")
    print("saved", save_run(f"spin_{args.label}", {"env": env, "rows": rows}))
