"""
Step 5: checks of the live app's own code (the from-scratch lecture functions have tests/test_scratch.py).
Each check prints PASS or FAIL and what it measured; every row must say PASS.
  yolo     our YOLO11n runner (src/app/yolo.py) against Ultralytics with the same ONNX file, on 60 test photos
           (public + QU test splits of the place head: rooms with chairs, tables, people): the same objects
  speed    one frame through the app's pipeline (src/app/pipeline.py), ms per frame on 60 test photos
Uses the test photos only to run the models, never to choose anything.

Run: python tests/test_app.py [yolo speed ...]     (no names = every check)
"""
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import PROCESSED, read_csv         # noqa: E402

CFG = load_config("app")
RESULTS = []                                         # (check, PASS / FAIL, details)


def report(name, ok, details):
    RESULTS.append((name, "PASS" if ok else "FAIL", details))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {details}", flush=True)


def test_photos(n=60):
    """n photos of the place head's test splits (public and QU), spread evenly, as BGR arrays."""
    rows = [r for r in read_csv(PROCESSED / "place_manifest.csv") if r["split"] == "test"]
    rows = rows[::max(1, len(rows) // n)][:n]
    return [cv2.imread(str(ROOT / r["path"])) for r in rows]


def check_yolo():
    """The same objects as Ultralytics: same class, confidence within 0.01, box corners within 2 pixels."""
    from ultralytics import YOLO
    from src.app.yolo import detect, load_yolo
    path = ROOT / CFG["yolo_onnx"]
    ours = load_yolo(path)
    keep = [i for i, name in ours["names"].items() if name in CFG["keep_classes"]]
    theirs = YOLO(str(path), task="detect")
    width, height = ours["size"]
    total, worst_box, worst_conf, different = 0, 0.0, 0.0, 0
    for frame in test_photos():
        a = sorted(detect(ours, frame, CFG["yolo_conf"], keep, CFG["yolo_iou"]), key=lambda o: -o[4])
        r = theirs(frame, imgsz=[height, width], conf=CFG["yolo_conf"], iou=CFG["yolo_iou"], classes=keep,
                   device="cpu", verbose=False)[0]
        b = sorted(zip(r.boxes.xyxy.numpy().tolist(), r.boxes.conf.numpy().tolist(),
                       [r.names[int(k)] for k in r.boxes.cls.numpy()]), key=lambda o: -o[1])
        total += len(b)
        if len(a) != len(b) or any(x[5] != y[2] for x, y in zip(a, b)):
            different += 1
            continue
        for x, y in zip(a, b):
            worst_box = max(worst_box, float(np.abs(np.array(x[:4]) - np.array(y[0])).max()))
            worst_conf = max(worst_conf, abs(x[4] - y[1]))
    report("yolo", different == 0 and worst_box <= 2 and worst_conf <= 0.01,
           f"{total} objects in 60 photos; photos with other objects than Ultralytics: {different}; largest box "
           f"difference {worst_box:.2f} px, largest confidence difference {worst_conf:.4f}")


def check_speed():
    """ms per frame for the app's pipeline (light, YOLO, both heads), one frame at a time, after 5 warm-up frames."""
    from src.app.pipeline import load_models, process
    models, _ = load_models(CFG)
    on = {"obstacles": True, "stairs": True, "place": True}
    frames = [cv2.resize(f, (CFG["width"], CFG["height"])) for f in test_photos()]   # like camera frames
    for f in frames[:5]:
        process(f, models, CFG, on, True)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        process(f, models, CFG, on, True)
        times.append((time.perf_counter() - t0) * 1000)
    report("speed", True, f"{np.median(times):.1f} ms per frame (median; 90 % below {np.percentile(times, 90):.1f})")


CHECKS = {"yolo": check_yolo, "speed": check_speed}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        CHECKS[name]()
    print("\n| check | result | details |\n|---|---|---|")
    for row in RESULTS:
        print("| " + " | ".join(row) + " |")
    sys.exit(0 if all(r[1] == "PASS" for r in RESULTS) else 1)
