"""
Step 5, the backup for the live demo: a test video with stairs and rooms, played by Run_Smart_Hat_Video.bat
(python app.py --video data/demo/demo_walk.mp4) when the hat camera cannot be used.
  - 12 test photos (never used for training), each shown DEMO_SECONDS seconds at 30 frames per second, like a
    30 FPS camera looking at it: QU and public photos, stairs going up / down and rooms (the list DEMO below)
  - the photos are chosen by a fixed "random" order (random_key, seed 42), NOT by whether the model gets them
    right; a photo in which YOLO11n sees a person is skipped (no faces)
  - each photo is stretched to 1280 x 720 (no crop, no black bars): the networks squeeze the frame back to a square,
    so they see the photo as it was
  -> data/demo/demo_walk.mp4 and data/demo/demo_walk.csv (when each photo starts, its class and file: the speed
     test 34_measure_speed.py measures the reaction time from it). data/demo/ is not in git (QU photos).

Run: python scripts/33_demo_video.py
"""
import os
import sys
from pathlib import Path
import cv2

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import PROCESSED, random_key, read_csv, write_csv  # noqa: E402

OUT = ROOT / "data" / "demo"
DEMO_SECONDS, FPS, SIZE = 4, 30, (1280, 720)
DEMO = [("place", "corridor", "qu"), ("stairs", "up", "qu"), ("place", "classroom", "qu"), ("stairs", "down", "qu"),
        ("place", "elevator", "public"), ("stairs", "up", "public"), ("place", "office", "public"),
        ("stairs", "down", "public"), ("place", "bathroom", "public"), ("place", "corridor", "public"),
        ("stairs", "down", "qu"), ("place", "classroom", "public")]   # (head, class, QU or public photo)

if __name__ == "__main__":
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / load_config("app")["yolo_model"]))
    seed = load_config("data")["seed"]
    manifests = {h: read_csv(PROCESSED / f"{h}_manifest.csv") for h in ("stairs", "place")}
    used, rows = set(), []
    OUT.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(OUT / "demo_walk.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for i, (head, label, source) in enumerate(DEMO):
        # the next test photo of this class and source in the fixed order: not used yet, no person in it
        candidates = sorted((r for r in manifests[head] if r["split"] == "test" and r["label"] == label
                             and (r["source"] == "qu") == (source == "qu") and r["path"] not in used),
                            key=lambda r: random_key(seed, r["path"]))
        for r in candidates:
            if len(yolo(str(ROOT / r["path"]), conf=0.25, classes=[0], device="cpu", verbose=False)[0].boxes) == 0:
                break
        used.add(r["path"])
        frame = cv2.resize(cv2.imread(str(ROOT / r["path"])), SIZE, interpolation=cv2.INTER_AREA)
        for _ in range(DEMO_SECONDS * FPS):          # the same photo for DEMO_SECONDS seconds
            video.write(frame)
        rows.append({"start_s": i * DEMO_SECONDS, "end_s": (i + 1) * DEMO_SECONDS, "head": head, "label": label,
                     "source": r["source"], "place": r["place"], "path": r["path"]})
        print(f"{i * DEMO_SECONDS:3d} s  {head:6s} {label:9s} {r['source']} {r['place']}  {r['path']}")
    video.release()
    write_csv(OUT / "demo_walk.csv", rows, ["start_s", "end_s", "head", "label", "source", "place", "path"])
    print(f"wrote data/demo/demo_walk.mp4 ({len(DEMO) * DEMO_SECONDS} s) and data/demo/demo_walk.csv")
