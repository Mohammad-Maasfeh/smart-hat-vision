"""
Live app, the backup for the live demo: a test video with stairs and rooms, played by app.py with USE_VIDEO = True
(python app.py --video data/demo/demo_walk.mp4) when the hat camera cannot be used.
  - 12 test photos (never used for training), each shown DEMO_SECONDS seconds at 30 frames per second, like a
    30 FPS camera looking at it: QU and public photos, stairs going up / down and rooms (the list DEMO below)
  - the photos are chosen by a fixed "random" order (random_key, seed 42), NOT by whether the model gets them
    right; a photo in which YOLO11n sees a person is skipped (no faces)
  - each photo is stretched to 1280 x 720 (no crop, no black bars): the networks squeeze the frame back to a square,
    so they see the photo as it was
  -> data/demo/demo_walk.mp4 and data/demo/demo_walk.csv (when each photo starts, its class and file: the speed
     test 27_measure_speed.py measures the reaction time from it). data/demo/ is not in git (QU photos).
--public: the version for the GitHub Release (download_assets.py puts it at data/demo/demo_walk.mp4): only photos
  we may share (our QU photos and the CC BY 4.0 stairs sets Mendeley and Roboflow katti; README.md: the licences),
  no QU photo of data/qu_photos/not_shared.csv, and a stricter person check (YOLO11n at 1280 px, confidence 0.10).
  No office photo (only MIT Indoor 67 and Places365 have them, and they may not be shared): DEMO_PUBLIC below.
  -> data/demo/public/demo_walk.mp4 and .csv (the video above is not touched)

Run: python scripts/4_demo_and_tools/26_demo_video.py            (or with --public)
"""
import os
import sys
from pathlib import Path
import cv2

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import PROCESSED, random_key, read_csv, write_csv  # noqa: E402

OUT = ROOT / "data" / "demo"
DEMO_SECONDS, FPS, SIZE = 4, 30, (1280, 720)
DEMO = [("place", "corridor", "qu"), ("stairs", "up", "qu"), ("place", "classroom", "qu"), ("stairs", "down", "qu"),
        ("place", "elevator", "public"), ("stairs", "up", "public"), ("place", "office", "public"),
        ("stairs", "down", "public"), ("place", "bathroom", "public"), ("place", "corridor", "public"),
        ("stairs", "down", "qu"), ("place", "classroom", "public")]   # (head, class, QU or public photo)
# --public: "public" = a CC BY 4.0 stairs set; the rooms are QU photos (no office: see the docstring)
DEMO_PUBLIC = [("place", "corridor", "qu"), ("stairs", "up", "qu"), ("place", "classroom", "qu"), ("stairs", "down", "qu"),
               ("place", "elevator", "qu"), ("stairs", "up", "public"), ("place", "bathroom", "qu"),
               ("stairs", "down", "public"), ("place", "classroom", "qu"), ("place", "corridor", "qu"),
               ("stairs", "down", "qu"), ("stairs", "up", "public")]
SHAREABLE = {"qu", "mendeley", "roboflow_katti", "roboflow_manual"}   # sources whose photos we may share


def not_shared_qu():
    """(folder, name) of every QU photo in data/qu_photos/not_shared.csv: a person can be seen in it. A processed copy
    is data/processed/<head>/<class>/qu__<class>__<name>_<hash>.jpg, so its class folder and name find it."""
    lines = (ROOT / "data" / "qu_photos" / "not_shared.csv").read_text(encoding="utf-8").splitlines()
    rows = [line.split(",")[0] for line in lines[1:] if line and not line.startswith(("#", "path,"))]
    return {(Path(p).parent.name, Path(p).stem) for p in rows}


def shareable(r, hidden):
    """--public: a photo we may share (licence) and with no person seen in it by eye (not_shared.csv)."""
    if r["source"] not in SHAREABLE:
        return False
    name = Path(r["path"]).name
    return r["source"] != "qu" or (r["label"], name.split("__")[2].rsplit("_", 1)[0]) not in hidden


if __name__ == "__main__":
    from ultralytics import YOLO
    PUBLIC = "--public" in sys.argv[1:]
    if PUBLIC:
        OUT, DEMO = OUT / "public", DEMO_PUBLIC
    hidden = not_shared_qu() if PUBLIC else set()
    yolo = YOLO(str(ROOT / load_config("app")["yolo_model"]))   # only to skip photos with a person
    seed = load_config("data")["seed"]
    manifests = {h: read_csv(PROCESSED / f"{h}_manifest.csv") for h in ("stairs", "place")}   # the splits of both heads
    used, rows = set(), []                          # photos already in the video; the lines of demo_walk.csv
    OUT.mkdir(parents=True, exist_ok=True)
    # the video file: "mp4v" (MPEG-4) codec, 30 frames per second, 1280 x 720
    video = cv2.VideoWriter(str(OUT / "demo_walk.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for i, (head, label, source) in enumerate(DEMO):
        # the next test photo of this class and source in the fixed order: not used yet, no person in it
        candidates = sorted((r for r in manifests[head] if r["split"] == "test" and r["label"] == label
                             and (r["source"] == "qu") == (source == "qu") and r["path"] not in used
                             and (not PUBLIC or shareable(r, hidden))),
                            key=lambda r: random_key(seed, r["path"]))
        check = {"conf": 0.10, "imgsz": 1280} if PUBLIC else {"conf": 0.25}   # --public: stricter
        for r in candidates:                        # stop at the first one where YOLO11n finds no person (class 0)
            if len(yolo(str(ROOT / r["path"]), classes=[0], device="cpu", verbose=False, **check)[0].boxes) == 0:
                break
        else:                                       # no photo without a person (or none at all): never use one
            sys.exit(f"no {source} test photo of {head} / {label} without a person: change DEMO")
        used.add(r["path"])
        frame = cv2.resize(cv2.imread(str(ROOT / r["path"])), SIZE, interpolation=cv2.INTER_AREA)   # stretched
        for _ in range(DEMO_SECONDS * FPS):          # the same photo for DEMO_SECONDS seconds
            video.write(frame)
        # one line of demo_walk.csv: when the photo is on screen, and what it shows
        rows.append({"start_s": i * DEMO_SECONDS, "end_s": (i + 1) * DEMO_SECONDS, "head": head, "label": label,
                     "source": r["source"], "place": r["place"], "path": r["path"]})
        print(f"{i * DEMO_SECONDS:3d} s  {head:6s} {label:9s} {r['source']} {r['place']}  {r['path']}")
    video.release()                                 # finish the video file
    write_csv(OUT / "demo_walk.csv", rows, ["start_s", "end_s", "head", "label", "source", "place", "path"])
    where = OUT.relative_to(ROOT).as_posix()
    print(f"wrote {where}/demo_walk.mp4 ({len(DEMO) * DEMO_SECONDS} s) and {where}/demo_walk.csv")
