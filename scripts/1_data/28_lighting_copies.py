"""
Data: lighting copies of the TRAINING photos (2026-11-22), for the candidate v1.2 (29_lighting_train.py).
Every train and val photo of both heads (the photos the models may learn from and choose their settings on) gets a
copy at every changed light level of config/train.yaml (lighting: x1.5 brighter, x0.7 to x0.08 darker), made by
src/models/lighting.py exactly like the lighting test of 30_lighting_test.py: darker pixels, a slight blur and camera
noise that grow as it gets darker, the camera's JPEG compression. The file holds exactly that camera JPEG.
NEVER a copy of a test photo (public or QU): the test photos stay unseen. A copy keeps its photo's label, source,
QU place, split and duplicate group, so the QU place split and the folds stay exactly as they are.
  data/processed/lighting_train/<head>/x<level>/<class>/<the photo's file name>
  data/processed/lighting_train/<head>_manifest.csv   path, source_path, level, label, source, place, split, dup_group
Re-runnable: copies already there are kept.

Run: python scripts/1_data/28_lighting_copies.py
"""
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, write_csv  # noqa: E402
from src.models.lighting import relight_jpeg        # noqa: E402

OUT = PROCESSED / "lighting_train"
COLUMNS = ["path", "source_path", "level", "label", "source", "place", "split", "dup_group"]
README = """Lighting copies of the TRAINING photos (2026-11-22), made by scripts/1_data/28_lighting_copies.py.

Every train and val photo of data/processed/<head>_manifest.csv at six other light levels, as the hat camera would
see it: x1.5 = brighter (over-exposed), x0.7 = slightly dim, x0.5 = half dark, x0.3 = dark, x0.15 = very dark,
x0.08 = almost fully dark. Darker = every pixel x the level, a slight blur and camera noise that grow as it gets
darker, then the camera's JPEG compression (settings: lighting in config/train.yaml; code: src/models/lighting.py).

No test photo has a copy: the test photos are only used to measure. Each copy keeps the label, source, QU place,
split and duplicate group of its photo (<head>_manifest.csv here), so the split by place stays exactly as it was.
Used by scripts/2_training/29_lighting_train.py to train the candidate v1.2. Our QU photos are among them: these
files stay on the team's laptops (not in git).
"""

if __name__ == "__main__":
    cfg = load_config("train")["lighting"]
    levels = [lv for lv in cfg["levels"] if lv != 1.0]   # x1.0 is the photo itself
    OUT.mkdir(exist_ok=True)
    (OUT / "README.txt").write_text(README, encoding="utf-8")
    for head in HEAD_CLASSES:
        # the training photos only: train and val, never test or "final"
        rows = [r for r in read_csv(PROCESSED / f"{head}_manifest.csv") if r["split"] in ("train", "val")]
        out_rows, made = [], 0
        for n, r in enumerate(rows, start=1):
            img = None                               # the photo is opened only when a copy is missing
            for level in levels:
                path = OUT / head / f"x{level}" / r["label"] / Path(r["path"]).name
                if not path.exists():
                    if img is None:
                        img = cv2.imread(str(ROOT / r["path"]))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(relight_jpeg(img, level, cfg, r["path"]))   # the noise is seeded by the path
                    made += 1
                # the copy keeps everything of its photo (label, QU place, split, group), plus where it comes from
                out_rows.append({"path": path.relative_to(ROOT).as_posix(), "source_path": r["path"], "level": level,
                                 "label": r["label"], "source": r["source"], "place": r["place"], "split": r["split"],
                                 "dup_group": r["dup_group"]})
            if n % 200 == 0 or n == len(rows):
                print(f"{head}: {n} / {len(rows)} photos", flush=True)
        write_csv(OUT / f"{head}_manifest.csv", out_rows, COLUMNS)
        qu = sum(r["source"] == "qu" for r in rows)
        print(f"{head}: {len(rows)} training photos ({qu} QU) x {len(levels)} levels = {len(out_rows)} copies "
              f"({made} made now) -> data/processed/lighting_train/{head}_manifest.csv")
