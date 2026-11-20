"""
Data, for the report: sample grids of our dataset (no faces).
  - results/dataset_stairs.jpg and results/dataset_place.jpg: 8 photos per class of the train split, a fixed
    "random" choice (random_key, seed 42), with the source of each photo
  - results/dataset_qu.jpg: one photo of every QU place (our own hat-camera photos), with the place and the class
Privacy: a photo in which YOLO11n (models/yolo11n.pt at 640, confidence >= 0.25) sees a person is never used, and
the grids were also checked by eye.

Run: python scripts/1_data/12_dataset_grids.py
"""
import os
import sys
from pathlib import Path
import cv2
import numpy as np

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, random_key, read_csv  # noqa: E402

CELL_W, CELL_H, TEXT_H = 200, 150, 34


def has_person(yolo, path):
    """True when YOLO11n sees a person in the photo (then it is not shown: no faces in the report)."""
    r = yolo(str(ROOT / path), conf=0.25, classes=[0], device="cpu", verbose=False)[0]
    return len(r.boxes) > 0


def cell(path, lines):
    """One photo fitted into a white cell, with up to two lines of text below it."""
    img = cv2.imread(str(ROOT / path))
    scale = min((CELL_W - 4) / img.shape[1], (CELL_H - 4) / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    out = np.full((CELL_H + TEXT_H, CELL_W, 3), 255, np.uint8)
    oy, ox = (CELL_H - img.shape[0]) // 2, (CELL_W - img.shape[1]) // 2
    out[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
    for i, line in enumerate(lines):
        cv2.putText(out, line, (4, CELL_H + 13 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def grid(cells, cols, title):
    """Cells in rows of `cols`, a title bar on top."""
    blank = np.full_like(cells[0], 255)
    cells = cells + [blank] * (-len(cells) % cols)
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    bar = np.full((30, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar] + rows)


if __name__ == "__main__":
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / load_config("app")["yolo_model"]))   # only to find people (privacy)
    seed = load_config("data")["seed"]
    skipped = 0                                     # photos left out because of a person

    # 8 photos per class (train split, public and QU), a fixed choice
    for head, classes in HEAD_CLASSES.items():
        rows = [r for r in read_csv(PROCESSED / f"{head}_manifest.csv") if r["split"] == "train"]
        cells = []
        for c in classes:
            # the photos of this class in a fixed "random" order (the same order on every run)
            mine = sorted((r for r in rows if r["label"] == c), key=lambda r: random_key(seed, r["path"]))
            chosen = []
            for r in mine:                           # the first 8 without a person
                if len(chosen) == 8:
                    break
                if has_person(yolo, r["path"]):
                    skipped += 1
                    continue
                chosen.append(r)
            # text below each photo: the class, then the source (and the place for a QU photo)
            cells += [cell(r["path"], [c, r["source"] + (f" {r['place']}" if r["place"] else "")]) for r in chosen]
        image = grid(cells, 8, f"{head} head: 8 photos per class (train split; one class per row)")
        cv2.imwrite(str(ROOT / "results" / f"dataset_{head}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"wrote results/dataset_{head}.jpg")

    # one photo of every QU place (both heads; the first photo of the place that has no person)
    qu = {}                                         # (place, up / down / room) -> its photo
    for head in HEAD_CLASSES:
        for r in read_csv(PROCESSED / f"{head}_manifest.csv"):
            # a staircase can have an up and a down photo; any room class of a place counts as one "room"
            key = (r["place"], r["label"] if r["label"] in ("up", "down") else "room")
            # QU only, never the "final" photos, no stairs "none" photos, and the first photo of each key
            if r["source"] == "qu" and r["split"] != "final" and key not in qu and r["label"] != "none":
                if has_person(yolo, r["path"]):
                    skipped += 1
                    continue
                qu[key] = r
    # sorted by place; text: the place and class, then its split
    cells = [cell(r["path"], [f"{place}: {r['label']}", f"{r['split']} split"]) for (place, _), r in sorted(qu.items())]
    image = grid(cells, 8, f"our QU photos (hat camera, Qatar University): one photo per place and class, "
                           f"{len(cells)} in all")
    cv2.imwrite(str(ROOT / "results" / "dataset_qu.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote results/dataset_qu.jpg ({len(cells)} photos); {skipped} photos skipped (a person)")
