"""
Step 2b: label stairs photos that have no direction, one by one, full screen.
  default:           the Roboflow photos whose only box is the generic class "Stairs" (322)
  --mit-stairscase:  MIT Indoor 67's "stairscase" class (155), for later

Keys:  u = UP (the stairs go up from where the camera stands)
       d = DOWN (the stairs go down from where the camera stands)
       n = not usable (no stairs, both directions, too far away, ...)
       b = back one photo        q = quit (everything is already saved)
Saves to data/raw/stairs_manual_labels.csv (file,label) after every key and starts where you stopped.
Afterwards run 04_build_dataset.py and 05_make_splits.py: "u" / "d" photos join the up / down classes.

Run: python scripts/06_label_stairs.py   [--mit-stairscase]
"""
import sys
import collections
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import (MANUAL_LABELS, rel, read_csv, write_csv, clean_image,  # noqa: E402
                         mit_images, stairs_public_images)

WINDOW = "label stairs"
KEYS = {ord("u"): "up", ord("d"): "down", ord("n"): "not_usable"}
SCREEN_W, SCREEN_H = 1600, 900                       # 16:9 canvas, scaled to the screen in full-screen mode


def photos_to_label():
    """The list of photos to label (sorted, so the order is the same every time)."""
    if "--mit-stairscase" in sys.argv:
        mit_dir = ROOT / load_config("data")["mit_dir"]
        return sorted(p for p, c in mit_images(mit_dir) if c == "stairscase")
    return sorted(p for p, label, source in stairs_public_images() if label == "generic")


def screen(path, i, n, current):
    """The photo centred on a black 16:9 canvas (no stretching) with the instructions on top."""
    img, _ = clean_image(path, 2000)                 # same opening as everywhere (EXIF, RGB)
    img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    top = 90                                          # room for the text
    scale = min(SCREEN_W / img.shape[1], (SCREEN_H - top) / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
    canvas = np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)
    x = (SCREEN_W - img.shape[1]) // 2
    canvas[top:top + img.shape[0], x:x + img.shape[1]] = img
    line1 = f"{i + 1} / {n}    {path.name}" + (f"    current: {current}" if current else "")
    line2 = "u = UP (stairs go up from here)    d = DOWN (stairs go down)    n = not usable    b = back    q = quit"
    cv2.putText(canvas, line1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(canvas, line2, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return canvas


def wait_key():
    """Wait for a key. Closing the window counts as q."""
    while True:
        key = cv2.waitKey(100)
        if key != -1:
            return key & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")


photos = photos_to_label()
labels = {r["file"]: r["label"] for r in read_csv(MANUAL_LABELS)}     # also labels of the other set
i = next((k for k, p in enumerate(photos) if rel(p) not in labels), len(photos) - 1)   # first unlabelled
print(f"{len(photos)} photos, {sum(rel(p) in labels for p in photos)} already labelled, starting at {i + 1}")

cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
while 0 <= i < len(photos):
    cv2.imshow(WINDOW, screen(photos[i], i, len(photos), labels.get(rel(photos[i]))))
    key = wait_key()
    if key in KEYS:                                   # label it, save at once, go to the next photo
        labels[rel(photos[i])] = KEYS[key]
        write_csv(MANUAL_LABELS, [{"file": f, "label": lab} for f, lab in sorted(labels.items())], ["file", "label"])
        i += 1
    elif key == ord("b"):
        i = max(0, i - 1)
    elif key == ord("q"):
        break
cv2.destroyAllWindows()

done = collections.Counter(labels[rel(p)] for p in photos if rel(p) in labels)
print(f"labelled {sum(done.values())} / {len(photos)}: {dict(done)}  -> {rel(MANUAL_LABELS)}")
if sum(done.values()) == len(photos):
    print("all done. Next: python scripts/04_build_dataset.py  then  python scripts/05_make_splits.py")
