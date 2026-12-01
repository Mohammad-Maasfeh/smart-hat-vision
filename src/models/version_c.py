"""Version C (2026-11-19, the course instructor's idea): no deep learning at all. One feature vector per photo, made
only from our own hand-made features (src/scratch/, plain NumPy), then an SVM per head (scripts/2_training/21_version_c.py):
  - HOG (src/scratch/hog.py): edge directions per small square, from our Sobel    -> the shapes (steps, doors, desks)
  - line features (src/scratch/line_features.py): from our Hough lines            -> steps: how many, how far apart,
                                                                                      shrinking upward or downward
  - HSV colour histograms (src/scratch/histograms.py): from our RGB -> HSV         -> the colours and light of a place
  - spatial layout: each of them for the whole picture AND for its top, middle and bottom thirds, joined (a
    staircase has its lines low in the picture, a corridor its lights at the top)
The settings (feature sizes, version_c in config/train.yaml) are chosen by cross-validation. Not used by the app."""
from pathlib import Path
import cv2
import numpy as np

from src.app.config import load_config
from src.scratch.color import to_gray
from src.scratch.filters import sobel
from src.scratch.histograms import hsv_histograms
from src.scratch.hog import hog
from src.scratch.line_features import line_features, main_lines
from src.scratch.stair_lines import detect_stairs

ROOT = Path(__file__).resolve().parents[2]          # project folder
PROCESSED = ROOT / "data" / "processed"
REGIONS = {"whole": (0, 1), "top": (0, 1 / 3), "middle": (1 / 3, 2 / 3), "bottom": (2 / 3, 1)}   # share of the height


def features(bgr, cfg, stairs_cfg):
    """One BGR picture -> {setting name: feature vector}, for every setting of cfg["settings"] (computed together:
    the slow part, the Hough lines, is the same for all). cfg = version_c in config/train.yaml; stairs_cfg =
    stair_lines in config/app.yaml (the classic detector's settings, chosen on the val split)."""
    size = cfg["size"]
    # the picture squeezed to size x size (no crop, like the networks' input), RGB; gray and its Sobel gradient
    # why every photo gets the same size: the SVM needs the same number of features from every photo
    small = np.ascontiguousarray(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    magnitude, direction = sobel(to_gray(small))
    magnitude[[0, -1], :] = 0                        # the zero border of our convolution makes fake edges there:
    magnitude[:, [0, -1]] = 0                        # no gradient on the border (scikit-image does the same)
    # the lines: our classic stair detector's chain on the photo itself (shrunk to about 320 px wide), then only
    # the real edges among its Hough lines (main_lines)
    _, steps = detect_stairs(np.ascontiguousarray(bgr[:, :, ::-1]), stairs_cfg)
    line_h, line_w = steps["gray"].shape
    lines = main_lines(steps["lines"], line_w, stairs_cfg, cfg["line_min_share"])

    out = {}
    for name, s in cfg["settings"].items():
        blocks = hog(magnitude, direction, s["cell"], cfg["orientations"])          # (block rows, cols, 36)
        centres = (np.arange(blocks.shape[0]) + 1) * s["cell"] / size     # height of each block row's centre, 0-1
        parts = [blocks.ravel()]                     # the whole HOG grid: where in the picture which edges are
        # why the thirds: the same line means a step when it is low in the picture,
        # and a lamp or a shelf when it is high
        for top, bottom in REGIONS.values():
            rows = slice(round(top * size), round(bottom * size))
            parts.append(blocks[(centres >= top) & (centres < bottom)].mean(axis=(0, 1)))   # the region's mean HOG
            parts.append(hsv_histograms(small[rows], s["bins"], cfg["hue_min_saturation"]))
            parts.append(line_features(lines, line_w, line_h, top, bottom))
        parts.append([len(steps["stair_lines"])])    # the classic detector's evenly spaced lines (its own answer)
        out[name] = np.concatenate(parts)
    return out


def cached_features(head, paths, cfg=None):
    """{setting name: features of the given photos (one row per photo)}, cached in
    data/processed/features_<head>_version_c.npz; computed again when the photos or the settings change
    (CPU, about 1 min per 1 000 photos)."""
    cfg = cfg or load_config("train")["version_c"]
    stairs_cfg = load_config("app")["stair_lines"]
    cache = PROCESSED / f"features_{head}_version_c.npz"
    # why a stamp: with other settings the saved features would be wrong, so they are computed again
    stamp = repr((cfg, stairs_cfg))                  # the settings the cache was made with
    if cache.exists():
        data = np.load(cache)
        if list(data["paths"]) == list(paths) and str(data["stamp"]) == stamp:
            return {name: data[name] for name in cfg["settings"]}
    print(f"computing the Version C features of {len(paths)} photos (CPU, about a minute per 1 000) ...", flush=True)
    rows = [features(cv2.imread(str(ROOT / p)), cfg, stairs_cfg) for p in paths]
    out = {name: np.stack([r[name] for r in rows]) for name in cfg["settings"]}
    np.savez(cache, paths=np.array(paths), stamp=np.array(stamp), **out)
    return out
