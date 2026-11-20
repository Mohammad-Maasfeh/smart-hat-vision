"""
Version C (for the report): one photo through Version C's own feature code (src/models/version_c.py and
src/scratch/), drawn as one figure -> results/version_c_features.png
  1. the photo and its top / middle / bottom thirds (every feature is computed for the whole picture and each third)
  2. its Sobel edges (our sobel, on the 128 x 128 copy the features use)
  3. the HOG cells: in every cell the edge directions, each drawn as a short line, longer = stronger
  4. the Hough lines: all lines of our Hough step (thin) and the real edges kept by main_lines (thick), with the
     line features of the whole picture
  5. the HSV colour histograms (hue: coloured pixels only; saturation; value) for the whole picture and each third
  6. the line features per third
The feature sizes are those Version C kept for the stairs head (results/stairs_version_c.json).

Run: python scripts/3_evaluation/22_version_c_figure.py [--image data/processed/stairs/<class>/<photo>.jpg]
"""
import sys
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.models.version_c import REGIONS, features  # noqa: E402
from src.scratch.color import to_gray, rgb_to_hsv   # noqa: E402
from src.scratch.filters import sobel               # noqa: E402
from src.scratch.histograms import histogram        # noqa: E402
from src.scratch.hog import cell_histograms         # noqa: E402
from src.scratch.line_features import line_features, main_lines  # noqa: E402
from src.scratch.stair_lines import detect_stairs, line_y  # noqa: E402

PHOTO = "data/processed/stairs/up/qu__up__stairK_003_234d11.jpg"     # a QU staircase going up, train split
INK, MUTED, SURFACE = "#2b2b2a", "#8a8987", "#fcfcfb"
SERIES = {"whole": ("#2a78d6", "o", "-"), "top": ("#eb6834", "s", "--"),      # the reference palette's first four
          "middle": ("#1baf7a", "^", "-."), "bottom": ("#eda100", "D", ":")}   # slots (validated), + marker and dash


def hog_drawing(ax, hist, cell, size):
    """HOG cells as lines: in each cell, one line per direction bin through the cell centre, along the edge
    (90 degrees from the gradient), its length proportional to that bin's strength."""
    bins = hist.shape[2]
    top = hist.max() or 1.0
    for r in range(hist.shape[0]):
        for c in range(hist.shape[1]):
            cy, cx = (r + 0.5) * cell, (c + 0.5) * cell
            for k in range(bins):
                edge = np.radians((k + 0.5) * 180 / bins + 90)     # the edge runs across the gradient
                half = 0.48 * cell * hist[r, c, k] / top
                ax.plot([cx - half * np.cos(edge), cx + half * np.cos(edge)],
                        [cy - half * np.sin(edge), cy + half * np.sin(edge)], color=INK, linewidth=1)
    ax.set(xlim=(0, size), ylim=(size, 0), aspect="equal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=PHOTO)
    path = parser.parse_args().image
    # Version C's settings (config/train.yaml), the stair-line detector's settings (config/app.yaml), and the
    # feature setting that 21_version_c.py kept for the stairs head
    vc_cfg, stairs_cfg = load_config("train")["version_c"], load_config("app")["stair_lines"]
    setting = json.loads((ROOT / "results" / "stairs_version_c.json").read_text())["setting"]
    s, size = vc_cfg["settings"][setting], vc_cfg["size"]   # s: cell size and bins of that setting
    bgr = cv2.imread(str(ROOT / path))
    rgb = bgr[:, :, ::-1]                           # OpenCV reads BGR; matplotlib shows RGB

    # exactly what Version C computes (src/models/version_c.py)
    small = np.ascontiguousarray(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    magnitude, direction = sobel(to_gray(small))
    magnitude[[0, -1], :], magnitude[:, [0, -1]] = 0, 0   # no edges on the outer border (fake ones from the padding)
    hist = cell_histograms(magnitude, direction, s["cell"], vc_cfg["orientations"])   # HOG: directions per cell
    _, steps = detect_stairs(np.ascontiguousarray(rgb), stairs_cfg)   # our Hough lines, from the detector's steps
    h, w = steps["gray"].shape
    kept = main_lines(steps["lines"], w, stairs_cfg, vc_cfg["line_min_share"])   # only the real edges
    vector = features(bgr, {**vc_cfg, "settings": {setting: s}}, stairs_cfg)[setting]   # all features (for the title)

    # quiet colours and one font size for the whole figure; 2 rows of 4 panels
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": MUTED, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    label = Path(path).parts[-2]                    # the class is the folder name: .../<class>/<photo>.jpg
    fig.suptitle(f"Version C: the hand-made features of one QU stairs photo ({Path(path).name}, true class: {label})"
                 f" -> {len(vector):,} numbers, then an SVM", fontsize=12)

    # 1. the photo and its thirds
    ax = axes[0, 0]
    ax.imshow(rgb)
    # skip "whole"; for each third a white line at its top edge (not at 0) and its name in the middle
    for name, (top, bottom) in list(REGIONS.items())[1:]:
        if top > 0:
            ax.axhline(top * rgb.shape[0], color="white", linewidth=2)
        ax.text(8, (top + bottom) / 2 * rgb.shape[0], name, color="white", fontsize=11, va="center",
                bbox={"facecolor": INK, "alpha": 0.6, "pad": 2, "edgecolor": "none"})
    ax.set_title("1. the photo; every feature for the whole picture\nand for its top, middle and bottom thirds")
    ax.axis("off")

    # 2. Sobel edges
    ax = axes[0, 1]
    ax.imshow(magnitude, cmap="gray")
    ax.set_title(f"2. Sobel edge strength (our sobel)\non the {size} x {size} copy")
    ax.axis("off")

    # 3. HOG cells
    ax = axes[0, 2]
    hog_drawing(ax, hist, s["cell"], size)
    ax.set_title(f"3. HOG: edge directions in each {s['cell']} x {s['cell']} px cell\n"
                 f"({vc_cfg['orientations']} directions; longer = stronger)")
    ax.set_xticks([])
    ax.set_yticks([])

    # 4. Hough lines: all of them, and the real edges kept
    ax = axes[0, 3]
    ax.imshow(steps["gray"], cmap="gray")
    for lines, colour, width in ((steps["lines"], MUTED, 0.8), (kept, SERIES["top"][0], 2.2)):
        for rho, theta, _ in lines:                 # each line from the left edge to the right edge
            ax.plot([0, w - 1], [line_y(rho, theta, 0), line_y(rho, theta, w - 1)], color=colour, linewidth=width)
    count, gap, trend = line_features(kept, w, h)   # the line features of the whole picture, for the title
    ax.set(xlim=(0, w - 1), ylim=(h - 1, 0))
    ax.set_title(f"4. Hough lines: {len(steps['lines'])} found (thin grey),\n{len(kept)} real edges kept (thick); "
                 f"whole picture:\n{count:.0f} lines, mean gap {gap:.2f} of the height, trend {trend:+.1f}")
    ax.axis("off")

    # 5. HSV histograms: whole picture and each third (the same bins as the features)
    hue, sat, val = rgb_to_hsv(small)
    # one panel per channel: (title, values, highest possible value, only the coloured pixels?)
    for ax, (name, values, top, mask_on) in zip(axes[1, :3], (("hue (coloured pixels only)", hue, 360, True),
                                                             ("saturation", sat, 1.0, False),
                                                             ("value (brightness)", val, 1.0, False))):
        centres = (np.arange(s["bins"]) + 0.5) * top / s["bins"]   # x position: the middle of each bin
        for region, (r_top, r_bottom) in REGIONS.items():
            rows = slice(round(r_top * size), round(r_bottom * size))   # the pixel rows of this region
            # hue only where the saturation is high enough: a grey pixel has no real hue
            mask = sat[rows] >= vc_cfg["hue_min_saturation"] if mask_on else None
            colour, marker, dash = SERIES[region]
            ax.plot(centres, histogram(values[rows], s["bins"], top, mask), color=colour, marker=marker,
                    markersize=5, linestyle=dash, linewidth=2, label=region)
        ax.set(title=f"5. HSV histogram: {name}", xlabel="degrees" if top == 360 else "0 to 1",
               ylabel="share of the pixels")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)

    # 6. the line features of each region
    ax = axes[1, 3]
    names = list(REGIONS)
    counts = [line_features(kept, w, h, top, bottom) for top, bottom in REGIONS.values()]   # (lines, gap, trend)
    ax.bar(names, [c[0] for c in counts], color=[SERIES[n][0] for n in names], width=0.6)   # bar = number of lines
    for i, (n_lines, mean_gap, tr) in enumerate(counts):   # gap and trend written above each bar
        ax.text(i, n_lines + 0.15, f"gap {mean_gap:.2f}\ntrend {tr:+.1f}", ha="center", va="bottom", fontsize=8)
    ax.set(title="6. line features per region\n(number of real edges; gap and trend above)",
           ylabel="lines", ylim=(0, max(c[0] for c in counts) + 2))
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()                              # no overlapping titles and labels
    fig.savefig(ROOT / "results" / "version_c_features.png", dpi=100)
    print(f"wrote results/version_c_features.png ({Path(path).name}, {len(vector)} features, setting {setting})")
