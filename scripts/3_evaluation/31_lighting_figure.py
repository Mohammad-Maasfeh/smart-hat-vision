"""
Lighting test, for the report and the doctor (2026-11-22): one figure, results/lighting_test.png
  top:    one QU staircase and one QU room of the test photos at every light level (src/models/lighting.py), with
          our light check above each picture and what v1.1 and v1.2 answer below it
  bottom: stairs accuracy, stairs going down found and rooms accuracy against the light level, v1.1 and v1.2 as two
          lines, and the levels where our light check calls most photos "dark" (the app then says "too dark")
The two photos are chosen by a fixed rule, never by the answers: the first QU test photo (staircase going down, and
any room) in the fixed "random" order of the project that has no person in it (YOLO11n, like 12_dataset_grids.py).
Also prints the table of results/lighting.md.

Run after 30_lighting_test.py (--version v1.1 and v1.2): python scripts/3_evaluation/31_lighting_figure.py
"""
import sys
import json
from pathlib import Path
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, random_key, read_csv  # noqa: E402
from src.models import backbone                     # noqa: E402
from src.models.lighting import cached_features, relight  # noqa: E402
from src.models.train import svm_probs              # noqa: E402
from src.scratch.color import light_level           # noqa: E402

INK, MUTED, SURFACE, SHADE = "#2b2b2a", "#8a8987", "#fcfcfb", "#e9e8e4"
COLOURS = {"v1.1": "#2a78d6", "v1.2": "#eb6834"}   # the validated palette's first two slots (as the overfitting figure)
NAMES = {"v1.1": "v1.1 (trained on normal photos)", "v1.2": "v1.2 (+ lighting copies)"}
SVM_OF = {"v1.1": lambda head: ROOT / "models" / "v1.1_backup" / f"{head}_svm_dinov2.joblib",
          "v1.2": lambda head: ROOT / "models" / "v1.2_candidate_not_kept" / f"{head}_svm_dinov2_lighting.joblib"}


def first_without_person(rows, yolo, seed):
    """The first photo of rows, in the fixed random order of the project, in which YOLO11n finds no person."""
    for r in sorted(rows, key=lambda r: random_key(seed, r["path"])):
        if len(yolo(str(ROOT / r["path"]), conf=0.25, classes=[0], device="cpu", verbose=False)[0].boxes) == 0:
            return r
    sys.exit("no photo without a person")


if __name__ == "__main__":
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / load_config("app")["yolo_model"]))   # only to skip photos with a person (privacy)
    cfg, app_cfg = load_config("train")["lighting"], load_config("app")
    seed = load_config("data")["seed"]
    levels = cfg["levels"]
    res = {v: json.loads((ROOT / "results" / f"lighting_{v}.json").read_text()) for v in COLOURS}
    svms = {v: {h: joblib.load(SVM_OF[v](h))["model"] for h in HEAD_CLASSES} for v in COLOURS}

    # the two photos: a QU test staircase going down, and a QU test room
    picks = {}
    for head, label in (("stairs", "down"), ("place", None)):
        manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
        qu_test = [r for r in manifest if r["split"] == "test" and r["source"] == "qu" and label in (None, r["label"])]
        r = first_without_person(qu_test, yolo, seed)
        report_feats = backbone.cached_features(head, [m["path"] for m in manifest])   # x1.0 = the report's features
        picks[head] = (r, report_feats[[m["path"] for m in manifest].index(r["path"])])
        print(f"{head}: {r['path']} ({r['label']}, QU place {r['place']})")

    # quiet colours and one font size; top: 2 rows of 7 pictures, bottom: 3 panels
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": MUTED, "axes.edgecolor": MUTED, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE})
    fig = plt.figure(figsize=(17, 10.5))
    grid = fig.add_gridspec(3, 21, height_ratios=[0.72, 0.72, 1.5], hspace=0.62, wspace=0.6)
    fig.suptitle("Lighting test: the same TEST photos from over-exposed (x1.5) to almost fully dark (x0.08), "
                 "like a low-light camera (darker, noise, slight blur, JPEG)", fontsize=13)

    # top: the two photos at every level, the light check above, the answers of both versions below
    for row, head in enumerate(("stairs", "place")):
        r, feat_1 = picks[head]
        classes = HEAD_CLASSES[head]
        photo = cv2.imread(str(ROOT / r["path"]))
        for col, level in enumerate(levels):
            ax = fig.add_subplot(grid[row, 3 * col:3 * col + 3])
            picture = relight(photo, level, cfg, r["path"])
            check = light_level(picture[::8, ::8, ::-1], app_cfg["light_dark_below"], app_cfg["light_dim_below"])[0]
            # the features: x1.0 from the report's cache, the other levels from the lighting test's cache (30)
            feat = feat_1[None] if level == 1.0 else cached_features(
                "features_lighting_test", [f"{level}|{r['path']}"], lambda k: picture)
            ax.imshow(cv2.cvtColor(cv2.resize(picture, (320, 180)), cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"x{level}  {cfg['names'][level]}\nlight check: {check}", fontsize=9)
            lines = []
            for v in COLOURS:                        # what each version answers, with its probability
                p = svm_probs(svms[v][head], feat, classes)[0]
                said = classes[p.argmax()]
                lines.append(f"{v}: {said} {p.max():.0%}" + ("" if said == r["label"] else "  (wrong)"))
            ax.set_xlabel("\n".join(lines), fontsize=9)
            if col == 0:                             # the row's name, left of its first picture
                ax.set_ylabel(f"QU {'staircase' if head == 'stairs' else 'room'}\n({r['label']})", fontsize=10)

    # bottom: three panels against the light level (log scale: each step is "times darker")
    dark_from = max(lv for lv in levels if res["v1.1"]["dark_share_all"][str(lv)] >= 0.5)   # most photos "dark"
    panels = [("stairs", "accuracy", "stairs: accuracy (all three classes)"),
              ("stairs", "down_found", "stairs going down: found (of 38)"),
              ("place", "accuracy", "rooms: accuracy (six kinds)")]
    bottom = grid[2, :].subgridspec(1, 3, wspace=0.12)   # the three panels: their own, smaller gaps
    for k, (head, what, title) in enumerate(panels):
        ax = fig.add_subplot(bottom[0, k])
        ax.axvspan(0.06, dark_from * 1.25, color=SHADE, zorder=0,
                   label=f'light check "dark" (mean V < {app_cfg["light_dark_below"]}): the app says "too dark"')
        for v in COLOURS:
            values = []
            for lv in levels:
                c = res[v]["heads"][head][str(lv)]["combined"]
                values.append(100 * (c["down_found"] / c["down_photos"] if what == "down_found" else c["accuracy"]))
            ax.plot(levels, values, color=COLOURS[v], marker="o", linewidth=2, markersize=7, label=NAMES[v])
        ax.set_xscale("log")
        ax.set_xticks(levels)
        ax.set_xticklabels([f"x{lv}" for lv in levels])
        ax.minorticks_off()
        ax.set(xlim=(0.06, 1.9), ylim=(40, 102), title=title, xlabel="light level (x1.0 = the photo as it is)",
               ylabel="% of the test photos" if k == 0 else "")   # one y label for the row
        ax.grid(alpha=0.25)
    # one legend for the three panels, below them, so it covers no line
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.savefig(ROOT / "results" / "lighting_test.png", dpi=100, bbox_inches="tight")
    print("wrote results/lighting_test.png")

    # the table of results/lighting.md: every level, v1.1 / v1.2 in each cell
    total = sum(res["v1.1"]["heads"][h]["1.0"]["combined"]["photos"] for h in HEAD_CLASSES)   # all test photos
    print("\n| light level | test photos our light check calls \"dark\" | stairs accuracy, % | stairs going down "
          "found (of 38) | stairs going down called \"up\" | false \"stairs going down\" (of 183 other photos) | "
          "rooms accuracy, % |\n|---|---|---|---|---|---|---|")
    for lv in levels:
        cells = {k: [] for k in ("stairs", "down", "up", "false", "rooms")}
        for v in COLOURS:
            s = res[v]["heads"]["stairs"][str(lv)]["combined"]
            p = res[v]["heads"]["place"][str(lv)]["combined"]
            cells["stairs"].append(f"{100 * s['accuracy']:.1f}")
            cells["down"].append(f"{s['down_found']}")
            cells["up"].append(f"{s['down_called_up']}")
            cells["false"].append(f"{s['answers']['down'] - s['down_found']}")   # said "down" for up / no stairs
            cells["rooms"].append(f"{100 * p['accuracy']:.1f}")
        dark = sum(res["v1.1"]["heads"][h][str(lv)]["dark_photos"] for h in HEAD_CLASSES)   # the same for both
        print(f"| x{lv} {cfg['names'][lv]} | {dark} of {total} ({100 * dark / total:.0f} %) | "
              + " | ".join(" / ".join(c) for c in cells.values()) + " |")
