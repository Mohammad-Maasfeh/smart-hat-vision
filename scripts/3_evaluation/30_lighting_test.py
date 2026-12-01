"""
Lighting test (2026-11-22): how one version of the heads does when the light changes. Only the TEST photos (public
test + QU test of both heads), each at every light level of config/train.yaml (lighting), made in memory by
src/models/lighting.py: x1.5 brighter (over-exposed), x1.0 as it is, x0.7 to x0.08 darker like a low-light camera
(darker pixels, slight blur, camera noise that grows as it gets darker, the camera's JPEG compression).
Per level:
  - stairs accuracy (all three classes), and public / QU apart
  - stairs going down found (real down photos whose top answer is "down"), and down photos called "up"
  - rooms accuracy, and public / QU apart
  - the share of photos our light check calls "dark" (src/scratch/color.py light_level: mean V below
    light_dark_below = 0.20 of config/app.yaml, on every 8th pixel like the app); the app says "too dark" when
    "dark" holds the majority of the last second, and it skips the rooms head while it is dark
  - what the heads answer (counts per class), to see where very dark photos end up
The answer is the top class, as the voice says it with speak_min_prob 0 (config/app.yaml, v1.1).
Versions: v1.1 = the app's heads before the lighting training (models/v1.1_backup/), v1.2 = the candidate trained
with lighting copies (models/v1.2_candidate_not_kept/, 29_lighting_train.py; not kept). The DINOv2 features of the
test pictures are cached in data/processed/features_lighting_test.npz (the same for every version).
-> results/lighting_<version>.json

Run: python scripts/3_evaluation/30_lighting_test.py --version v1.1      (or --version v1.2)
"""
import sys
import json
import argparse
from pathlib import Path
import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models import backbone                     # noqa: E402
from src.models.lighting import cached_features, relight  # noqa: E402
from src.models.train import svm_probs              # noqa: E402
from src.scratch.color import light_level           # noqa: E402

SVM_OF = {"v1.1": lambda head: ROOT / "models" / "v1.1_backup" / f"{head}_svm_dinov2.joblib",
          "v1.2": lambda head: ROOT / "models" / "v1.2_candidate_not_kept" / f"{head}_svm_dinov2_lighting.joblib"}


def scores(true, pred, head):
    """Accuracy, per-class recall and the answers of one set of photos; for stairs also down found / called up."""
    classes = HEAD_CLASSES[head]
    out = {"photos": len(true), "accuracy": round(float((true == pred).mean()), 4),
           "recall": {c: round(float((pred[true == c] == c).mean()), 4) for c in classes if (true == c).any()},
           "answers": {c: int((pred == c).sum()) for c in classes}}
    if head == "stairs":
        down = true == "down"
        out["down_photos"] = int(down.sum())
        out["down_found"] = int((down & (pred == "down")).sum())   # real down photos answered "down"
        out["down_called_up"] = int((down & (pred == "up")).sum())  # the dangerous mistake
        out["up_called_down"] = int(((true == "up") & (pred == "down")).sum())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=list(SVM_OF), required=True)
    version = parser.parse_args().version
    cfg = load_config("train")["lighting"]
    app_cfg = load_config("app")
    levels = cfg["levels"]

    out = {"version": version, "levels": levels, "names": {str(k): v for k, v in cfg["names"].items()},
           "simulation": {k: cfg[k] for k in ("noise", "blur_px", "jpeg_quality")},
           "dark_below": app_cfg["light_dark_below"], "heads": {}}
    for head in ("stairs", "place"):
        classes = HEAD_CLASSES[head]
        svm = joblib.load(SVM_OF[version](head))["model"]
        # the test photos of this head: public test and QU test (the QU "final" places stay out)
        manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
        rows = [r for r in manifest if r["split"] == "test"]
        true = np.array([r["label"] for r in rows])
        is_qu = np.array([r["source"] == "qu" for r in rows])
        sets = {"combined": np.ones(len(rows), bool), "public": ~is_qu, "QU": is_qu}

        # check: at x1.0 the features are exactly the ones of the report (the main DINOv2 cache of the manifest)
        report_feats = backbone.cached_features(head, [r["path"] for r in manifest])
        report_feats = report_feats[[i for i, r in enumerate(manifest) if r["split"] == "test"]]

        out["heads"][head] = {}
        for level in levels:
            # every test photo at this light level (made in memory) and its DINOv2 features (cached)
            keys = [f"{level}|{r['path']}" for r in rows]

            def picture(key):
                """The test photo of this key at this level (the same picture every time: the noise is seeded)."""
                path = key.split("|", 1)[1]
                return relight(cv2.imread(str(ROOT / path)), level, cfg, path)
            X = cached_features("features_lighting_test", keys, picture)
            if level == 1.0:
                # x1.0 = the report's test photos: use the report's features (main cache), so x1.0 is exactly the
                # report; check that today's features differ only by rounding and give the same answers
                worst = float(np.abs(X - report_feats).max())
                same = bool((svm_probs(svm, X, classes).argmax(1) == svm_probs(svm, report_feats, classes).argmax(1)).all())
                assert worst < 1e-3 and same, f"x1.0 features differ from the report's by {worst} (same answers: {same})"
                out.setdefault("x1_check", {})[head] = {"largest_feature_difference": worst, "same_answers": same}
                X = report_feats
            # the app's light check on every picture: (level, mean V), "dark" below light_dark_below
            light = [light_level(picture(k)[::8, ::8, ::-1], app_cfg["light_dark_below"], app_cfg["light_dim_below"])
                     for k in keys]
            dark = np.array([lv == "dark" for lv, _ in light])
            mean_v = np.array([v for _, v in light])
            # the heads' answers: the top class of the SVM
            pred = np.array(classes)[svm_probs(svm, X, classes).argmax(1)]
            entry = {s: scores(true[m], pred[m], head) for s, m in sets.items()}
            entry["dark_photos"] = int(dark.sum())
            entry["dark_share"] = round(float(dark.mean()), 4)
            entry["mean_V"] = round(float(mean_v.mean()), 4)
            out["heads"][head][str(level)] = entry
            c = entry["combined"]
            extra = (f", down found {c['down_found']} / {c['down_photos']}, down called up {c['down_called_up']}"
                     if head == "stairs" else "")
            print(f"{version} {head:6s} x{level:<4}: accuracy {c['accuracy']:.3f} (public {entry['public']['accuracy']:.3f},"
                  f" QU {entry['QU']['accuracy']:.3f}){extra}; dark {entry['dark_photos']} / {len(rows)}, "
                  f"mean V {entry['mean_V']:.2f}; answers {c['answers']}", flush=True)

    # both heads together: the share of all test photos the light check calls dark
    out["dark_share_all"] = {str(lv): round(sum(out["heads"][h][str(lv)]["dark_photos"] for h in out["heads"])
                                            / sum(out["heads"][h][str(lv)]["combined"]["photos"] for h in out["heads"]), 4)
                             for lv in levels}
    path = ROOT / "results" / f"lighting_{version}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path.relative_to(ROOT).as_posix()}")
