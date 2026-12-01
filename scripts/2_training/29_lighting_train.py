"""
Models: the candidate v1.2 (2026-11-22): the DINOv2 SVM heads trained WITH the lighting copies of the training photos
(28_lighting_copies.py), chosen and trained the same way as before. The app is NOT changed: the candidate is saved
under its own name and only measured (30_lighting_test.py); 31 / the team decide whether it replaces v1.1.
How (the same as 14_choose_model.py and 15_train_svm.py; 14's functions are imported, not copied):
  - the same train + val photos, the same 5 folds and inner val splits (seed 42, groups kept together); a photo's
    lighting copies always go where the photo goes, so a copy of a held-out photo is never trained on
  - every fold: training = the fold's photos + their copies (QU photos and their copies counted w times, w = 1 or
    3, qu_weights); kernel and C chosen on the inner val split (original photos only, as before); then the
    held-out photos (originals) are predicted
  - versions "DINOv2 SVM + lighting, QU 1" and "QU 3": rule (1)+(2) of 14, the better one on the QU held-out photos
    (choose_by in config/train.yaml); its speak thresholds from its held-out photos (speak_min_precision)
  - for comparison, v1.1: the same folds WITHOUT copies, with v1.1's QU weight (results/<head>_choice.json); checked:
    it gives exactly 14's saved held-out probabilities. Both are also scored on the held-out photos' copies at every
    light level: how they do in the dark in cross-validation, without looking at any test photo
  - final: trained on the train split + its copies (the kept QU weight), kernel and C on val (originals), like 15
    -> models/v1.2_candidate_not_kept/<head>_svm_dinov2_lighting.joblib
-> results/<head>_lighting_choice.json, data/processed/<head>_lighting_cv_probs.npz
The SVM trainings of the 5 folds run at the same time (5 processes): the same results, about 4 times faster.

Run after 28_lighting_copies.py: python scripts/2_training/29_lighting_train.py --head stairs      (or --head place)
"""
import sys
import json
import time
import argparse
import importlib.util
from pathlib import Path
import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id  # noqa: E402
from src.models import backbone                     # noqa: E402
from src.models.lighting import cached_features     # noqa: E402
from src.models.train import say, svm_probs, train_svm  # noqa: E402

# 14_choose_model.py's own functions (folds, scores, speak thresholds): imported, so nothing is chosen differently
spec = importlib.util.spec_from_file_location("choose", ROOT / "scripts" / "2_training" / "14_choose_model.py")
choose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choose)                      # only the functions: its main part does not run
RESULTS = ROOT / "results"
QUIET = lambda text: None                            # noqa: E731 (train_svm's log: no lines for every C)


def fit_fold(X, y, train_ids, val_ids, cfg):
    """One fold's SVM: every kernel x C trained on train_ids, the best on val_ids (train_svm of src/models/train.py)."""
    svm, kernel, C, _, _ = train_svm(X[train_ids], y[train_ids], X[val_ids], y[val_ids], cfg, log=QUIET)
    return svm, f"{kernel}, C={C}"


def level_scores(true, pred, head):
    """Accuracy of held-out copies at one light level; for stairs also down found and down called up."""
    out = {"photos": len(true), "accuracy": round(float((true == pred).mean()), 4)}
    if head == "stairs":
        down = true == "down"
        out.update(down_photos=int(down.sum()), down_found=int((down & (pred == "down")).sum()),
                   down_called_up=int((down & (pred == "up")).sum()))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    cfg = load_config("train")
    data_cfg = load_config("data")
    seed = data_cfg["seed"]
    classes = HEAD_CLASSES[head]
    targets = cfg["speak_min_precision"]
    t_start = time.time()

    # the train + val photos in manifest order, exactly as 14 takes them, and their DINOv2 features (cache)
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] in ("train", "val")]
    rows = [manifest[i] for i in idx]
    X_photos = backbone.cached_features(head, [r["path"] for r in manifest])[idx]

    # the lighting copies of these photos (28) and their DINOv2 features (cached apart, read like a camera frame)
    copies = read_csv(PROCESSED / "lighting_train" / f"{head}_manifest.csv")
    row_of = {r["path"]: i for i, r in enumerate(rows)}
    assert all(c["source_path"] in row_of for c in copies), "a copy whose photo is not a train / val photo"
    X_copies = cached_features(f"features_{head}_dinov2_lighting", [c["path"] for c in copies],
                               lambda p: cv2.imread(str(ROOT / p)))
    # one table: the photos first (row numbers 0 .. n-1), then the copies
    n = len(rows)
    X = np.vstack([X_photos, X_copies])
    y = np.array([r["label"] for r in rows] + [c["label"] for c in copies])
    is_qu_all = np.array([r["source"] == "qu" for r in rows] + [c["source"] == "qu" for c in copies])
    level_of = np.array([1.0] * n + [float(c["level"]) for c in copies])
    copies_of = {i: [] for i in range(n)}
    for j, c in enumerate(copies):
        copies_of[row_of[c["source_path"]]].append(n + j)
    labels, is_qu = y[:n], is_qu_all[:n]
    levels = sorted({float(c["level"]) for c in copies}, reverse=True)
    say(f"{head}: {n} train + val photos ({is_qu.sum()} QU) + {len(copies)} lighting copies "
        f"(levels {levels}); 5 folds as in 14")

    def with_copies(ids):
        """The photos and all their lighting copies."""
        return list(ids) + [j for i in ids for j in copies_of[i]]

    def oversample(ids, w):
        """QU photos (and copies) counted w times: the rows, then the QU rows w - 1 more times (as oversample_qu)."""
        ids = list(ids)
        return np.array(ids + [i for i in ids if is_qu_all[i]] * (w - 1))

    # the folds and inner train / val splits of 14 (the same function, rows and seed: the same splits)
    splits = []
    for fit, held in choose.folds(rows, cfg["cv_folds"], seed):
        inner_train, inner_val = choose.folds([rows[i] for i in fit], round(1 / data_cfg["val_fraction_of_train"]),
                                              seed)[0]
        splits.append((fit[inner_train], fit[inner_val], held))

    # the versions: v1.1 again (no copies, its own QU weight), and the candidate with copies, QU 1 and QU 3
    v11 = json.loads((RESULTS / f"{head}_choice.json").read_text())
    w11 = v11["qu_weight"]["DINOv2 SVM"]
    versions = {f"v1.1: DINOv2 SVM, QU {w11}": (False, w11)}
    versions.update({f"DINOv2 SVM + lighting, QU {w}": (True, w) for w in cfg["qu_weights"]})
    probs, info, scores, dark = {}, {}, {}, {}
    for name, (use_copies, w) in versions.items():
        t0 = time.time()
        jobs = [(oversample(with_copies(tr) if use_copies else tr, w), va) for tr, va, _ in splits]
        say(f"{name}: training rows per fold {[len(t) for t, _ in jobs]} ...")
        fitted = joblib.Parallel(n_jobs=len(jobs))(joblib.delayed(fit_fold)(X, y, t, va, cfg) for t, va in jobs)
        # held-out photos (for choosing) and their copies (how it does in the dark), fold by fold
        probs[name] = np.zeros((n, len(classes)))
        held_copy_pred = {}
        for (svm, chosen), (_, _, held) in zip(fitted, splits):
            probs[name][held] = svm_probs(svm, X[held], classes)
            held_copies = [j for i in held for j in copies_of[i]]
            for j, p in zip(held_copies, np.array(classes)[svm_probs(svm, X[held_copies], classes).argmax(1)]):
                held_copy_pred[j] = p
        info[name] = {"lighting_copies": use_copies, "qu_weight": w, "folds": [c for _, c in fitted],
                      "minutes": round((time.time() - t0) / 60, 1)}
        # 14's scores on the held-out photos (the same evaluate as 14: rank, rank on QU, accuracy, thresholds ...)
        pred = np.array(classes)[probs[name].argmax(1)]
        thresholds, report = choose.speak_settings(probs[name], labels, is_qu, classes, targets)
        said = choose.spoken(probs[name], classes, thresholds)
        scores[name] = {
            "rank": [round(float(choose.score(s, labels, pred, said, classes)), 4) for s in cfg["choose_by"][head]],
            "rank_on_qu": [round(float(choose.score(s, labels[is_qu], pred[is_qu], said[is_qu], classes)), 4)
                           for s in cfg["choose_by"][head]],
            "accuracy": round(float((pred == labels).mean()), 4),
            "accuracy_on_qu": round(float((pred[is_qu] == labels[is_qu]).mean()), 4),
            "macro_f1": round(float(choose.score("macro_f1", labels, pred, said, classes)), 4),
            "speak_thresholds": thresholds, "speak_on_held_out": report}
        # the held-out copies, per light level (x1.0 = the held-out photos themselves)
        dark[name] = {"1.0": level_scores(labels, pred, head)}
        for lv in levels:
            js = [j for j in held_copy_pred if level_of[j] == lv]
            dark[name][str(lv)] = level_scores(y[js], np.array([held_copy_pred[j] for j in js]), head)
        say(f"{name}: rank {scores[name]['rank']} | on QU {scores[name]['rank_on_qu']} | accuracy "
            f"{scores[name]['accuracy']:.3f} | held-out accuracy per level "
            + ", ".join(f"x{lv} {d['accuracy']:.3f}" for lv, d in dark[name].items()) + f" ({info[name]['minutes']} min)")

    # check: v1.1 again gives exactly 14's saved held-out probabilities (the same folds, the same training)
    name11 = f"v1.1: DINOv2 SVM, QU {w11}"
    saved = np.load(PROCESSED / f"{head}_cv_probs.npz")[choose.key(f"DINOv2 SVM, QU {w11}")]
    same_folds = float(np.abs(probs[name11] - saved).max())
    say(f"v1.1 again vs 14's saved held-out probabilities: largest difference {same_folds:.1e}")
    if same_folds > 1e-6:
        sys.exit("the folds or the training are not the same as 14's: stop")

    # rule (1)+(2) of 14: of the candidate versions, the better one on the QU held-out photos (a tie keeps QU 1)
    candidates = [v for v in versions if versions[v][0]]
    kept = candidates[0]
    for v in candidates[1:]:
        if scores[v]["rank_on_qu"] > scores[kept]["rank_on_qu"]:
            kept = v
    w = versions[kept][1]

    # final training like 15: the train split + its copies (QU w times), kernel and C on the val photos (originals)
    train_rows = [i for i, r in enumerate(rows) if r["split"] == "train"]
    val_rows = np.array([i for i, r in enumerate(rows) if r["split"] == "val"])
    train_ids = oversample(with_copies(train_rows), w)
    say(f"final: {len(train_ids)} training rows ({len(train_rows)} train photos + copies, QU x{w}), "
        f"{len(val_rows)} val photos")
    svm, kernel, C, val_acc, tried = train_svm(X[train_ids], y[train_ids], X[val_rows], y[val_rows], cfg)
    model_path = ROOT / "models" / "v1.2_candidate_not_kept" / f"{head}_svm_dinov2_lighting.joblib"
    model_path.parent.mkdir(exist_ok=True)           # the candidate's own folder: never the app's files
    joblib.dump({"model": svm, "classes": classes, "kernel": kernel, "C": C, "qu_weight": w,
                 "lighting_copies": True}, model_path)

    out = {"kept_version": kept, "qu_weight": w, "train_val_id": train_val_id(manifest), "photos": n,
           "copies": len(copies), "levels": levels, "choose_by": cfg["choose_by"][head],
           "speak_min_precision": targets, "speak_thresholds": scores[kept]["speak_thresholds"],
           "speak_on_held_out": scores[kept]["speak_on_held_out"],
           "final": {"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4), "tried": tried,
                     "train_rows": int(len(train_ids))},
           "v1_1_same_folds_max_difference": same_folds, "scores": scores, "held_out_per_level": dark,
           "versions": info, "minutes": round((time.time() - t_start) / 60, 1)}
    (RESULTS / f"{head}_lighting_choice.json").write_text(json.dumps(out, indent=2))
    np.savez(PROCESSED / f"{head}_lighting_cv_probs.npz", paths=np.array([r["path"] for r in rows]), labels=labels,
             **{choose.key(v): p for v, p in probs.items()})
    say(f"kept: {kept}; final {kernel}, C={C}, val accuracy {val_acc:.3f}; speak thresholds "
        f"{scores[kept]['speak_thresholds']}")
    say(f"{out['minutes']:.0f} min; wrote {model_path.relative_to(ROOT).as_posix()}, results/{head}_lighting_choice.json")
