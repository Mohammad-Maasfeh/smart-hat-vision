"""
Version C (2026-11-19, the course instructor's suggestion): NO deep learning. Hand-made features written by
us in plain NumPy (src/models/version_c.py: HOG from our Sobel, line features from our Hough, HSV colour histograms,
each for the whole picture and its top / middle / bottom thirds) + an SVM per head, compared fairly with the other
models. The app is NOT changed; this script only reads results/<head>_choice.json and the app's models.
How (the same as 14_choose_model.py; its functions are imported, not copied):
  - the same train + val photos, the same 5 folds (seed 42, groups kept together) and inner val splits; checked:
    the DINOv2 SVM computed here gives exactly the held-out probabilities 14 saved
  - versions: every feature setting of version_c in config/train.yaml (HOG cell size x histogram bins) x QU weight
    1 / 3 (qu_weights); in every fold kernel (linear / RBF) and C chosen on the inner val split (train_svm)
  - every version: its own speak thresholds (speak_min_precision: 0.90, down 0.85) and 14's scores (choose_by)
  - rule (1)+(2) of 14: the version that does best on the QU held-out photos (a tie keeps the earlier one)
  - rule (3) of 14: its score on all held-out photos next to the other models' best versions (from
    results/<head>_choice.json): which model 14's rules would keep
  - the kept version trained on the train split, kernel and C on val (like 15_train_svm.py)
    -> models/<head>_svm_version_c.joblib (not used by the app), judged ONCE on the test sets (like 17_evaluate.py)
  - time per frame on the CPU (one 1280 x 720 frame at a time) for all four models
  -> results/<head>_version_c.json, data/processed/<head>_version_c_cv_probs.npz, results/version_c_mistakes.jpg
     (after both heads: the most confident QU test mistakes)

Run after 14 and 17: python scripts/2_training/21_version_c.py --head stairs      (or --head place)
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
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.app.onnx_models import open_model          # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id  # noqa: E402
from src.models import backbone, version_c          # noqa: E402
from src.models.heads import svm_file               # noqa: E402
from src.models.train import oversample_qu, spoken, svm_probs, train_svm  # noqa: E402

# why import script 14 and not copy it: the same folds, scores and rules, so the comparison is fair
spec = importlib.util.spec_from_file_location("choose", ROOT / "scripts" / "2_training" / "14_choose_model.py")
choose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choose)                      # 14's functions only: its main part does not run
RESULTS = ROOT / "results"


def evaluate(p, labels, is_qu, classes, cfg):
    """The scores of one version on the held-out photos, exactly as 14 computes them (14's functions)."""
    pred = np.array(classes)[p.argmax(1)]
    thresholds, report = choose.speak_settings(p, labels, is_qu, classes, cfg["speak_min_precision"])
    said = spoken(p, classes, thresholds)
    s = lambda name, m: round(float(choose.score(name, labels[m], pred[m], said[m], classes)), 4)
    every = np.ones(len(labels), bool)
    return {"rank": [s(n, every) for n in cfg["choose_by"][head]],
            "rank_on_qu": [s(n, is_qu) for n in cfg["choose_by"][head]],
            "accuracy": s("accuracy", every), "accuracy_on_qu": s("accuracy", is_qu),
            "macro_f1": s("macro_f1", every), "recall": {c: s("recall_" + c, every) for c in classes},
            "recall_on_qu": {c: s("recall_" + c, is_qu) for c in classes},
            "speak_thresholds": thresholds, "speak_on_held_out": report}


def test_scores(true, pred, classes):
    """Accuracy, per-class accuracy (recall: the share of that class's photos answered right) and confusion matrix."""
    return {"photos": len(true), "accuracy": round(accuracy_score(true, pred), 4),
            "per_class": {c: {"recall": round(recall_score(true, pred, labels=[c], average="macro", zero_division=0), 3),
                              "support": int((true == c).sum())} for c in classes},
            "confusion": confusion_matrix(true, pred, labels=classes).tolist()}


def ms_per_frame(run, frames):
    """Median CPU time of run(frame) in ms, one 1280 x 720 frame at a time, after 5 warm-up frames."""
    for f in frames[:5]:
        run(f)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        run(f)
        times.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(times)), 1)


def timing(head, kept_setting, svm_c, frames):
    """CPU ms per frame for this head, the way each model would run live (networks with onnxruntime, spinning off)."""
    classes = HEAD_CLASSES[head]
    vc_cfg = load_config("train")["version_c"]
    one = {**vc_cfg, "settings": {kept_setting: vc_cfg["settings"][kept_setting]}}
    stairs_cfg = load_config("app")["stair_lines"]
    dino, resnet = open_model(backbone.ONNX_PATH), open_model(ROOT / "models" / "resnet18_features.onnx")
    finetuned = open_model(ROOT / "models" / f"{head}_resnet18.onnx")
    svm_dino = joblib.load(svm_file(head, "DINOv2 SVM"))["model"]
    svm_resnet = joblib.load(svm_file(head, "ResNet-18 SVM"))["model"]

    def run_c(f):
        svm_probs(svm_c, version_c.features(f, one, stairs_cfg)[kept_setting][None], classes)

    return {"Version C": ms_per_frame(run_c, frames),
            "ResNet-18 SVM": ms_per_frame(lambda f: svm_probs(svm_resnet, resnet.run(
                None, {"image": backbone.to_input(f)})[0], classes), frames),
            "fine-tuned": ms_per_frame(lambda f: finetuned.run(None, {"image": backbone.to_input(f)}), frames),
            "DINOv2 SVM": ms_per_frame(lambda f: svm_probs(svm_dino, backbone.features(dino, f)[None], classes),
                                       frames)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    cfg, data_cfg = load_config("train"), load_config("data")
    vc_cfg, seed, classes = cfg["version_c"], data_cfg["seed"], HEAD_CLASSES[head]

    # the photos: train + val for the cross-validation (as 14); the test sets only at the end; never "final"
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] in ("train", "val")]
    rows = [manifest[i] for i in idx]
    labels = np.array([r["label"] for r in rows])
    is_qu = np.array([r["source"] == "qu" for r in rows])
    for r, i in zip(rows, range(len(rows))):
        r["i"] = i                                   # row number, to find the photo again after oversampling
    feats = version_c.cached_features(head, [r["path"] for r in manifest])     # {setting: features of all photos}

    # 14's folds and inner train / val splits; check: the DINOv2 SVM gives exactly 14's saved held-out probabilities
    splits = []
    for fit, held in choose.folds(rows, cfg["cv_folds"], seed):
        inner_train, inner_val = choose.folds([rows[i] for i in fit], round(1 / data_cfg["val_fraction_of_train"]), seed)[0]
        splits.append((fit[inner_train], fit[inner_val], held))

    def cross_validate(X, w):
        """Held-out probabilities of an SVM on features X with QU weight w, over the folds (as 14's SVM versions)."""
        p, chosen = np.zeros((len(rows), len(classes))), []
        for tr, va, held in splits:
            tr_w = np.array([r["i"] for r in oversample_qu([rows[i] for i in tr], w)])   # QU photos w times
            svm, kernel, C, _, _ = train_svm(X[tr_w], labels[tr_w], X[va], labels[va], cfg, log=lambda text: None)
            p[held] = svm_probs(svm, X[held], classes)
            chosen.append(f"{kernel}, C={C}")
        return p, chosen

    old = json.loads((RESULTS / f"{head}_choice.json").read_text())
    saved = np.load(PROCESSED / f"{head}_cv_probs.npz")
    if old["train_val_id"] != train_val_id(manifest) or list(saved["paths"]) != [r["path"] for r in rows]:
        sys.exit(f"results/{head}_choice.json was made on other train / val photos: run 14 first")
    dino_X = backbone.cached_features(head, [r["path"] for r in manifest])[idx]
    # why train DINOv2 once more here: if it gives exactly 14's saved numbers, the folds really are the same
    check, _ = cross_validate(dino_X, old["qu_weight"]["DINOv2 SVM"])
    same_folds = float(np.abs(check - saved[choose.key(old["best_version_per_model"]["DINOv2 SVM"])]).max())
    print(f"same folds as 14: DINOv2 SVM held-out probabilities differ from 14's by at most {same_folds:.1e}")
    if same_folds > 1e-6:
        sys.exit("the folds are not the same as 14's: stop")

    # every Version C version (feature setting x QU weight), scored like 14
    scores, probs, info, t0 = {}, {}, {}, time.time()
    for name in vc_cfg["settings"]:
        X = feats[name][idx]
        for w in cfg["qu_weights"]:
            version = f"Version C {name}, QU {w}"
            probs[version], chosen = cross_validate(X, w)
            scores[version] = evaluate(probs[version], labels, is_qu, classes, cfg)
            info[version] = {"setting": name, "qu_weight": w, "features": int(X.shape[1]), "folds": chosen}
            print(f"{version}: {X.shape[1]} features | rank {scores[version]['rank']} | on QU "
                  f"{scores[version]['rank_on_qu']} | accuracy {scores[version]['accuracy']:.3f} "
                  f"(QU {scores[version]['accuracy_on_qu']:.3f}) | folds: {', '.join(chosen)}", flush=True)
    # rule (1)+(2): the best version on the QU held-out photos (a tie keeps the earlier one)
    kept = None
    for version in scores:
        # why ">": on a tie the earlier version stays (the same rule as in script 14)
        if kept is None or scores[version]["rank_on_qu"] > scores[kept]["rank_on_qu"]:
            kept = version
    # rule (3): next to the other models' best versions on all held-out photos
    models = {m: {"version": v, "rank": old["scores"][v]["rank"], "accuracy": old["scores"][v]["accuracy"],
                  "accuracy_on_qu": old["scores"][v]["accuracy_on_qu"], "macro_f1": old["scores"][v]["macro_f1"]}
              for m, v in old["best_version_per_model"].items()}
    models["Version C"] = {"version": kept, **{k: scores[kept][k] for k in ("rank", "accuracy", "accuracy_on_qu",
                                                                           "macro_f1")}}
    rule3 = max(models, key=lambda m: models[m]["rank"])
    print(f"kept Version C version: {kept}; 14's rule (3) on all held-out photos would keep: {rule3}")

    # the kept version trained on the train split (QU photos counted w times), kernel and C on val (like 15)
    setting, w = info[kept]["setting"], info[kept]["qu_weight"]
    X_all, y_all = feats[setting], np.array([r["label"] for r in manifest])
    split = np.array([r["split"] for r in manifest])
    for i, r in enumerate(manifest):
        r["i"] = i
    train = np.array([r["i"] for r in oversample_qu([r for r in manifest if r["split"] == "train"], w)])
    # the final training: train split only, kernel and C on val, exactly like script 15 does it for the hat's model
    svm, kernel, C, val_acc, tried = train_svm(X_all[train], y_all[train], X_all[split == "val"],
                                               y_all[split == "val"], cfg, log=lambda text: None)
    joblib.dump({"model": svm, "classes": classes, "setting": setting, "kernel": kernel, "C": C, "qu_weight": w},
                ROOT / "models" / f"{head}_svm_version_c.joblib")
    print(f"final Version C SVM: {setting}, QU weight {w}, {kernel}, C={C}, val accuracy {val_acc:.3f}")

    # judged once on the test sets (public, QU, combined), like 17
    # why only now: everything is chosen, so the test photos are looked at once, at the end
    p_all = svm_probs(svm, X_all, classes)
    pred = np.array(classes)[p_all.argmax(1)]
    sets = {"public test": [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] != "qu"],
            "QU test": [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] == "qu"]}
    sets["combined test"] = sets["public test"] + sets["QU test"]
    test = {s: test_scores(y_all[ix], pred[ix], classes) for s, ix in sets.items()}
    for s, r in test.items():
        print(f"{s}: accuracy {r['accuracy']:.3f} ({r['photos']} photos); per class "
              + ", ".join(f"{c} {v['recall']:.2f} ({v['support']})" for c, v in r["per_class"].items()))
    # the QU test mistakes, most confident first (for the report's examples)
    mistakes = sorted(({"path": manifest[i]["path"], "place": manifest[i]["place"], "true": y_all[i],
                        "said": pred[i], "confidence": round(float(p_all[i].max()), 3)}
                       for i in sets["QU test"] if pred[i] != y_all[i]), key=lambda m: -m["confidence"])

    # CPU time per frame, 30 test photos made 1280 x 720 like camera frames
    frames = [cv2.resize(cv2.imread(str(ROOT / manifest[i]["path"])), (1280, 720)) for i in sets["combined test"][::7][:30]]
    ms = timing(head, setting, svm, frames)
    print(f"CPU ms per frame ({head} head): {ms}")
    np.savez(PROCESSED / f"{head}_version_c_cv_probs.npz", paths=np.array([r["path"] for r in rows]), labels=labels,
             **{choose.key(v): p for v, p in probs.items()})
    (RESULTS / f"{head}_version_c.json").write_text(json.dumps(
        {"kept_version": kept, "setting": setting, "qu_weight": w, "features": info[kept]["features"],
         "final_svm": {"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4), "tried": tried},
         "rule_3_all_held_out": models, "rule_3_keeps": rule3, "same_folds_as_22_max_difference": same_folds,
         "cross_validation": {v: {**scores[v], **info[v]} for v in scores}, "test": test,
         "cpu_ms_per_frame": ms, "qu_test_mistakes": mistakes, "minutes": round((time.time() - t0) / 60, 1)},
        indent=2, default=str))
    print(f"wrote results/{head}_version_c.json, models/{head}_svm_version_c.joblib (not used by the app)")

    # after both heads: the most confident QU test mistakes of Version C, 3 per head (results/version_c_mistakes.jpg)
    done = {h: json.loads((RESULTS / f"{h}_version_c.json").read_text()) for h in HEAD_CLASSES
            if (RESULTS / f"{h}_version_c.json").exists()}
    if len(done) == len(HEAD_CLASSES):
        cells = []
        for h, d in done.items():
            shown = d["qu_test_mistakes"][:3]
            cells += [np.full((220, 320, 3), 255, np.uint8)] * (3 - len(shown))   # fewer than 3: blank cells
            for m in shown:
                img = cv2.imread(str(ROOT / m["path"]))
                img = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
                cell = np.full((img.shape[0] + 40, 320, 3), 255, np.uint8)
                cell[:img.shape[0]] = img
                cv2.putText(cell, f"{h}, {m['place']}: true {m['true']}", (4, img.shape[0] + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                cv2.putText(cell, f"Version C says {m['said']} ({m['confidence']:.2f})", (4, img.shape[0] + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                cells.append(cell)
        height = max(c.shape[0] for c in cells)
        cells = [np.vstack([c, np.full((height - c.shape[0], 320, 3), 255, np.uint8)]) for c in cells]
        cv2.imwrite(str(RESULTS / "version_c_mistakes.jpg"), np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:6])]))
        print("wrote results/version_c_mistakes.jpg")
