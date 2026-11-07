"""
Step 3, data round 2: a fair before / after comparison on the NEW public test set.
The saved first-run models (models/first_run/, data in data/processed/first_run/) are tested on the new
test photos they never used: a new test photo is left out when it, or a copy / near-copy of it (same
dup_group in the new build), was in the first run's train or val split.
The first-run and the new models are scored on exactly the same photos -> results/<head>_compare.json

Run after 22_evaluate.py: python scripts/23_compare_first_run.py --head stairs      (or --head place)
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.features import EVAL_TRANSFORM, cached_features, load_finetuned, open_photo  # noqa: E402

FIRST = PROCESSED / "first_run"
RESULTS = ROOT / "results"


def scores(true, pred):
    """Accuracy, per-class precision / recall / F1 and the confusion matrix (same format as 22_evaluate.py)."""
    report = classification_report(true, pred, labels=classes, output_dict=True, zero_division=0)
    return {"photos": len(true), "accuracy": round(accuracy_score(true, pred), 4),
            "per_class": {c: {"precision": round(report[c]["precision"], 3), "recall": round(report[c]["recall"], 3),
                              "f1": round(report[c]["f1-score"], 3), "support": int(report[c]["support"])}
                          for c in classes},
            "confusion": confusion_matrix(true, pred, labels=classes).tolist()}


def net_predict(model, paths):
    """Class predicted by a fine-tuned model for every photo, in batches of 32."""
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([EVAL_TRANSFORM(open_photo(p)) for p in paths[i:i + 32]])
            out += [classes[k] for k in model(x).argmax(1).tolist()]
    return np.array(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    classes = HEAD_CLASSES[head]

    # source photo -> dup_group in the NEW build (selected and dropped photos, so copies are found too)
    group_of = {r["src"]: r["dup_group"] for name in ("selected", "dropped")
                for r in read_csv(PROCESSED / f"{head}_{name}.csv") if r.get("dup_group")}

    # what the first run used: its train and val photos (as source photos)
    first_src = {r["path"]: r["src"] for r in read_csv(FIRST / f"{head}_selected.csv")}
    used = {split: {first_src[r["path"]] for r in read_csv(FIRST / f"{head}_manifest.csv") if r["split"] == split}
            for split in ("train", "val")}
    used_groups = {group_of[s] for split in used for s in used[split] if s in group_of}

    # the new public test set, without the photos the first run used (same photo or same group)
    new_src = {r["path"]: r["src"] for r in read_csv(PROCESSED / f"{head}_selected.csv")}
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    test = [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] != "qu"]
    left_out = {"same photo in first-run train": 0, "same photo in first-run val": 0, "copy / near-copy": 0}
    fair = []                                         # row numbers in the manifest
    for i in test:
        src = new_src[manifest[i]["path"]]
        if src in used["train"]:
            left_out["same photo in first-run train"] += 1
        elif src in used["val"]:
            left_out["same photo in first-run val"] += 1
        elif manifest[i]["dup_group"] in used_groups:
            left_out["copy / near-copy"] += 1
        else:
            fair.append(i)
    print(f"{head}: {len(test)} new test photos, left out {sum(left_out.values())} {left_out}, fair set {len(fair)}")

    # predictions of the four models on the fair set (SVM features from the cache of the whole manifest)
    paths = [manifest[i]["path"] for i in fair]
    true = np.array([manifest[i]["label"] for i in fair])
    X = cached_features(head, [r["path"] for r in manifest])[fair]
    preds = {}
    for run, folder in (("first run", ROOT / "models" / "first_run"), ("data round 2", ROOT / "models")):
        preds[f"{run}, SVM"] = joblib.load(folder / f"{head}_svm.joblib")["model"].predict(X)
        preds[f"{run}, fine-tuned"] = net_predict(load_finetuned(head, len(classes), folder), paths)
    results = {m: scores(true, p) for m, p in preds.items()}

    (RESULTS / f"{head}_compare.json").write_text(json.dumps(
        {"new_test_photos": len(test), "left_out": left_out, "fair_photos": len(fair),
         "fair_per_class": {c: int((true == c).sum()) for c in classes}, "results": results}, indent=2))
    for m, r in results.items():
        recall = ", ".join(f"{c} {r['per_class'][c]['recall']:.2f}" for c in classes)
        print(f"  {m:26s} accuracy {r['accuracy']:.3f}  recall: {recall}")
    print(f"wrote results/{head}_compare.json")
