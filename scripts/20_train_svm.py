"""
Step 3 baseline: SVM on frozen ResNet-18 features (512 per photo, cached).
  - tries every kernel x C from config/train.yaml, with class_weight="balanced" (classes are unbalanced)
  - trains on the TRAIN split, chooses kernel and C on the VAL split only (never on test)
  - saves models/<head>_svm.joblib and results/<head>_svm.json (all val accuracies)

Run: python scripts/20_train_svm.py --head stairs      (or --head place)
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.features import cached_features     # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
head = parser.parse_args().head
cfg = load_config("train")

# features and labels of every photo in the manifest
manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
X = cached_features(head, [r["path"] for r in manifest])
y = np.array([r["label"] for r in manifest])
split = np.array([r["split"] for r in manifest])
train, val = split == "train", split == "val"
print(f"{head}: {train.sum()} train, {val.sum()} val photos, {X.shape[1]} features each")

# try every kernel x C; scaling first (SVMs need features on the same scale)
results, best = [], None
for kernel in cfg["svm_kernels"]:
    for C in cfg["svm_C"]:
        model = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, class_weight="balanced"))
        model.fit(X[train], y[train])
        val_acc = float((model.predict(X[val]) == y[val]).mean())
        results.append({"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4)})
        print(f"  {kernel:6s} C={C:<6} val accuracy {val_acc:.3f}")
        if best is None or val_acc > best[0]:        # ties keep the earlier (simpler) one
            best = (val_acc, kernel, C, model)

val_acc, kernel, C, model = best
print(f"best on val: {kernel}, C={C}, val accuracy {val_acc:.3f}")
joblib.dump({"model": model, "classes": HEAD_CLASSES[head], "kernel": kernel, "C": C}, ROOT / "models" / f"{head}_svm.joblib")
(ROOT / "results" / f"{head}_svm.json").write_text(json.dumps(
    {"best": {"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4)}, "tried": results}, indent=2))
print(f"saved models/{head}_svm.joblib")
