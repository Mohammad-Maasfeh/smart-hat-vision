"""
Step 3 baseline: SVM on frozen ResNet-18 features (512 per photo, cached).
  - tries every kernel x C from config/train.yaml, with class_weight="balanced" (classes are unbalanced)
  - trains on the TRAIN split, chooses kernel and C on the VAL split only (never on test)
  - the QU train photos count as many times as 22_choose_model.py chose for the SVM (run 22 first)
  - saves models/<head>_svm.joblib and results/<head>_svm.json (all val accuracies)

Run: python scripts/20_train_svm.py --head stairs      (or --head place)
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.features import cached_features     # noqa: E402
from src.models.heads import qu_weight             # noqa: E402
from src.models.train import oversample_qu, train_svm  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
head = parser.parse_args().head
cfg = load_config("train")

# features and labels of every photo in the manifest
manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
X = cached_features(head, [r["path"] for r in manifest])
y = np.array([r["label"] for r in manifest])
split = np.array([r["split"] for r in manifest])
w = qu_weight(head, "SVM")                           # QU train photos counted w times (oversampling)
for i, r in enumerate(manifest):
    r["i"] = i
train = np.array([r["i"] for r in oversample_qu([r for r in manifest if r["split"] == "train"], w)])
val = split == "val"
print(f"{head}: {len(train)} train (QU photos counted {w} times), {val.sum()} val photos, {X.shape[1]} features each")

# try every kernel x C (src/models/train.py; scaling first: SVMs need features on the same scale)
model, kernel, C, val_acc, results = train_svm(X[train], y[train], X[val], y[val], cfg)
print(f"best on val: {kernel}, C={C}, val accuracy {val_acc:.3f}")
joblib.dump({"model": model, "classes": HEAD_CLASSES[head], "kernel": kernel, "C": C}, ROOT / "models" / f"{head}_svm.joblib")
(ROOT / "results" / f"{head}_svm.json").write_text(json.dumps(
    {"best": {"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4)}, "tried": results}, indent=2))
print(f"saved models/{head}_svm.joblib")
