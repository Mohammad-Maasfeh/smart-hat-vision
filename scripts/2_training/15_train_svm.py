"""
Models: the SVM heads, one per frozen feature network (svm_models in config/train.yaml):
  "ResNet-18 SVM" on the frozen ImageNet ResNet-18 (512 features per photo, cached) -> models/<head>_svm.joblib
  "DINOv2 SVM" on the frozen DINOv2 ViT-S/14 (384 features per photo, cached; the model of the live app since
  2026-11-17) -> models/<head>_svm_dinov2.joblib
  - tries every kernel x C from config/train.yaml, with class_weight="balanced" (classes are unbalanced)
  - trains on the TRAIN split, chooses kernel and C on the VAL split only (never on test)
  - the QU train photos count as many times as 14_choose_model.py chose for that SVM (run 14 first)
  - saves the model and results/<head>_svm.json / results/<head>_svm_dinov2.json (all val accuracies)

Run: python scripts/2_training/15_train_svm.py --head stairs      (or --head place)
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.heads import SVM_FILES, qu_weight, svm_file  # noqa: E402
from src.models.train import SVM_FEATURES, oversample_qu, train_svm  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
head = parser.parse_args().head
cfg = load_config("train")

# labels and splits of every photo in the manifest
manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
y = np.array([r["label"] for r in manifest])
split = np.array([r["split"] for r in manifest])
for i, r in enumerate(manifest):
    r["i"] = i
# why three splits: train to learn, val to choose kernel and C, test only once at the very end
val = split == "val"

for model in cfg["svm_models"]:
    X = SVM_FEATURES[model](head, [r["path"] for r in manifest])   # frozen features of every photo (cached)
    w = qu_weight(head, model)                       # QU train photos counted w times (oversampling)
    # why only TRAIN photos are repeated: val and test must stay as they are, or their score would change its meaning
    train = np.array([r["i"] for r in oversample_qu([r for r in manifest if r["split"] == "train"], w)])
    print(f"{head}, {model}: {len(train)} train (QU photos counted {w} times), {val.sum()} val photos, "
          f"{X.shape[1]} features each")

    # try every kernel x C (src/models/train.py; scaling first: SVMs need features on the same scale)
    # why let the photos decide (and not a rule of thumb): 2 kernels x 5 values of
    # C are tried, the best on val is kept
    svm, kernel, C, val_acc, results = train_svm(X[train], y[train], X[val], y[val], cfg)
    print(f"best on val: {kernel}, C={C}, val accuracy {val_acc:.3f}")
    path = svm_file(head, model)
    # the scaler is saved inside the model (a pipeline), so the app scales its features exactly like in training
    joblib.dump({"model": svm, "classes": HEAD_CLASSES[head], "kernel": kernel, "C": C, "qu_weight": w}, path)
    (ROOT / "results" / f"{head}_{SVM_FILES[model]}.json").write_text(json.dumps(
        {"model": model, "qu_weight": w, "best": {"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4)},
         "tried": results}, indent=2))
    print(f"saved {path.relative_to(ROOT).as_posix()}\n")
