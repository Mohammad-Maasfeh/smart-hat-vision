"""Investigation (2026-11-16), item 5: JUDGE (not choose) a frozen backbone + SVM on the test sets, the way
scripts/23_evaluate.py does: SVM trained on the train split (QU weight 1), kernel x C chosen on the val split
(as scripts/20_train_svm.py), then accuracy, per-class recall and the voice (speak thresholds from the 5-fold
cross-validation in .venv_bench/data/backbones_cv.json) on the public test and the QU test set. The QU "final"
split is never touched. The choice between backbones is made by cross-validation (backbones_cv.py), not here.
usage: .venv_bench\\Scripts\\python scripts/bench/judge_test.py resnet18_places365 [resnet18_imagenet ...]"""
import sys
import json
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bb", ROOT / "scripts" / "bench" / "backbones_cv.py")
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)                       # its functions (features, BENCH); its main part is not run
from src.app.config import load_config                     # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.train import oversample_qu, spoken, svm_probs, train_svm  # noqa: E402

if __name__ == "__main__":
    cfg = load_config("train")
    cv = json.loads((bb.BENCH / "backbones_cv.json").read_text())
    out = {}
    for head in ("stairs", "place"):
        classes = HEAD_CLASSES[head]
        rows = [r for r in read_csv(PROCESSED / f"{head}_manifest.csv") if r["split"] in ("train", "val", "test")]
        labels = np.array([r["label"] for r in rows])
        split = np.array([r["split"] for r in rows])
        is_qu = np.array([r["source"] == "qu" for r in rows])
        for name in sys.argv[1:]:
            # own cache name, so the cross-validation cache (train + val only) is not replaced
            X = bb.features(name, head + "_withtest", [r["path"] for r in rows])
            for i, r in enumerate(rows):
                r["i"] = i
            tr = np.array([r["i"] for r in oversample_qu([r for r in rows if r["split"] == "train"], 1)])
            va = np.where(split == "val")[0]
            svm, kernel, C, val_acc, _ = train_svm(X[tr], labels[tr], X[va], labels[va], cfg, log=lambda t: None)
            thresholds = cv[head][name]["thresholds"]
            res = {"svm": f"{kernel}, C={C}, val accuracy {val_acc:.3f}"}
            for part, mask in (("public test", (split == "test") & ~is_qu), ("QU test", (split == "test") & is_qu)):
                if not mask.any():
                    continue
                p = svm_probs(svm, X[mask], classes)
                pred, true = np.array(classes)[p.argmax(1)], labels[mask]
                said = spoken(p, classes, thresholds)
                res[part] = {"photos": int(mask.sum()), "accuracy": round(float((pred == true).mean()), 4),
                             "recall": {c: (f"{int(((true == c) & (pred == c)).sum())} of {int((true == c).sum())}")
                                        for c in classes},
                             "voice_said_right": {c: f"{int(((true == c) & (said == c)).sum())} of {int((true == c).sum())}"
                                                  for c in thresholds if thresholds[c] is not None},
                             "voice_false": {c: int(((true != c) & (said == c)).sum())
                                             for c in thresholds if thresholds[c] is not None}}
            out.setdefault(head, {})[name] = res
            print(head, name, json.dumps(res))
    (bb.BENCH / "judge_test.json").write_text(json.dumps(out, indent=1))
