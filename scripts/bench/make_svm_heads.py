"""Investigation (2026-11-16): the two SVM heads of a candidate backbone, for the pipeline test
(threaded_pipeline.py --heads svm:<backbone>): trained on the TRAIN split (QU weight 1), kernel x C chosen on VAL,
exactly as judge_test.py. Saved in .venv_bench/data/models/svm_<backbone>.joblib, with the backbone's ONNX
(bb_<backbone>.onnx, from variants_speed.py). Nothing goes to models/.
usage: .venv_bench\\Scripts\\python scripts/bench/make_svm_heads.py dinov2_vits14 resnet18_places365"""
import sys
import importlib.util
import joblib
import numpy as np

from bench_lib import BMODELS, ROOT
from src.app.config import load_config
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv
from src.models.train import oversample_qu, train_svm

spec = importlib.util.spec_from_file_location("bb", ROOT / "scripts" / "bench" / "backbones_cv.py")
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)
spec = importlib.util.spec_from_file_location("vs", ROOT / "scripts" / "bench" / "variants_speed.py")
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)

if __name__ == "__main__":
    cfg = load_config("train")
    for name in sys.argv[1:]:
        vs.export_backbone(name)
        heads = {}
        for head in ("stairs", "place"):
            rows = [r for r in read_csv(PROCESSED / f"{head}_manifest.csv") if r["split"] in ("train", "val", "test")]
            X = bb.features(name, head + "_withtest", [r["path"] for r in rows])   # cache of judge_test.py
            labels = np.array([r["label"] for r in rows])
            for i, r in enumerate(rows):
                r["i"] = i
            tr = np.array([r["i"] for r in oversample_qu([r for r in rows if r["split"] == "train"], 1)])
            va = np.array([r["i"] for r in rows if r["split"] == "val"])
            svm, kernel, C, val_acc, _ = train_svm(X[tr], labels[tr], X[va], labels[va], cfg, log=lambda t: None)
            order = [list(svm.classes_).index(c) for c in HEAD_CLASSES[head]]
            heads[head] = {"svm": svm, "order": order}
            print(f"{name} {head}: {kernel}, C={C}, val accuracy {val_acc:.3f}")
        joblib.dump(heads, BMODELS / f"svm_{name}.joblib")
