"""Which model each head uses (the same choice for 23_evaluate.py and the live app), and the heads for the
live app. The app runs every network with onnxruntime: on our CPU it is about twice as fast as PyTorch
(measured 2026-11-08: 12.7 ms against 27.4 ms per photo for ResNet-18)."""
import json
import datetime
from pathlib import Path
import numpy as np
import joblib
import onnxruntime as ort
import torch

from src.app.config import load_config
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id
from src.models.features import EVAL_TRANSFORM, feature_extractor
from src.models.train import stairs_answer

ROOT = Path(__file__).resolve().parents[2]          # project folder
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
BACKBONE_ONNX = MODELS / "resnet18_features.onnx"   # the frozen ImageNet ResNet-18 (features for the SVM heads)


def read_choice(head):
    """The model chosen by 5-fold cross-validation (22_choose_model.py, results/<head>_choice.json).
    Returns (kept, None), or (None, why not) when there is no choice for the current train + val photos."""
    path = RESULTS / f"{head}_choice.json"
    if not path.exists():
        return None, f"no results/{head}_choice.json (run 22_choose_model.py --head {head})"
    choice = json.loads(path.read_text())
    if choice["train_val_id"] != train_val_id(read_csv(PROCESSED / f"{head}_manifest.csv")):
        return None, f"results/{head}_choice.json was made on other train / val photos (run 22_choose_model.py again)"
    return choice["kept"], None


def choice_setting(head, name, default):
    """One setting chosen by 22_choose_model.py for the current train + val photos ("qu_weight",
    "down_threshold"), or `default` when there is no up-to-date choice."""
    kept, why_not = read_choice(head)
    if why_not:
        return default
    return json.loads((RESULTS / f"{head}_choice.json").read_text()).get(name, default)


def qu_weight(head, model):
    """How many times the QU train photos count when training this model (20 / 21): chosen by 22."""
    return choice_setting(head, "qu_weight", {}).get(model, 1)


def down_threshold(head):
    """The stairs safety threshold t chosen by 22 ("down" when P(down) >= t), or None (no rule)."""
    return choice_setting(head, "down_threshold", None) if "down" in HEAD_CLASSES[head] else None


def chosen_model(head):
    """For the live app: the choice of 22_choose_model.py; until that has run, the model kept in data
    round 2 (better val accuracy, results/<head>_metrics.json). Returns (kept, where it comes from)."""
    kept, why_not = read_choice(head)
    if kept:
        return kept, f"results/{head}_choice.json (5-fold cross-validation)"
    metrics = json.loads((RESULTS / f"{head}_metrics.json").read_text())
    return metrics["kept"], f"results/{head}_metrics.json (round 2, val accuracy), because {why_not}"


def file_date(path):
    """`models/x` (trained <date of the file>)"""
    t = datetime.datetime.fromtimestamp(path.stat().st_mtime)
    return f"{path.relative_to(ROOT).as_posix()} (trained {t:%Y-%m-%d %H:%M})"


def export_backbone():
    """Save the frozen ImageNet ResNet-18 (photo -> 512 features) as ONNX once, for the SVM heads."""
    torch.onnx.export(feature_extractor(), torch.randn(1, 3, 224, 224), str(BACKBONE_ONNX), input_names=["image"],
                      output_names=["features"], dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
                      dynamo=False)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def load_head(head):
    """The chosen model of one head, ready for the live app. Returns (predict, text for the startup print).
    predict(image) -> (label, confidence), image = the ImageNet-normalised 1 x 3 x 224 x 224 array.
    Fine-tuned: confidence = softmax probability. SVM: softmax of its decision scores (a relative score,
    not a calibrated probability). Stairs: safety first, stairs when P(down) >= t (t from 22_choose_model.py,
    the same as in 23_evaluate.py) even when another class is higher, and the direction only when it has at
    least stairs_direction_min_share (config/app.yaml) of P(up) + P(down); else "unsure" ("stairs ahead,
    careful"). Same rule as stairs_answer in src/models/train.py."""
    classes = HEAD_CLASSES[head]
    kept, source = chosen_model(head)
    t = down_threshold(head)
    share = load_config("app")["stairs_direction_min_share"] if head == "stairs" else None
    if kept == "fine-tuned":
        path = MODELS / f"{head}_resnet18.onnx"
        session = ort.InferenceSession(str(path))

        def probs(image):
            return softmax(session.run(None, {"image": image})[0][0])
    else:
        path = MODELS / f"{head}_svm.joblib"
        svm = joblib.load(path)["model"]
        if not BACKBONE_ONNX.exists():
            export_backbone()
        backbone = ort.InferenceSession(str(BACKBONE_ONNX))
        order = [list(svm.classes_).index(c) for c in classes]     # SVM classes are alphabetical

        def probs(image):
            return softmax(svm.decision_function(backbone.run(None, {"image": image})[0])[0])[order]

    def predict(image):
        p = probs(image)
        if head != "stairs":
            return classes[int(p.argmax())], float(p.max())
        label = stairs_answer(p[None], classes, t, share)[0]
        if label == "unsure":                        # stairs, direction not sure: P(up) + P(down) as confidence
            return "unsure", float(p[classes.index("up")] + p[classes.index("down")])
        return str(label), float(p[classes.index(label)])
    rule = f"; stairs when P(down) >= {t:.3f}" if t is not None else ""
    rule += f"; direction only with >= {share:.2f} of P(up) + P(down)" if share else ""
    return predict, f"{head} head: {kept}, {file_date(path)}; chosen by {source}{rule}"


def to_input(rgb_image):
    """PIL RGB photo -> the 1 x 3 x 224 x 224 float array the networks expect (same as in training)."""
    return EVAL_TRANSFORM(rgb_image)[None].numpy()
