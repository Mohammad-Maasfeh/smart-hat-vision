"""Which model each head uses (the same choice for 20, 21, 23, 25, 30 and the live app), and the two heads of the
live app: ONE pass of the frozen DINOv2 network per frame (src/models/backbone.py, onnxruntime) gives 384 features,
then one SVM per head (stairs, place) turns them into the probability of each class. No PyTorch in the app."""
import json
import datetime
from pathlib import Path
import numpy as np
import joblib

from src.app.config import load_config
from src.app.onnx_models import open_model
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id
from src.models import backbone

ROOT = Path(__file__).resolve().parents[2]          # project folder
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SVM_FILES = {"ResNet-18 SVM": "svm", "DINOv2 SVM": "svm_dinov2"}   # model -> models/<head>_<name>.joblib (20)
APP_MODEL = "DINOv2 SVM"                             # the model the live app runs (chosen by 22, 2026-11-17)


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
    "speak_thresholds"), or `default` when there is no up-to-date choice."""
    kept, why_not = read_choice(head)
    if why_not:
        return default
    return json.loads((RESULTS / f"{head}_choice.json").read_text()).get(name, default)


def qu_weight(head, model):
    """How many times the QU train photos count when training this model (20 / 21): chosen by 22."""
    return choice_setting(head, "qu_weight", {}).get(model, 1)


def speak_check(head):
    """Warn when the speak thresholds in config/app.yaml are not the ones 22_choose_model.py chose for this head."""
    chosen = choice_setting(head, "speak_thresholds", None)
    if chosen is None:
        return f"WARNING: no speak thresholds from 22_choose_model.py for the {head} head"
    in_config = load_config("app")["speak_min_prob"]
    different = [c for c, t in chosen.items()
                 if (t is None) != (in_config.get(c) is None) or (t is not None and abs(in_config[c] - t) > 0.0005)]
    if different:
        return f"WARNING: speak_min_prob in config/app.yaml differs from results/{head}_choice.json for {different}"
    return ""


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


def svm_file(head, model):
    """models/<head>_svm.joblib (ResNet-18 SVM) or models/<head>_svm_dinov2.joblib (DINOv2 SVM), made by 20."""
    return MODELS / f"{head}_{SVM_FILES[model]}.joblib"


def load_heads(device="cpu", gpu_index=0):
    """The two heads of the live app; DINOv2 on the CPU or the GPU (device, see src/app/onnx_models.py), the SVMs
    always on the CPU (about 1 ms). Returns (backbone session, {head: predict}, lines for the startup print).
    predict(features) -> the probability of every class (in the order of HEAD_CLASSES[head]): the softmax of the
    SVM's decision scores (a relative score, not a calibrated probability; the same as svm_probs in training).
    What is SAID is decided in src/app/decide.py: the probabilities averaged over a time window against
    speak_min_prob in config/app.yaml. Raises RuntimeError when 22 kept another model than the app runs."""
    session = open_model(backbone.ONNX_PATH, device, gpu_index)
    limits = load_config("app")["speak_min_prob"]
    heads, lines = {}, [f"backbone: {backbone.NAME}, {file_date(backbone.ONNX_PATH).replace('trained', 'exported')}"]
    for head in ("stairs", "place"):
        kept, source = chosen_model(head)
        if kept != APP_MODEL:
            raise RuntimeError(f"22_choose_model.py kept '{kept}' for the {head} head, the app runs '{APP_MODEL}'")
        path = svm_file(head, kept)
        svm = joblib.load(path)["model"]
        order = [list(svm.classes_).index(c) for c in HEAD_CLASSES[head]]   # the SVM keeps its classes alphabetical

        def predict(features, svm=svm, order=order):
            scores = svm.decision_function(features[None])[0][order]
            e = np.exp(scores - scores.max())
            return e / e.sum()
        heads[head] = predict
        said = ", ".join(f"{c} >= {limits[c]}" for c in HEAD_CLASSES[head] if c in limits)
        warning = speak_check(head)
        lines.append(f"{head} head: {kept}, {file_date(path)}; chosen by {source}; speaks {said}"
                     + ("\n  " + warning if warning else ""))
    return session, heads, lines
