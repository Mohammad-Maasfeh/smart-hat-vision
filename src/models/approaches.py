"""The six approaches we compared, each one runnable in the SAME app: app.py --method app1 ... app6 (approaches/appN.py).
Only the stairs and rooms model changes. The window, YOLO, the light check and the decision rules stay the same, so
the comparison is fair. This file is the only place where the approach is chosen (load_approach):
  app1  the classic stair detector (src/scratch/stair_lines.py): lecture code only, no learning, no rooms, no direction
  app2  ResNet-18 (frozen, ImageNet) + SVM            models made by 13 and 15
  app3  ResNet-18 fine-tuned on our photos            models made by 16
  app4  Version C: hand-made features + SVM           models made by 21
  app5  DINOv2 (frozen) + SVM: the hat's model        models made by 13 and 15 (src/models/heads.py)
  app6  DINOv2 fine-tuned + softmax: its last 2 blocks + our new layer, trained together; made by 32 (comparison only)
Without --method the app runs app5's models with no banner: exactly the normal hat (app-run).
Nothing is trained here: the saved models are only loaded. No PyTorch in the app: the networks run with onnxruntime."""
import cv2
import joblib
import numpy as np
from PIL import Image

from src.app.config import load_config
from src.app.onnx_models import open_model
from src.dataset import HEAD_CLASSES
from src.models import backbone, version_c
from src.models.heads import MODELS, ROOT, load_heads, svm_file
from src.scratch.stair_lines import detect_stairs, line_y

METHODS = {"app1": "classic stair detector (lecture code, no learning)", "app2": "ResNet-18 + SVM",
           "app3": "fine-tuned ResNet-18", "app4": "Version C (hand-made features + SVM, no deep learning)",
           "app5": "DINOv2 + SVM", "app6": "DINOv2 fine-tuned + softmax layer"}


def title(method):
    """The words of the window title and the banner, e.g. "app2: ResNet-18 + SVM, comparison only, not ..." """
    return f"{method}: {METHODS[method]}, " + ("the hat's model" if method == "app5"
                                               else "comparison only, not the hat's model")


def app_settings(cfg, method):
    """config/app.yaml, changed only for app1: it has no rooms model, and the voice may say "stairs" (no direction)."""
    if method != "app1":
        return cfg
    return {**cfg, "no_rooms_model": True, "speak_min_prob": {**cfg["speak_min_prob"], "stairs": 0.0}}


def need(path, script):
    """The path of a saved model; a clear error when it is missing (nothing is ever trained from here)."""
    if not path.exists():
        raise RuntimeError(f"{path.relative_to(ROOT).as_posix()} is missing: it is made by scripts/2_training/{script}")
    return path


def resnet_input(bgr):
    """A camera frame -> ResNet-18's input, exactly as in training (EVAL_TRANSFORM in src/models/features.py, without
    PyTorch): the whole picture squeezed to 224 x 224 with Pillow's bilinear resize, 0..1, ImageNet mean / std."""
    small = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((224, 224), Image.Resampling.BILINEAR)
    x = (np.asarray(small, np.float32) / 255 - backbone.MEAN) / backbone.STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def softmax(scores):
    """Scores -> numbers that add up to 1 (minus the largest first: the same result, and exp() cannot overflow)."""
    e = np.exp(scores - scores.max())
    return e / e.sum()


def svm_head(head, saved):
    """predict(one row of features) -> the probability of every class, in the order of HEAD_CLASSES[head] (the softmax
    of the SVM's scores, like svm_probs in training). saved = what 15 / 21 wrote with joblib."""
    svm = saved["model"]
    order = [list(svm.classes_).index(c) for c in HEAD_CLASSES[head]]   # the SVM keeps its classes alphabetical
    return lambda row: softmax(svm.decision_function(row[None])[0][order])


# ---------- app1 ----------
def classic():
    """The classic detector: extract = the whole chain on one frame; stairs = its yes / no as two "probabilities";
    lines = the lines it found, as (height at the left edge, height at the right edge), shares of the picture height."""
    settings = load_config("app")["stair_lines"]

    def extract(bgr):
        return detect_stairs(np.ascontiguousarray(bgr[:, :, ::-1]), settings)     # BGR -> RGB

    def stairs(found):
        return np.array([1.0, 0.0]) if found[0] == "stairs" else np.array([0.0, 1.0])   # STAIRS_ONLY order

    def lines(found):
        steps = found[1]
        h, w = steps["gray"].shape
        return {k: [(line_y(rho, theta, 0) / h, line_y(rho, theta, w) / h) for rho, theta, _ in steps[k]]
                for k in ("lines", "stair_lines")}
    text = "stairs / no stairs: classic detector src/scratch/stair_lines.py (no learning, no direction, no rooms model)"
    return extract, {"stairs": stairs, "lines": lines}, [text]


# ---------- app2 ----------
def resnet_svm(device, gpu_index):
    """Frozen ResNet-18 -> 512 features, one SVM per head (like the hat's model, with another network)."""
    path = need(MODELS / "resnet18_features.onnx", "13_export_models.py")
    session = open_model(path, device, gpu_index)
    heads = {head: svm_head(head, joblib.load(need(svm_file(head, "ResNet-18 SVM"), "15_train_svm.py")))
             for head in HEAD_CLASSES}
    return (lambda bgr: session.run(None, {"image": resnet_input(bgr)})[0][0], heads,
            ["heads: ResNet-18 (frozen, 512 features) + SVM, models/<head>_svm.joblib"])


# ---------- app3 ----------
def fine_tuned(device, gpu_index):
    """Fine-tuned ResNet-18: one whole network per head (two networks run on every frame)."""
    heads = {}
    for head in HEAD_CLASSES:
        session = open_model(need(MODELS / f"{head}_resnet18.onnx", "16_finetune.py"), device, gpu_index)
        heads[head] = lambda x, session=session: softmax(session.run(None, {"image": x})[0][0])
    return resnet_input, heads, ["heads: ResNet-18 fine-tuned on our photos, models/<head>_resnet18.onnx"]


# ---------- app4 ----------
def version_c_svm():
    """Version C: our hand-made features (each head kept its own HOG cell size and histogram bins) + one SVM per head."""
    cfg, stairs_cfg = load_config("train")["version_c"], load_config("app")["stair_lines"]
    saved = {head: joblib.load(need(MODELS / f"{head}_svm_version_c.joblib", "21_version_c.py")) for head in HEAD_CLASSES}
    used = {s["setting"] for s in saved.values()}
    cfg = {**cfg, "settings": {name: s for name, s in cfg["settings"].items() if name in used}}   # only what is needed
    heads = {}
    for head, s in saved.items():
        predict = svm_head(head, s)
        heads[head] = lambda found, predict=predict, setting=s["setting"]: predict(found[setting])
    return (lambda bgr: version_c.features(bgr, cfg, stairs_cfg), heads,
            ["heads: Version C, " + ", ".join(f"{h} {s['setting']}" for h, s in saved.items())
             + ", models/<head>_svm_version_c.joblib"])


# ---------- app6 ----------
def dinov2_fine_tuned(device, gpu_index):
    """DINOv2 fine-tuned + softmax, trained by scripts/2_training/32_dinov2_finetune.py (results/app6_explained.md).
    One whole network per head (two networks run on every frame, like app3). No SVM: the network classifies by itself."""
    heads = {}
    for head in HEAD_CLASSES:
        # the ONNX file = DINOv2 (blocks 1-10 as Meta made them, 11-12 trained by us) + our layer: scores = W x + b
        session = open_model(need(MODELS / f"{head}_dinov2_finetuned.onnx", "32_dinov2_finetune.py"), device, gpu_index)
        # picture -> one score per class -> softmax -> percentages that add up to 1 (the app speaks the largest)
        heads[head] = lambda x, session=session: softmax(session.run(None, {"image": x})[0][0])
    # the picture is prepared exactly like the hat's (backbone.to_input: 224 x 224, ImageNet mean and std)
    return backbone.to_input, heads, ["heads: DINOv2 fine-tuned + softmax layer, models/<head>_dinov2_finetuned.onnx"]


# ---------- app5 and the normal app ----------
def dinov2_svm(device, gpu_index):
    """The hat's model: DINOv2 + SVM (src/models/heads.py), one DINOv2 pass per frame for both heads."""
    session, heads, lines = load_heads(device, gpu_index)
    return lambda bgr: backbone.features(session, bgr), heads, lines


def load_approach(method=None, device="cpu", gpu_index=0):
    """THE place where the approach is chosen. Returns (extract, heads, start-up lines):
    extract(frame) -> what the heads need (features), computed once per frame; heads = {"stairs": predict, "place":
    predict}, predict(features) -> the probability of every class. app1 has no "place", but "lines" (to draw them)."""
    if method == "app1":
        return classic()
    if method == "app2":
        return resnet_svm(device, gpu_index)
    if method == "app3":
        return fine_tuned(device, gpu_index)
    if method == "app4":
        return version_c_svm()
    if method == "app6":
        return dinov2_fine_tuned(device, gpu_index)
    return dinov2_svm(device, gpu_index)             # app5, and no --method: the hat's own model
