"""The frozen network of both heads (2026-11-17): DINOv2 ViT-S/14 by Meta (Apache-2.0, github.com/facebookresearch/
dinov2), a vision transformer trained without labels on 142 million photos. It turns a photo into 384 numbers (its
"class token"); an SVM per head (stairs, place) decides from those 384 numbers. Chosen by 5-fold cross-validation
(scripts/2_training/14_choose_model.py): much better than ResNet-18 on our hat-camera photos (results/accuracy.md).
The SAME code prepares the photos for training (14, 15, 17) and the camera frames in the live app, and both run
the same ONNX file with onnxruntime (made by scripts/2_training/13_export_models.py), so training and live use exactly the
same numbers."""
from pathlib import Path
import cv2
import numpy as np

from src.app.onnx_models import open_model

ROOT = Path(__file__).resolve().parents[2]          # project folder
PROCESSED = ROOT / "data" / "processed"
ONNX_PATH = ROOT / "models" / "dinov2_vits14.onnx"  # photo -> 384 features
NAME = "DINOv2 ViT-S/14"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet mean / std (RGB), as DINOv2 was trained
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_input(bgr):
    """A BGR picture (camera frame or photo) -> the network input, 1 x 3 x 224 x 224: the whole picture squeezed to
    224 x 224 (no crop: stairs at the edge of the view must stay in; INTER_AREA = averaging, no flicker when
    shrinking), BGR -> RGB, 0..1, minus the ImageNet mean, divided by the standard deviation."""
    # why squeeze and not crop: a crop would lose stairs at the edge of the view
    small = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = small[:, :, ::-1].astype(np.float32) / 255
    # why this mean and std: DINOv2 was trained with exactly these numbers; other numbers would give other features
    return np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])


def features(session, bgr):
    """The 384 features of one BGR picture (session = open_model(ONNX_PATH))."""
    return session.run(None, {"image": to_input(bgr)})[0][0]


def cached_features(head, paths):
    """DINOv2 features of the given photos (project-relative paths), cached in
    data/processed/features_<head>_dinov2.npz; computed again when the list of photos changes (CPU, about 3 min
    for 1 500 photos). The photos are read with OpenCV like camera frames (none of ours has an EXIF rotation)."""
    cache = PROCESSED / f"features_{head}_dinov2.npz"
    if cache.exists():
        data = np.load(cache)
        # why a cache: the network is frozen, so a photo always gives the same 384
        # numbers; new photos = computed again
        if list(data["paths"]) == list(paths):
            return data["features"]
    if not ONNX_PATH.exists():
        raise SystemExit(f"{ONNX_PATH.relative_to(ROOT)} is missing: run python scripts/2_training/13_export_models.py")
    print(f"computing {NAME} features of {len(paths)} photos (CPU, a few minutes) ...", flush=True)
    session = open_model(ONNX_PATH)
    feats = np.stack([features(session, cv2.imread(str(ROOT / p))) for p in paths])
    np.savez(cache, paths=np.array(paths), features=feats)
    return feats
