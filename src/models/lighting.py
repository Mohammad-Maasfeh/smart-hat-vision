"""Lighting test and lighting copies (2026-11-22): a photo as the hat camera would see it with more or less light.
NOT used by the live app. The same function makes the test versions (in memory, scripts/3_evaluation/
30_lighting_test.py) and the training copies (files, scripts/1_data/28_lighting_copies.py), so both are made in
exactly the same way. Settings: lighting in config/train.yaml.
  level 1.0  the photo as it is
  level 1.5  every pixel x 1.5, cut at 255 (over-exposed: bright parts turn white), then the camera's JPEG
  level < 1  a low-light camera: every pixel x level (darker), a slight blur (the camera shakes during the longer
             exposure and its noise filter smooths), camera noise that grows as it gets darker (the camera raises
             its gain), then the camera's JPEG compression
The noise is "random" but fixed per photo and level (seeded from the photo's path), so every run gives the same
pictures."""
import hashlib
from pathlib import Path
import cv2
import numpy as np

from src.app.onnx_models import open_model
from src.models import backbone

ROOT = Path(__file__).resolve().parents[2]          # project folder


def relight_jpeg(bgr, level, cfg, key):
    """A BGR photo at another light level, as the bytes of the camera's JPEG (what a copy file holds).
    key = the photo's path: it fixes the noise, so the same photo and level always give the same picture."""
    # why the seed comes from the path: every run makes the same noise, so a result can be repeated
    seed = int(hashlib.md5(f"{key}|{level}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    img = bgr.astype(np.float32) * level            # brighter or darker: image arithmetic, pixel by pixel
    if level < 1:
        dark = 1 - level                             # 0 in full light, 0.92 at x0.08
        img = cv2.GaussianBlur(img, (0, 0), cfg["blur_px"] * dark)   # slight blur first (lens, shake) ...
        # why noise: in the dark a camera raises its gain, and the gain also makes the sensor's noise bigger
        img += rng.normal(0, cfg["noise"] * dark, img.shape)          # ... then the sensor's noise, per colour
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)   # back to 0..255 (x1.5 cuts the bright parts)
    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]])
    if not ok:
        raise RuntimeError(f"JPEG encoding failed for {key}")
    return jpeg.tobytes()


def relight(bgr, level, cfg, key):
    """The photo at another light level as a BGR picture (level 1.0: the photo itself, unchanged)."""
    if level == 1.0:
        return bgr
    return cv2.imdecode(np.frombuffer(relight_jpeg(bgr, level, cfg, key), np.uint8), cv2.IMREAD_COLOR)


def cached_features(cache, keys, picture):
    """DINOv2 features (384 each, the app's ONNX file on the CPU, exactly like training) of many pictures, cached in
    data/processed/<cache>.npz by key; only the keys not cached yet are computed. picture(key) -> BGR picture."""
    path = ROOT / "data" / "processed" / f"{cache}.npz"
    done = {}
    if path.exists():                                # the features already computed, by key
        data = np.load(path)
        done = dict(zip(data["keys"], data["features"]))
    todo = [k for k in keys if k not in done]
    if todo:
        print(f"computing {backbone.NAME} features of {len(todo)} pictures (CPU, about 15 per second) ...", flush=True)
        session = open_model(backbone.ONNX_PATH)
        for n, k in enumerate(todo, start=1):
            done[k] = backbone.features(session, picture(k))
            if n % 500 == 0 or n == len(todo):       # save now and then: a long run can be stopped and go on later
                np.savez(path, keys=np.array(list(done)), features=np.stack(list(done.values())))
                print(f"  {n} / {len(todo)}", flush=True)
    return np.stack([done[k] for k in keys])
