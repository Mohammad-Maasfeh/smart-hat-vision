"""
Live app, camera test (2026-11-20): what the hat camera really gives, opened exactly the app's way (src/app/camera.py:
DirectShow on Windows, 1280 x 720, MJPG). No frame is saved.
  1. as it is set now (auto exposure; the driver's "low-light compensation" may lengthen the exposure in dim
     light, and then the camera gives fewer frames per second)
  2. auto exposure OFF with a fixed exposure of 1/32 s (DirectShow exposure -5, short enough for 30 FPS), then
     1/64 s (-6): a fixed exposure cannot be lengthened, so low-light compensation has nothing to act on
  then auto exposure is switched on again and checked from a fresh open, as the app opens it. The camera KEEPS a
  fixed exposure after it is closed (seen 2026-11-20), so this step matters; OpenCV cannot read the auto switch of
  this camera (it reports -1), so "put back" is judged by the picture: as bright as before (within 20 %).
Per setting: frames per second (after 30 warm-up frames), the gap between frames, the mean brightness (0-255) and
our own light check (light_level of src/scratch/color.py with the limits of config/app.yaml: dark / dim / bright).
Run with the room light on, then off:
    python scripts/4_demo_and_tools/25_camera_fps.py --label bright        (and --label dim)
-> results/camera_fps_<label>.json
"""
import sys
import json
import time
import argparse
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.camera import open_camera              # noqa: E402
from src.app.config import load_config              # noqa: E402
from src.scratch.color import light_level           # noqa: E402

EXPOSURE = {"exposure": cv2.CAP_PROP_EXPOSURE, "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE}


def measure(cap, seconds, cfg):
    """Frames per second over `seconds` (after 30 warm-up frames), the median gap between frames, the mean
    brightness and our light check (on every 10th frame, every 8th pixel, like the app)."""
    for _ in range(30):                             # warm-up: these frames are not counted
        cap.read()
    n, gaps, bright, levels = 0, [], [], []         # frames, gaps in ms, brightness, light checks
    t0 = last = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, frame = cap.read()                      # waits until the camera gives the next frame
        now = time.perf_counter()
        if not ok:                                  # no frame: not counted
            continue
        n += 1
        gaps.append((now - last) * 1000)            # time since the previous frame, in ms
        last = now
        # every 10th frame: brightness and our light check on a small copy (every 8th pixel; BGR -> RGB)
        if n % 10 == 0:
            small = frame[::8, ::8]
            bright.append(float(small.mean()))
            levels.append(light_level(small[:, :, ::-1], cfg["light_dark_below"], cfg["light_dim_below"]))
    # one light check for the whole run: a 1 x 1 gray picture with the mean V of all checked frames
    mean_v = float(np.mean([v for _, v in levels]))
    return {"fps": round(n / (time.perf_counter() - t0), 1), "frame_gap_ms_median": round(float(np.median(gaps)), 1),
            "brightness_0_255": round(float(np.mean(bright)), 1),
            "light_check": light_level(np.full((1, 1, 3), mean_v * 255), cfg["light_dark_below"],
                                       cfg["light_dim_below"])[0] + f" (mean V {mean_v:.2f})"}


def exposure_now(cap):
    """The exposure settings the camera reports (DirectShow: exposure in log2 seconds)."""
    return {k: cap.get(p) for k, p in EXPOSURE.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="bright / dim: the room light")
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    cfg = load_config("app")
    index = cfg["camera_index"]
    cap = open_camera(index, cfg["width"], cfg["height"])
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"camera {index} gives no picture")
    original = exposure_now(cap)
    out = {"label": args.label, "camera_index": index, "size": f"{frame.shape[1]} x {frame.shape[0]}",
           "original_settings": original}

    # 1. as set now
    out["1. as set now (auto exposure)"] = measure(cap, args.seconds, cfg)
    print("as set now:", out["1. as set now (auto exposure)"], original, flush=True)
    # 2. auto exposure off: fixed exposure 1/32 s, then 1/64 s
    for value, name in ((-5, "2a. auto exposure off, 1/32 s (-5)"), (-6, "2b. auto exposure off, 1/64 s (-6)")):
        cap.set(cv2.CAP_PROP_EXPOSURE, value)
        out[name] = {**measure(cap, args.seconds, cfg), "settings_read_back": exposure_now(cap)}
        print(name, out[name], flush=True)
    # auto exposure on again (DirectShow through OpenCV: 0.75 = auto; tested 2026-11-20), then a fresh open like the app
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    cap.release()
    cap = open_camera(index, cfg["width"], cfg["height"])
    out["3. auto exposure on again (fresh open)"] = measure(cap, args.seconds, cfg)
    cap.release()
    before = out["1. as set now (auto exposure)"]["brightness_0_255"]
    after = out["3. auto exposure on again (fresh open)"]["brightness_0_255"]
    out["put back (as bright as before, within 20 %)"] = abs(after - before) <= 0.2 * before
    print("auto exposure on again:", out["3. auto exposure on again (fresh open)"],
          "put back:", out["put back (as bright as before, within 20 %)"])
    (ROOT / "results" / f"camera_fps_{args.label}.json").write_text(json.dumps(out, indent=2))
    print(f"wrote results/camera_fps_{args.label}.json")
