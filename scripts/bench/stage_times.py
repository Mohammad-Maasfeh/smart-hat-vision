"""Investigation (2026-11-16), item 1: where the time of ONE frame of today's app goes. The same steps as app.py's
step() and pipeline.process(), in the same order, each timed on its own, with a real Tk window:
  camera grab (waiting for the frame) | retrieve (convert) | light check | YOLO (+ Ultralytics' own pre / inference /
  post split) | heads input | stairs head | place head | decide | draw | show (PhotoImage + window update)
The place head runs on every frame here (to measure it); the app's FPS with its schedule is computed from the parts.
Camera mode first measures the camera alone (no models) for --camera-seconds.
usage: .venv_bench\\Scripts\\python scripts/bench/stage_times.py --label charger --source camera|video [--seconds 30]"""
import argparse
import importlib.util
import time
import tkinter as tk
import numpy as np
import cv2
from PIL import Image, ImageTk

from bench_lib import BENCH, ROOT, environment, save_run, stats
from src.app.camera import open_camera
from src.app.config import load_config
from src.app.decide import decide, new_state
from src.app.pipeline import load_models
from src.models.heads import to_input
from src.scratch.color import light_level
from src.scratch.geometry import angle_to_zone, pixel_to_angle

spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)                       # only its functions (draw); its main part is not run


def camera_alone(cap, seconds):
    """Frames per second of the camera with nothing else running, and the mean brightness (nothing is saved)."""
    n, t0, bright = 0, time.perf_counter(), []
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        if ok:
            n += 1
            if n % 10 == 0:
                bright.append(float(f[::8, ::8].mean()))
    return {"fps": round(n / (time.perf_counter() - t0), 2), "frames": n,
            "mean_brightness_0_255": round(float(np.mean(bright)), 1) if bright else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--source", choices=["camera", "video"], default="video")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--camera-seconds", type=float, default=10)
    args = parser.parse_args()
    cfg = load_config("app")
    env = environment(args.label)
    print(env)
    models, loaded = load_models(cfg)

    if args.source == "camera":
        cap = open_camera(cfg["camera_index"], cfg["width"], cfg["height"])
        assert cap.isOpened(), "camera does not open"
        for _ in range(30):                        # let the exposure settle
            cap.read()
        alone = camera_alone(cap, args.camera_seconds)
        print("camera alone:", alone)
    else:
        cap = cv2.VideoCapture(str(BENCH / "walk_test_fill.mp4"))
        alone = None

    root = tk.Tk()
    label = tk.Label(root, bg="black")
    label.pack()
    state = new_state()
    parts = {k: [] for k in ("grab", "retrieve", "light", "yolo", "yolo_pre", "yolo_infer", "yolo_post", "objects",
                             "heads_input", "stairs", "place", "decide", "draw", "show", "total")}
    n, t_start = 0, time.perf_counter()
    while time.perf_counter() - t_start < args.seconds:
        t0 = time.perf_counter()
        if not cap.grab():
            if args.source == "video":             # loop the test video
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        t1 = time.perf_counter()
        ok, frame = cap.retrieve()
        t2 = time.perf_counter()
        light = light_level(frame[::8, ::8, ::-1], cfg["light_dark_below"], cfg["light_dim_below"])
        t3 = time.perf_counter()
        r = models["yolo"](frame, conf=cfg["yolo_conf"], classes=models["keep_ids"], device="cpu", verbose=False)[0]
        t4 = time.perf_counter()
        objects = []
        for (x1, y1, x2, y2), conf, k in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy()):
            angle = float(pixel_to_angle((x1 + x2) / 2, frame.shape[1], cfg["camera_hfov_deg"]))
            objects.append({"name": r.names[int(k)], "conf": float(conf), "box": (int(x1), int(y1), int(x2), int(y2)),
                            "bottom": y2 / frame.shape[0], "angle": angle,
                            "zone": angle_to_zone(angle, cfg["ahead_half_angle_deg"])})
        t5 = time.perf_counter()
        image = to_input(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        t6 = time.perf_counter()
        stairs = models["stairs"](image)
        t7 = time.perf_counter()
        place = models["place"](image)
        t8 = time.perf_counter()
        result = {"light": light, "objects": objects, "stairs": stairs, "place": place}
        message, view = decide(state, result, time.time(), cfg)
        t9 = time.perf_counter()
        img = app.draw(frame, result, view, message, cfg)
        t10 = time.perf_counter()
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        label.configure(image=photo)
        root.update()
        t11 = time.perf_counter()
        n += 1
        if n <= 5:                                 # first frames: warm-up, not counted
            continue
        for k, a, b in (("grab", t0, t1), ("retrieve", t1, t2), ("light", t2, t3), ("yolo", t3, t4),
                        ("objects", t4, t5), ("heads_input", t5, t6), ("stairs", t6, t7), ("place", t7, t8),
                        ("decide", t8, t9), ("draw", t9, t10), ("show", t10, t11), ("total", t0, t11)):
            parts[k].append((b - a) * 1000)
        for k in ("pre", "infer", "post"):
            parts[f"yolo_{k}"].append(r.speed[{"pre": "preprocess", "infer": "inference", "post": "postprocess"}[k]])
    root.destroy()
    cap.release()
    summary = {k: stats(v) for k, v in parts.items()}
    loop_fps = 1000 / summary["total"]["mean"]
    place_ms = summary["place"]["mean"]
    # the app's schedule: the place head runs about once per second when the app is slower than min_fps
    app_fps = 1000 / (summary["total"]["mean"] - place_ms + place_ms * min(1.0, 1.0 / max(loop_fps, 1e-6)))
    env_end = environment(args.label + " (end)")
    out = {"env": env, "env_end": env_end, "source": args.source, "camera_alone": alone, "frames": n,
           "stages_ms": summary, "fps_every_head_every_frame": round(loop_fps, 2),
           "fps_app_schedule_estimate": round(app_fps, 2)}
    print(f"\n{args.source}: {n} frames; FPS with both heads every frame {loop_fps:.1f}; with the app's place schedule "
          f"about {app_fps:.1f}")
    for k, s in summary.items():
        print(f"  {k:12s} mean {s.get('mean')} ms  median {s.get('median')}  p90 {s.get('p90')}")
    print("saved", save_run(f"stages_{args.label}_{args.source}", out))
