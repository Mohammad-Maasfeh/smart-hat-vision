"""Investigation (2026-11-16), item 2: what the hat camera really gives at 1280x720 MJPG.
For the DirectShow (the app's) and Media Foundation backends: open time, real size / format, frames per second
(after 30 warm-up frames), mean brightness; then with 30 FPS requested; with a fixed (manual) exposure short enough
for 30 FPS; the frame buffer (how many old frames wait in the driver = delay); and threaded capture (a thread
reads all the time while the main loop is busy 100 ms per frame, like the models).
The camera's exposure settings are read first and PUT BACK at the end (and checked). No frame is saved.
usage: .venv_bench\\Scripts\\python scripts/bench/camera_fps.py --label bright|dim [--seconds 10]"""
import argparse
import threading
import time
import numpy as np
import cv2

from bench_lib import environment, save_run
from src.app.config import load_config

BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}
PROPS = {"fps": cv2.CAP_PROP_FPS, "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "exposure": cv2.CAP_PROP_EXPOSURE,
         "buffersize": cv2.CAP_PROP_BUFFERSIZE, "gain": cv2.CAP_PROP_GAIN, "brightness": cv2.CAP_PROP_BRIGHTNESS}


def open_cam(index, backend, cfg, fps=None):
    """Like src/app/camera.py (size first, then MJPG), with the chosen backend; returns (cap, seconds to open)."""
    t = time.perf_counter()
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    ok, frame = cap.read()
    return cap, time.perf_counter() - t, frame


def info(cap, frame):
    four = int(cap.get(cv2.CAP_PROP_FOURCC))
    return {"size": None if frame is None else f"{frame.shape[1]}x{frame.shape[0]}",
            "fourcc": "".join(chr((four >> 8 * i) & 0xFF) for i in range(4)) if four > 0 else str(four),
            **{k: cap.get(v) for k, v in PROPS.items()}}


def measure(cap, seconds):
    """frames per second and mean brightness over `seconds` (after 30 warm-up frames)"""
    for _ in range(30):
        cap.read()
    n, t0, bright, gaps, last = 0, time.perf_counter(), [], [], time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        now = time.perf_counter()
        if ok:
            n += 1
            gaps.append((now - last) * 1000)
            last = now
            if n % 10 == 0:
                bright.append(float(f[::8, ::8].mean()))
    return {"fps": round(n / (time.perf_counter() - t0), 2), "frame_gap_ms_median": round(float(np.median(gaps)), 1),
            "mean_brightness_0_255": round(float(np.mean(bright)), 1) if bright else None}


def buffer_depth(cap):
    """After a 500 ms pause (the app busy with models), how many reads return at once (< 4 ms) = old frames that
    were waiting in the buffer. Each one is a frame older than 'now'."""
    for _ in range(10):
        cap.read()
    time.sleep(0.5)
    instant = 0
    for _ in range(10):
        t = time.perf_counter()
        cap.read()
        if (time.perf_counter() - t) * 1000 < 4:
            instant += 1
        else:
            break
    return instant


def threaded(cap, seconds, busy_ms=100):
    """A capture thread reads all the time; the main loop takes the newest frame and is busy busy_ms each time.
    Returns the capture rate, the rate the main loop got, and how old the frame was when used."""
    latest = {"frame": None, "t": 0.0, "n": 0}
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            ok, f = cap.read()
            if ok:
                latest.update(frame=f, t=time.perf_counter(), n=latest["n"] + 1)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    time.sleep(1.0)
    n0, t0, used, ages = latest["n"], time.perf_counter(), 0, []
    while time.perf_counter() - t0 < seconds:
        if latest["frame"] is not None:
            ages.append((time.perf_counter() - latest["t"]) * 1000)
            used += 1
            busy = time.perf_counter()
            while (time.perf_counter() - busy) * 1000 < busy_ms:   # stand-in for the models (CPU busy)
                pass
    stop.set()
    th.join(timeout=2)
    dt = time.perf_counter() - t0
    return {"capture_fps": round((latest["n"] - n0) / dt, 2), "loop_fps": round(used / dt, 2),
            "frame_age_ms_median": round(float(np.median(ages)), 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="bright / dim: where the camera points")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    cfg = load_config("app")
    index = cfg["camera_index"] if args.index is None else args.index
    out = {"env": environment(args.label), "index": index, "backends": {}}
    for name, backend in BACKENDS.items():
        res = {}
        cap, t_open, frame = open_cam(index, backend, cfg)
        if not cap.isOpened() or frame is None:
            out["backends"][name] = {"error": "did not open / no frame", "open_s": round(t_open, 2)}
            cap.release()
            continue
        original = {k: cap.get(PROPS[k]) for k in ("auto_exposure", "exposure")}
        res["open_s"] = round(t_open, 2)
        res["as_opened"] = info(cap, frame)
        res["default"] = measure(cap, args.seconds)
        res["buffer_old_frames_after_500ms"] = buffer_depth(cap)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        res["buffersize_1_accepted"] = cap.get(cv2.CAP_PROP_BUFFERSIZE)
        res["buffer_old_frames_after_500ms_with_buffersize_1"] = buffer_depth(cap)
        res["threaded_capture_busy_100ms"] = threaded(cap, args.seconds)
        cap.set(cv2.CAP_PROP_FPS, 30)
        res["ask_30fps"] = measure(cap, args.seconds)
        # fixed exposure: DirectShow / MSMF take log2(seconds): -5 = 1/32 s (31 ms), short enough for 30 FPS
        cap.set(cv2.CAP_PROP_EXPOSURE, -5)
        res["manual_exposure_-5"] = {"exposure_read_back": cap.get(cv2.CAP_PROP_EXPOSURE),
                                     "auto_read_back": cap.get(cv2.CAP_PROP_AUTO_EXPOSURE), **measure(cap, args.seconds)}
        # put the camera back as it was: auto exposure on (and the original values), then check
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, original["auto_exposure"])
        cap.set(cv2.CAP_PROP_EXPOSURE, original["exposure"])
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, original["auto_exposure"])
        res["original_exposure_settings"] = original
        res["restored_exposure_settings"] = {k: cap.get(PROPS[k]) for k in ("auto_exposure", "exposure")}
        res["after_restore"] = measure(cap, 3)
        cap.release()
        out["backends"][name] = res
        print(name, res)
    # check from a fresh open (the app's way) that auto exposure is back
    cap, t_open, frame = open_cam(index, cv2.CAP_DSHOW, cfg)
    out["fresh_open_after_test"] = {"auto_exposure": cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                                    "exposure": cap.get(cv2.CAP_PROP_EXPOSURE), **measure(cap, 3)}
    cap.release()
    print("fresh open after the test:", out["fresh_open_after_test"])
    print("saved", save_run(f"camera_{args.label}", out))
