"""Where the live app's frames come from: the hat webcam (the real use), a video file, or a folder of photos
(for testing without a camera). Every source gives BGR frames like cv2.VideoCapture, and in real time like a
camera (a video plays at its own speed; frames the models are too slow for are skipped by app.py)."""
import time
from pathlib import Path
import cv2

from src.app.camera import open_camera
from src.dataset import IMAGE_EXT


def frames(kind, value, cfg):
    """Generator of (frame, name) pairs; it simply ends when the video or the photos run out.
    kind "camera": value = camera index (config/app.yaml camera_index by default), live frames. A failed read
                   does not end the app: it is tried again (the camera is reopened after 0.5 s); meanwhile
                   (None, "camera: trying again") is given, after camera_retry_s (None, "camera lost"),
                   and it keeps trying until the camera is back
    kind "video":  value = a video file, played in real time (frame n comes n / fps seconds after the start)
    kind "images": value = a folder; every photo (sorted by name) is in front of the "camera" for image_hold_s
                   seconds, images_fps times per second, so the time windows of the decision can work"""
    if kind == "camera":
        # open the camera at the size of config/app.yaml; no camera at the start = stop with a clear message
        cap = open_camera(value, cfg["width"], cfg["height"])
        if not cap.isOpened():
            raise SystemExit(f"camera {value} does not open: change camera_index in config/app.yaml")
        lost_since = None                            # time of the first failed read, None = camera fine
        try:
            while True:
                ok, frame = cap.read()
                # a good frame: give it to app.py (yield: we go on from here when app.py asks for the next frame)
                if ok:
                    lost_since = None
                    yield frame, f"camera {value}"
                    continue
                # failed read (cable moved, camera unplugged): try again, reopen it, never give up
                now = time.time()
                lost_since = lost_since or now       # keep the time of the FIRST failed read
                if now - lost_since > 0.5:           # failing for 0.5 s: close and reopen the camera
                    cap.release()
                    cap = open_camera(value, cfg["width"], cfg["height"])
                # app.py shows this text; after camera_retry_s it is "camera lost", which the voice also says (once)
                lost = now - lost_since >= cfg["camera_retry_s"]
                yield None, "camera lost" if lost else "camera: trying again"
                time.sleep(0.1)                      # a short pause, so a lost camera does not keep the CPU busy
        finally:                                     # also when app.py stops asking: the camera is always freed
            cap.release()

    elif kind == "video":
        cap = cv2.VideoCapture(str(value))
        if not cap.isOpened():
            raise SystemExit(f"cannot open the video {value}")
        # the video's own frame rate (30 when the file does not give one) and the start time
        # why in real time: the decision averages over SECONDS, so the test video must run as fast as a real camera
        fps, t0 = cap.get(cv2.CAP_PROP_FPS) or 30.0, time.time()
        try:
            n = 0                                    # the number of the frame, for the timing and the name
            while True:
                ok, frame = cap.read()
                if not ok:
                    return                           # end of the video
                n += 1
                wait = t0 + n / fps - time.time()    # real time: wait until this frame is due
                if wait > 0:
                    time.sleep(wait)
                yield frame, f"{Path(value).name} frame {n}"
        finally:
            cap.release()

    else:
        # a folder: every photo file in it (IMAGE_EXT: .jpg, .png, ...), sorted by name
        # why sorted: the same order on every run, so a test can be repeated
        photos = sorted(p for p in Path(value).iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not photos:
            raise SystemExit(f"no photos in {value}")
        for path in photos:
            frame = cv2.imread(str(path))
            if frame is None:                        # not a readable picture (a broken file)
                print(f"cannot read {path.name}, skipped")
                continue
            # the same photo images_fps times per second for image_hold_s seconds, like a camera looking at it
            for _ in range(int(cfg["image_hold_s"] * cfg["images_fps"])):
                time.sleep(1 / cfg["images_fps"])
                yield frame, path.name
