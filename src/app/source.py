"""Where the live app's frames come from: the hat webcam (the real use), a video file, or a folder of photos
(for testing without a camera). Every source gives BGR frames like cv2.VideoCapture."""
from pathlib import Path
import cv2

from src.app.camera import open_camera
from src.dataset import IMAGE_EXT


def frames(kind, value, cfg):
    """Generator of (frame, name) pairs; it simply ends when the video or the photos run out.
    kind "camera": value = camera index (config/app.yaml camera_index by default), live frames
    kind "video":  value = a video file, every frame once
    kind "images": value = a folder; every photo (sorted by name) is given image_hold_frames times in a row,
                   like a camera that looks at it for a while, so the "3 of the last 5 checks" rule can work"""
    if kind == "camera":
        cap = open_camera(value, cfg["width"], cfg["height"])
        if not cap.isOpened():
            raise SystemExit(f"camera {value} does not open: change camera_index in config/app.yaml")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("the camera stopped giving frames")
                yield frame, f"camera {value}"
        finally:
            cap.release()

    elif kind == "video":
        cap = cv2.VideoCapture(str(value))
        if not cap.isOpened():
            raise SystemExit(f"cannot open the video {value}")
        try:
            n = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    return                           # end of the video
                n += 1
                yield frame, f"{Path(value).name} frame {n}"
        finally:
            cap.release()

    else:
        photos = sorted(p for p in Path(value).iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not photos:
            raise SystemExit(f"no photos in {value}")
        for path in photos:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"cannot read {path.name}, skipped")
                continue
            for _ in range(cfg["image_hold_frames"]):
                yield frame, path.name
