"""Open the webcam the same way in every script (camera test, QU photo tool, camera FPS test, scratch demo, live app)."""
import platform
import cv2


def open_camera(index, width, height):
    """Open camera number `index` and ask for width x height. Returns a cv2.VideoCapture;
    check cap.isOpened(). The camera may give another size: read a frame to see the real one.
    - Windows: DirectShow opens in about 2 s (the default backend took 32 s on our laptop).
    - Linux / Pi: the default backend (V4L2) is fine.
    - MJPG: webcams only give 1280x720 at 30 FPS in MJPG (raw is about 10 FPS). It must be set
      AFTER the size, otherwise DirectShow ignores it (measured: 10 FPS before, 30 FPS after)."""
    # why DirectShow on Windows: it opens the camera in about 2 s, the default way took 32 s on our laptop
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # why MJPG, and why LAST: raw video is only about 10 FPS, and MJPG set before the size is ignored
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap
