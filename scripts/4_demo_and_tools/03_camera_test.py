"""
Camera test: which camera index is the hat camera, and does it give 1280 x 720?
  - tries camera indexes 0 to 4 and says which ones open
  - opens the index from config/app.yaml, asks for 1280x720 and prints the size the camera REALLY gives
  - live preview, capture FPS over 100 frames, saves one frame to results/camera_test.jpg
  - q quits

Run: python scripts/4_demo_and_tools/03_camera_test.py
"""
import sys
import time
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.app.camera import open_camera              # noqa: E402

cfg = load_config("app")

# 1. which camera indexes open? (laptop: 0 = built-in camera, the USB webcam is then usually 1)
for i in range(5):
    cap = open_camera(i, cfg["width"], cfg["height"])
    ok = cap.isOpened() and cap.read()[0]
    print(f"camera {i}: {'opens' if ok else 'no camera'}")
    cap.release()

# 2. open the camera from the config and check the size it really gives
index = cfg["camera_index"]
cap = open_camera(index, cfg["width"], cfg["height"])
ok, frame = cap.read()
if not ok:
    sys.exit(f"camera {index} does not open: change camera_index in config/app.yaml")
h, w = frame.shape[:2]
print(f"camera {index}: asked for {cfg['width']}x{cfg['height']}, camera gives {w}x{h}")

# 3. live preview; capture FPS over the first 100 frames; save the 100th frame
count, fps, t0 = 0, None, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        print("could not read a frame, stopping")
        break
    count += 1
    if count == 100:
        fps = 100 / (time.time() - t0)
        print(f"capture FPS over 100 frames: {fps:.1f}")
        cv2.imwrite(str(ROOT / "results" / "camera_test.jpg"), frame)    # saved before we draw on it
        print("saved results/camera_test.jpg")

    # overlay: real size and FPS
    info = f"{w}x{h}   FPS {fps:.1f}" if fps else f"{w}x{h}   measuring FPS ({count}/100)"
    cv2.putText(frame, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("camera test (q quits)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
