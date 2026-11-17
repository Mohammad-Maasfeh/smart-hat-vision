"""
Step 1: live webcam + ready YOLO11n (COCO), only the classes a walker cares about.
  - boxes drawn, FPS on screen
  - position from the box centre: left third "front-left", middle "ahead", right third "front-right"
  - prints one line per frame, e.g. "chair ahead, person front-left"
  - speaks only the nearest object (biggest box), never the same message within obstacle_repeat_s,
    speech runs in a background thread so the video never freezes
  - prints the average inference time over the first 100 frames
  - q quits

Run: python scripts/02_yolo_live.py          (GPU if there is one)
     python scripts/02_yolo_live.py --cpu    (force CPU, for the benchmark)
"""
import sys
import time
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.app.camera import open_camera              # noqa: E402
from src.app.speech import start_speaker            # noqa: E402

cfg = load_config("app")


def position(box_centre_x, frame_width):
    """Which third of the image the box centre is in."""
    if box_centre_x < frame_width / 3:
        return "front-left"
    if box_centre_x > 2 * frame_width / 3:
        return "front-right"
    return "ahead"


# GPU if available (device 0), else CPU
device = "cpu" if ("--cpu" in sys.argv or not torch.cuda.is_available()) else 0
print("device:", torch.cuda.get_device_name(0) if device == 0 else "CPU")

# load YOLO11n (downloads into models/ the first time) and turn our class names into COCO ids
model = YOLO(str(ROOT / cfg["yolo_model"]))
name_to_id = {name: i for i, name in model.names.items()}
keep_ids = [name_to_id[name] for name in cfg["keep_classes"]]       # KeyError = typo in config

cap = open_camera(cfg["camera_index"], cfg["width"], cfg["height"])
ok, frame = cap.read()
if not ok:
    sys.exit(f"camera {cfg['camera_index']} does not open: change camera_index in config/app.yaml")
model(frame, device=device, verbose=False)          # warm-up: the first call is slow (loading, CUDA setup)

say, _ = start_speaker()                            # (the second value: the voice status)
last_spoken = {}                                     # message -> time it was last spoken
infer_ms = []                                        # inference time of the first 100 frames
fps, t_prev = 0.0, time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("could not read a frame, stopping")
        break
    w = frame.shape[1]

    # detection: only our classes, only confident boxes
    t0 = time.perf_counter()
    result = model(frame, conf=cfg["yolo_conf"], classes=keep_ids, device=device, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()          # (x1, y1, x2, y2) per object
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    if len(infer_ms) < 100:
        infer_ms.append((time.perf_counter() - t0) * 1000)
        if len(infer_ms) == 100:
            print(f"YOLO11n average inference over 100 frames: {sum(infer_ms) / 100:.1f} ms "
                  f"({'GPU' if device == 0 else 'CPU'}), loop FPS {fps:.1f}")

    # one message per object: "<name> <position>"
    messages = [f"{model.names[c]} {position((x1 + x2) / 2, w)}" for (x1, y1, x2, y2), c in zip(boxes, class_ids)]
    print(", ".join(messages) if messages else "(nothing)")

    # speak only the nearest object = the biggest box, and not the same message twice within obstacle_repeat_s
    if messages:
        areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
        nearest = messages[areas.index(max(areas))]
        now = time.time()
        if now - last_spoken.get(nearest, 0) >= cfg["obstacle_repeat_s"]:
            say(nearest)
            last_spoken[nearest] = now

    # draw boxes + FPS (smoothed so the number is readable)
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / max(now - t_prev, 1e-6))
    t_prev = now
    shown = result.plot()
    cv2.putText(shown, f"FPS {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("YOLO11n live (q quits)", shown)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
