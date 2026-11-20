"""
Data: take our QU photos with the hat camera.
  - asks for head, class and place, e.g. stairs / up / bldgC07_stairA
  - live preview at the size from config/app.yaml
  - SPACE = start / stop recording: one photo every qu_save_every_s seconds (config/app.yaml) into
    data/qu_photos/<head>/<class>/<place>_<nnn>.jpg; numbering continues after the photos already there
  - q = quit
Afterwards: put the place in config/qu_split.yaml (train or test), then run 07_build_dataset.py and
08_make_splits.py.

Run: python scripts/1_data/04_capture_qu.py
"""
import re
import sys
import time
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.app.camera import open_camera              # noqa: E402
from src.dataset import HEAD_CLASSES, QU_DIR        # noqa: E402

PRIVACY = """
PRIVACY RULES (course requirement)
  - no recognisable faces: wait until people have passed, or point the camera away
  - bathrooms only when EMPTY and with permission
  - the photos stay on the team's laptops (they are not put on GitHub)
"""


def ask(question, allowed=None):
    """Ask until the answer is one of `allowed` (or, for a place name, only letters, digits, _ and -)."""
    while True:
        answer = input(question).strip()
        if allowed is not None and answer in allowed:
            return answer
        if allowed is None and re.fullmatch(r"[A-Za-z0-9_-]+", answer):
            return answer
        print("  please type one of: " + (", ".join(allowed) if allowed else "letters, digits, _ or - (no spaces)"))


def next_number(folder, place):
    """Continue the numbering after the photos already there: <place>_001, <place>_002, ..."""
    numbers = [0]
    for p in folder.glob(f"{place}_*.jpg"):
        m = re.fullmatch(re.escape(place) + r"_(\d+)", p.stem)
        if m:
            numbers.append(int(m.group(1)))
    return max(numbers) + 1


if __name__ == "__main__":
    app = load_config("app")
    quality = load_config("data")["jpeg_quality"]
    print(PRIVACY)
    # what we are about to film: head, class and place decide the folder and the file names
    head = ask("head (stairs / place): ", list(HEAD_CLASSES))
    label = ask(f"class ({' / '.join(HEAD_CLASSES[head])}): ", HEAD_CLASSES[head])
    place = ask("place name, e.g. bldgC07_stairA: ")
    folder = QU_DIR / head / label
    folder.mkdir(parents=True, exist_ok=True)
    n = next_number(folder, place)                  # number of the next photo of this place

    # the camera opened like the live app; it starts paused (SPACE starts the recording)
    cap = open_camera(app["camera_index"], app["width"], app["height"])
    recording, saved, last_save = False, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("could not read a frame (camera_index in config/app.yaml?)")
            break

        # while recording: save one clean frame every qu_save_every_s seconds
        now = time.time()
        if recording and now - last_save >= app["qu_save_every_s"]:
            cv2.imwrite(str(folder / f"{place}_{n:03d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            n, saved, last_save = n + 1, saved + 1, now

        # preview with the info drawn on a copy (the saved photos stay clean)
        shown = frame.copy()
        if recording:
            cv2.circle(shown, (30, 30), 12, (0, 0, 255), -1)   # a red dot while recording
        cv2.putText(shown, f"{'REC' if recording else 'paused'}   {head}/{label}/{place}   saved now: {saved}"
                    f"   next: {place}_{n:03d}", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(shown, "SPACE start/stop   q quit   (no faces!)", (55, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("QU photos", shown)
        # the keys: SPACE switches recording on / off, q quits
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key == ord("q"):
            break

    # close the camera and the window, then say what to do next
    cap.release()
    cv2.destroyAllWindows()
    print(f"saved {saved} photos to {folder.relative_to(ROOT)}")
    print(f"next: put '{place}: train' or '{place}: test' under '{head}:' in config/qu_split.yaml,")
    print("      then run 07_build_dataset.py and 08_make_splits.py")
