"""
Data: QU photos from the team's short hat-camera videos.
  data/qu_videos/<place>_<class>.mp4  (e.g. stairL_down.mp4, elevB_elevator.mp4; place = letters / digits, no "_")
  -> data/qu_photos/<head>/<class>/<place>_<nnn>.jpg, the head from the class (up / down / none -> stairs;
     corridor / elevator / classroom / office / bathroom / other -> place); numbering continues after the
     photos already there
  - 2 frames per second (qu_video_frames_per_s in config/data.yaml), at 1280 x 720 (config/app.yaml)
  - privacy: a frame in which YOLO11n sees a person (confidence >= yolo_conf of config/app.yaml) is dropped.
    The team still looks at the saved frames before using them (faces, reflections)
  - near-copies dropped with the same rules as 07_build_dataset.py, against the frames already kept for this
    place and the photos of the place already there: picture hash (phash, also mirrored) at most
    phash_max_distance bits apart, or ResNet-18 features with cosine >= near_copy_min_cosine
  - new places are added to config/qu_split.yaml (the place keeps the split it already has in the other head):
    of the new places of one class, every 3rd (the 2nd, 5th, 8th, ...) goes to "final", the others to "train",
    so about 2/3 train and 1/3 "final" = a new final test set that NOBODY looks at before the end (no script
    shows or scores it; 08 and 14 keep it out of training)
  - a video whose place already has photos in its class folder is skipped (already done)
  -> one line per video in data/qu_photos/qu_videos_map.csv (frames read / kept / dropped, split)
Afterwards: 07_build_dataset.py, 08_make_splits.py, then the training (13 to 17).

Run: python scripts/1_data/05_frames_from_video.py
     (--videos, --photos and --split only for testing on other folders)
"""
import re
import sys
import datetime
import argparse
from pathlib import Path
import cv2
import imagehash
import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, QU_DIR, read_csv, write_csv  # noqa: E402
from src.models.features import EVAL_TRANSFORM, feature_extractor  # noqa: E402

HEAD_OF = {c: head for head, classes in HEAD_CLASSES.items() for c in classes}   # class -> head
MAP_COLUMNS = ["video", "head", "class", "place", "split", "by_rule", "frames_read", "kept", "dropped_person",
               "dropped_near_copy", "date"]                     # by_rule: split given by the every-3rd rule


def picture(bgr):
    """OpenCV frame -> PIL RGB picture"""
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fingerprint(img, model):
    """phash of the picture and of its mirror image, and the ResNet-18 features scaled to length 1."""
    with torch.no_grad():
        f = model(EVAL_TRANSFORM(img)[None])[0].numpy()
    return (imagehash.phash(img), imagehash.phash(ImageOps.mirror(img)), f / np.linalg.norm(f))


def near_copy(fp, kept, data_cfg):
    """True when the picture is a near-copy of one already kept (the rules of 07_build_dataset.py)."""
    for h, _, f in kept:
        if min(fp[0] - h, fp[1] - h) <= data_cfg["phash_max_distance"] or float(fp[2] @ f) >= data_cfg["near_copy_min_cosine"]:
            return True
    return False


def next_number(folder, place):
    """Continue the numbering after the photos already there: <place>_001, <place>_002, ..."""
    numbers = [0] + [int(m.group(1)) for p in folder.glob(f"{place}_*.jpg")
                     if (m := re.fullmatch(re.escape(place) + r"_(\d+)", p.stem))]
    return max(numbers) + 1


def add_to_split(split_file, head, place, split, video):
    """Add `  <place>: <split>` at the end of the head's part of config/qu_split.yaml (comments are kept)."""
    raw = split_file.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"         # keep the file's own line endings
    lines = raw.decode("utf-8").splitlines()
    start = lines.index(f"{head}:")
    end = next((i for i in range(start + 1, len(lines)) if lines[i] and not lines[i].startswith((" ", "#"))),
               len(lines))
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1                                     # before the empty lines at the end of the part
    lines.insert(end, f"  {place}: {split}   # from video {video} ({datetime.date.today()})")
    split_file.write_bytes((newline.join(lines) + newline).encode("utf-8"))


def extract(video, folder, place, yolo, model, app_cfg, data_cfg):
    """Frames of one video into folder/<place>_<nnn>.jpg. Returns the counts for qu_videos_map.csv."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30           # a file that does not say its FPS: take 30
    step = max(1, round(fps / data_cfg["qu_video_frames_per_s"]))   # e.g. every 15th frame of a 30 FPS video
    size = (app_cfg["width"], app_cfg["height"])    # 1280 x 720, like the hat camera
    # the photos of this place that are already there count for the near-copy check
    kept = [fingerprint(Image.open(p).convert("RGB"), model) for p in sorted(folder.glob(f"{place}_*.jpg"))]
    number = next_number(folder, place)
    # the counts for qu_videos_map.csv
    count = {"frames_read": 0, "kept": 0, "dropped_person": 0, "dropped_near_copy": 0}
    n = -1                                          # frame number in the video (0 = the first)
    while True:
        ok, frame = cap.read()
        if not ok:                                  # end of the video
            break
        n += 1
        if n % step:                                # only every step-th frame is used
            continue
        count["frames_read"] += 1
        # the video must have the hat camera's shape (16:9 landscape); then it is resized to 1280 x 720
        h, w = frame.shape[:2]
        if abs(w / h - size[0] / size[1]) > 0.02:
            sys.exit(f"{video.name}: {w}x{h} is not 16:9 landscape like the hat camera (1280x720)")
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if (w, h) != size else frame
        # privacy: no frame with a person in it
        r = yolo(frame, conf=app_cfg["yolo_conf"], classes=[0], device="cpu", verbose=False)[0]   # class 0 = person
        if len(r.boxes):                            # at least one person found: drop the frame
            count["dropped_person"] += 1
            continue
        # almost the same as a frame or photo already kept (the camera barely moved): drop it too
        fp = fingerprint(picture(frame), model)
        if near_copy(fp, kept, data_cfg):
            count["dropped_near_copy"] += 1
            continue
        # keep it: later frames are compared with it too, and it is saved as <place>_<nnn>.jpg
        kept.append(fp)
        cv2.imwrite(str(folder / f"{place}_{number:03d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, data_cfg["jpeg_quality"]])
        number += 1
        count["kept"] += 1
    cap.release()
    return count


if __name__ == "__main__":
    # the three folders / files; the defaults are the real ones, other paths only for testing
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default=str(ROOT / "data" / "qu_videos"))
    parser.add_argument("--photos", default=str(QU_DIR))
    parser.add_argument("--split", default=str(ROOT / "config" / "qu_split.yaml"))
    args = parser.parse_args()
    videos_dir, photos_dir, split_file = Path(args.videos), Path(args.photos), Path(args.split)
    app_cfg, data_cfg = load_config("app"), load_config("data")
    # the splits the places already have, and the videos of earlier runs (the every-3rd rule counts them too)
    qu_split = yaml.safe_load(split_file.read_text(encoding="utf-8")) or {}
    map_file = photos_dir / "qu_videos_map.csv"
    done = read_csv(map_file) if map_file.exists() else []

    # the videos: <place>_<class>.mp4
    todo = []
    for video in sorted(videos_dir.glob("*.mp4")):
        # place = letters and digits, class = small letters; a wrong name stops the script
        m = re.fullmatch(r"([A-Za-z0-9]+)_([a-z]+)", video.stem)
        if not m or m.group(2) not in HEAD_OF:
            sys.exit(f"{video.name}: the name must be <place>_<class>.mp4 with a class of {list(HEAD_OF)}")
        place, label = m.groups()
        folder = photos_dir / HEAD_OF[label] / label   # the head follows from the class
        if any(folder.glob(f"{place}_*.jpg")):
            print(f"{video.name}: skipped, {HEAD_OF[label]}/{label} already has photos of {place}")
            continue
        todo.append((video, HEAD_OF[label], label, place, folder))
    if not todo:
        sys.exit(f"no new videos in {videos_dir}")

    # the two networks are loaded once, for all videos
    yolo = YOLO(str(ROOT / app_cfg["yolo_model"]))  # finds people (privacy)
    model = feature_extractor()                     # ResNet-18 features for the near-copy check
    for video, head, label, place, folder in todo:
        # the split of the place: as it is in config/qu_split.yaml (either head), else every 3rd new place
        # of this class -> final
        known = (qu_split.get(head) or {}).get(place) or (qu_split.get("place" if head == "stairs" else "stairs")
                                                          or {}).get(place)
        if known:
            split = known
        else:
            # new places of this class that got their split by the rule before: 0 -> train, 1 -> final,
            # 2 and 3 -> train, 4 -> final, ... (the 2nd, 5th, 8th new place goes to "final")
            new_of_class = sum(r["head"] == head and r["class"] == label and r["by_rule"] == "yes" for r in done)
            split = "final" if new_of_class % 3 == 1 else "train"
        folder.mkdir(parents=True, exist_ok=True)
        count = extract(video, folder, place, yolo, model, app_cfg, data_cfg)
        # a place new to this head gets its line in config/qu_split.yaml (and in memory, for the next videos)
        if (qu_split.get(head) or {}).get(place) is None:
            add_to_split(split_file, head, place, split, video.name)
            qu_split.setdefault(head, {})[place] = split
        # one line per video in qu_videos_map.csv, saved after every video (a crash keeps the videos already done)
        done.append(dict(video=video.name, head=head, place=place, split=split, date=f"{datetime.date.today()}",
                         by_rule="no" if known else "yes", **{"class": label}, **count))
        write_csv(map_file, done, MAP_COLUMNS)
        print(f"{video.name}: {count['frames_read']} frames read, {count['kept']} kept -> {head}/{label}/{place}_nnn.jpg, "
              f"{count['dropped_person']} with a person and {count['dropped_near_copy']} near-copies dropped; "
              f"place {place} -> {split}")
    print(f"\nwrote {map_file.relative_to(ROOT) if map_file.is_relative_to(ROOT) else map_file} and "
          f"{split_file.name}. Look at the new photos (faces?), then run 07_build_dataset.py and 08_make_splits.py.")
