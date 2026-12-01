"""Shared dataset code of the data scripts (04 to 12): where the images come from, how every image is
opened, and the CSV files written by the human tools (stairs labels, photo review, team review)."""
import csv
import json
import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]          # project folder
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
QU_DIR = ROOT / "data" / "qu_photos"
MANUAL_LABELS = RAW / "stairs_manual_labels.csv"     # stairs pool labels: 06_label_stairs.py / 10_team_review.py
MANUAL_COLUMNS = ["file", "label", "model_says", "unsure", "decided_by"]
REJECTED = PROCESSED / "rejected.csv"               # photos marked wrong: 09_review.py, 10_team_review.py
REJECTED_COLUMNS = ["path", "head", "label", "reason", "decided_by"]
REVIEWED = PROCESSED / "reviewed.csv"               # photos a human has checked: 09_review.py, 10_team_review.py
SUSPECT_REVIEW = PROCESSED / "suspect_review.csv"   # Claude's verdict on the step-3 suspects, 10_team_review.py
SUSPECT_COLUMNS = ["path", "head", "label", "claude_says", "model_says", "p_label", "decided_by"]
# decided_by: claude_suggested (not checked yet), human_confirmed / human_rejected (team review, 10),
# human_labelled (typed in 06_label_stairs.py). Only labels a human gave or confirmed are used.
# why: an AI suggestion alone is not a label; a person must have typed it or confirmed it
HUMAN_OK = ("human_confirmed", "human_labelled")
HEAD_CLASSES = {"stairs": ["up", "down", "none"],
                "place": ["corridor", "elevator", "classroom", "office", "bathroom", "other"]}
STAIRS_ONLY = ["stairs", "none"]                     # app1 only (the classic detector cannot tell up from down)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".gif", ".bmp")
FOLDER_LABELS = {"upstair": "up", "downstair": "down"}   # Roboflow "folder format" (staircaseclassify)


def rel(path):
    """Project-relative path with "/" (same on Windows and Linux). Used as the key in every CSV."""
    return Path(path).relative_to(ROOT).as_posix()


def read_csv(path):
    """All rows of a CSV file as dicts ([] if the file does not exist yet)."""
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    """Write rows (dicts) to a CSV file with the given columns."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_image(path, long_side):
    """Open any image the same way: fix the EXIF rotation, make it 3-channel RGB (MIT has grayscale,
    palette GIF and transparent PNG files), shrink so the long side is long_side (never enlarge).
    Returns (image, (width, height) before shrinking)."""
    with Image.open(path) as im:
        # why: phones save photos lying on their side with a note "turn me"; without this stairs would lie sideways
        im = ImageOps.exif_transpose(im)             # phone photos: turn them the right way up
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            white = Image.new("RGB", im.size, (255, 255, 255))
            white.paste(im, mask=im.getchannel("A"))  # transparent parts become white
            im = white
        else:
            im = im.convert("RGB")
    size = im.size
    if max(size) > long_side:
        scale = long_side / max(size)
        im = im.resize((round(size[0] * scale), round(size[1] * scale)), Image.Resampling.LANCZOS)
    return im, size


def mit_images(mit_dir):
    """All MIT Indoor 67 images as (path, class), read from samples.json (FiftyOne format, plain json)."""
    samples = json.load(open(Path(mit_dir) / "samples.json", encoding="utf-8"))["samples"]
    out = []
    for s in samples:
        rel_path = s["filepath"].replace("\\", "/")
        rel_path = rel_path[rel_path.index("data/"):]  # keep the repo-relative "data/..." part
        out.append((Path(mit_dir) / rel_path, s["ground_truth"]["label"]))
    return out


def places365_images(places_dir):
    """All Places365 validation photos as (path, category), e.g. category "corridor" or "elevator/door".
    Read from the two text files that come with the download. [] if Places365 is not downloaded."""
    places_dir = Path(places_dir)
    if not (places_dir / "places365_val.txt").exists():
        return []
    names = {}
    for line in open(places_dir / "categories_places365.txt", encoding="utf-8"):
        name, number = line.split()
        names[number] = name[3:]                     # "/e/elevator/door" -> "elevator/door"
    out = []
    for line in open(places_dir / "places365_val.txt", encoding="utf-8"):
        file, number = line.split()
        out.append((places_dir / "val_256" / file, names[number]))
    return out


def direction(box_names):
    """Box class names of one photo -> ONE label: only up boxes -> "up", only down -> "down",
    both -> "both", only the generic "Stairs" box -> "generic"."""
    up = any("up" in n.lower() for n in box_names)
    down = any("down" in n.lower() for n in box_names)
    # why "both" is not used: the hat must say ONE direction, so a photo with both cannot teach it anything
    if up and down:
        return "both"
    return "up" if up else "down" if down else "generic"


def stairs_public_images():
    """Every photo of the public stairs sets with one label: (path, label, source).
    label: "up", "down", "both", "generic" (box without direction) or "nolabel".
    Reads Pascal VOC XML (Mendeley, Roboflow), YOLO txt (Roboflow's other export format) and the
    folder format (staircaseclassify: train/upstair/x.jpg, the class is the folder name).
    Roboflow's own train/valid/test folders are simply merged (we make our own split)."""
    folders = [(RAW / "stairs_mendeley", "mendeley")]
    folders += [(f, "roboflow_" + f.name) for f in sorted((RAW / "stairs_roboflow").iterdir()) if f.is_dir()]
    out = []
    for folder, source in folders:
        yolo_names = None
        if (folder / "data.yaml").exists():          # YOLO export: class names in data.yaml
            names = yaml.safe_load(open(folder / "data.yaml", encoding="utf-8"))["names"]
            yolo_names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
        for img in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT):
            xml = img.with_suffix(".xml")
            txt = img.parent.parent / "labels" / (img.stem + ".txt")   # YOLO: .../images/x.jpg -> .../labels/x.txt
            if xml.exists():
                boxes = [o.findtext("name").strip() for o in ET.parse(xml).getroot().findall("object")]
                out.append((img, direction(boxes), source))
            elif yolo_names is not None and txt.exists():
                ids = [int(line.split()[0]) for line in txt.read_text().splitlines() if line.strip()]
                out.append((img, direction([yolo_names[i] for i in ids]), source))
            elif img.parent.name in FOLDER_LABELS:
                out.append((img, FOLDER_LABELS[img.parent.name], source))
            else:
                out.append((img, "nolabel", source))
    return out


def qu_images(head):
    """Our QU photos data/qu_photos/<head>/<class>/<place>_<nnn>.jpg as (path, class, place)."""
    out = []
    for label in HEAD_CLASSES[head]:
        for p in sorted((QU_DIR / head / label).glob("*.jpg")):
            out.append((p, label, p.stem.rsplit("_", 1)[0]))
    return out


def name_stem(filename):
    """Mendeley and Roboflow give copies of the same photo names like "<stem>_output...":
    "IMG_1_output.jpg", "IMG_1_output_jpg.rf.ab12.jpg", "IMG_1_output.jpg_flip.png" -> "IMG_1".
    Names without "_output" -> None (short names like "21" are re-used for different photos)."""
    return filename.split("_output")[0] if "_output" in filename else None


def processed_path(head, label, source, src):
    """Where the cleaned copy of a photo goes: data/processed/<head>/<label>/<source>__<folder>__<name>_<id>.jpg
    <id> = 6 characters from the original path: MIT has names that differ only in spaces or upper/lower
    case ("Waiting Room.JPG", "Waiting_Room.jpg"), which would otherwise give the same file on Windows."""
    name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{source}__{Path(src).parent.name}__{Path(src).stem}")
    return PROCESSED / head / label / f"{name}_{hashlib.md5(rel(src).encode()).hexdigest()[:6]}.jpg"


def suspect_rejections(count_claude_suggested=False):
    """The suspects that are WRONG, as {processed path: reason}: Claude said "wrong label" / "bad photo" /
    "face" and a human confirmed it, or Claude said "right" and a human disagreed. Rows not checked yet
    (claude_suggested) count only with count_claude_suggested=True (config/data.yaml)."""
    out = {}
    for r in read_csv(SUSPECT_REVIEW):
        if r["decided_by"] == "claude_suggested" and count_claude_suggested and r["claude_says"] != "right":
            out[r["path"]] = f"{r['claude_says']} (Claude, not checked yet)"
        elif r["decided_by"] == "human_confirmed" and r["claude_says"] != "right":
            out[r["path"]] = f"{r['claude_says']} (Claude, human-confirmed)"
        elif r["decided_by"] == "human_rejected" and r["claude_says"] == "right":
            out[r["path"]] = "wrong (a human disagreed with Claude's \"right\")"
    return out


def split_group(row):
    """The unit a split (08_make_splits.py) or a cross-validation fold (14_choose_model.py) never cuts in two:
    - a QU photo: its whole place (QU photos are split by place)
    - a Mendeley WhatsApp photo "IMG-<date>-WA<n>": the whole series of that date (shots of the same staircase)
    - any other photo: its duplicate / near-copy group (dup_group)"""
    # why the whole PLACE: photos of one staircase look almost the same; with some in training and some in the test
    # the model would already know the test staircase and the score would be too good
    if row["source"] == "qu":
        return "qu/" + row["place"]
    # why the whole WhatsApp series: these are shots of the same staircase, taken one after the other
    series = re.search(r"IMG-(\d{8})-WA\d+", row["path"])
    if series:
        return "whatsapp/" + series.group(1)
    return row["dup_group"]


def train_val_id(manifest):
    """Short fingerprint of the train + val photos of a manifest: 17_evaluate.py checks with it that the
    model choice of 14_choose_model.py was made on the same photos."""
    # why sorted: the same photos must give the same fingerprint, in whatever order they are listed
    paths = sorted(r["path"] for r in manifest if r["split"] in ("train", "val"))
    return hashlib.md5("\n".join(paths).encode()).hexdigest()[:12]


def random_key(seed, text):
    """A fixed "random" number per photo: the same on every run, and removing one photo does not
    reshuffle the others (a rebuild after the review keeps the same selection)."""
    return hashlib.md5(f"{seed}:{text}".encode()).hexdigest()
