"""
Step 0: check that every dataset we need is really there BEFORE we start building.

What it checks
  1. The two stairs datasets inside data/raw/ (already included in the project zip):
     how many images, how many have an up / down label.
  2. MIT Indoor 67 on Hugging Face (Voxel51/IndoorSceneRecognition):
     downloads ONLY the label file (samples.json, about 22 MB), lists the 67 room classes,
     checks our 5 rooms exist, and downloads 3 real images to prove the images are reachable.
     The full 2.6 GB download happens later in step 2.

Run:   python scripts/00_check_datasets.py
Needs: pip install huggingface_hub pillow pyyaml
MIT path: mit_dir in config/data.yaml (data/raw/mit_indoor67, a junction to D:)
Output: results/dataset_check.md  (and PASS / FAIL lines in the terminal)
"""
import json
import os
import re
import glob
import collections
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]          # project folder
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
CFG = yaml.safe_load(open(ROOT / "config" / "data.yaml", encoding="utf-8"))
MIT_DIR = ROOT / CFG["mit_dir"]                     # junction to D:, path from config (relative to project)
os.environ["HF_HOME"] = CFG["hf_home"]              # keep the Hugging Face cache off C: (set before importing it)
NEEDED_ROOMS = ["corridor", "elevator", "classroom", "office", "bathroom"]
report = []                                         # lines for results/dataset_check.md


def say(line):
    """Print a line and keep it for the report."""
    print(line)
    report.append(line)


def stairs_label(xml_path):
    """Read one Pascal VOC XML file and turn its boxes into ONE image label.
    only upstair -> 'up', only downstair -> 'down', both -> 'both', only generic 'Stairs' -> 'generic'."""
    names = [o.findtext("name").strip().lower() for o in ET.parse(xml_path).getroot().findall("object")]
    up = any("up" in n for n in names)
    down = any("down" in n for n in names)
    if up and not down:
        return "up"
    if down and not up:
        return "down"
    return "both" if (up and down) else "generic"


def check_stairs():
    """Count images and labels in every stairs folder."""
    ok = True
    folders = [RAW / "stairs_mendeley"] + sorted((RAW / "stairs_roboflow").glob("*"))
    for folder in folders:
        if not folder.is_dir():
            continue
        images = [p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        labels = collections.Counter(stairs_label(x) for x in folder.rglob("*.xml"))
        say(f"- {folder.relative_to(ROOT)}: {len(images)} images, labels {dict(labels)}")
        if labels["up"] == 0 or labels["down"] == 0:
            ok = False
    say("STAIRS: PASS" if ok else "STAIRS: FAIL (a folder has no up or no down labels)")
    return ok


def sample_label(sample):
    """Get the class name of one FiftyOne sample (field 'ground_truth' -> 'label')."""
    gt = sample.get("ground_truth")
    if isinstance(gt, dict):
        return gt.get("label")
    return None


def check_mit():
    """Download only the label file of MIT Indoor 67 and 3 images, and check the classes."""
    try:
        from huggingface_hub import hf_hub_download
        from PIL import Image
    except ImportError:
        say("MIT: FAIL (run: pip install huggingface_hub pillow)")
        return False

    repo = "Voxel51/IndoorSceneRecognition"
    target = MIT_DIR
    try:
        path = hf_hub_download(repo, "samples.json", repo_type="dataset", local_dir=target)
    except Exception as e:                                   # no internet, blocked, renamed ...
        say(f"MIT: FAIL (could not download samples.json: {e})")
        return False

    data = json.load(open(path, encoding="utf-8"))
    samples = data["samples"] if isinstance(data, dict) else data
    counts = collections.Counter(sample_label(s) for s in samples)
    say(f"- MIT samples: {len(samples)}, classes: {len(counts)}")
    say("- classes: " + ", ".join(f"{k} ({v})" for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))))

    missing = [r for r in NEEDED_ROOMS if r not in counts]
    if missing:
        say(f"MIT: FAIL (missing rooms {missing}; check the class names above for another spelling)")
        return False

    # prove the image files themselves are downloadable: one corridor, one elevator, one bathroom
    for room in ["corridor", "elevator", "bathroom"]:
        s = next(s for s in samples if sample_label(s) == room)
        rel = s["filepath"].replace("\\", "/")
        rel = rel[rel.index("data/"):] if "data/" in rel else rel.lstrip("/")   # keep the repo-relative part
        img_path = hf_hub_download(repo, rel, repo_type="dataset", local_dir=target)
        w, h = Image.open(img_path).size
        say(f"- downloaded one {room} image: {rel} ({w}x{h})")

    say("MIT: PASS")
    return True


if __name__ == "__main__":
    say("# Dataset check")
    say("")
    say("## Stairs (local)")
    stairs_ok = check_stairs()
    say("")
    say("## MIT Indoor 67 (Hugging Face)")
    mit_ok = check_mit()
    say("")
    say("ALL GOOD, we can start." if (stairs_ok and mit_ok) else "SOMETHING FAILED, read the lines above.")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "dataset_check.md").write_text("\n".join(report), encoding="utf-8")
