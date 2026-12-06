"""
Download the FULL MIT Indoor 67 (Hugging Face mirror, about 2.6 GB) and check every image.

Where: mit_dir in config/data.yaml = data/raw/mit_indoor67. On our laptop that folder is a junction,
so the files really live on D:. The Hugging Face cache goes to hf_home from the same file, so
nothing big lands on C:.

What it checks
  - every image listed in samples.json exists and really opens (fully decoded, so truncated files fail)
  - count per class for our rooms + stairscase
  - lists any missing or broken file

Run:   python scripts/1_data/01_mit_full.py            (download, then check)
       python scripts/1_data/01_mit_full.py --check    (only check, no download)
Needs: pip install huggingface_hub pillow pyyaml
Output: results/dataset_check_full.md
"""
import os
import sys
import json
import time
import datetime
import collections
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
RESULTS = ROOT / "results"
CFG = yaml.safe_load(open(ROOT / "config" / "data.yaml", encoding="utf-8"))
MIT_DIR = ROOT / CFG["mit_dir"]                     # relative to the project (an absolute path also works)
os.environ["HF_HOME"] = str(ROOT / CFG["hf_home"])  # relative to the project; set before huggingface_hub is imported

from huggingface_hub import snapshot_download      # noqa: E402  (after HF_HOME on purpose)
from PIL import Image                               # noqa: E402

REPO = "Voxel51/IndoorSceneRecognition"
CLASSES_TO_COUNT = ["corridor", "elevator", "classroom", "office", "bathroom", "stairscase"]


def download():
    """Download the whole repo into MIT_DIR. Files already there are skipped, so it can be re-run.
    Without a Hugging Face token we may hit the rate limit (about 15 600 files), so retry a few times."""
    for attempt in range(1, 6):
        try:
            snapshot_download(REPO, repo_type="dataset", local_dir=MIT_DIR, max_workers=8)
            return
        except Exception as e:                       # rate limit, network drop ...
            print(f"download attempt {attempt} failed: {e}")
            if attempt < 5:
                print("waiting 5 minutes, then continuing where it stopped")
                time.sleep(300)
    sys.exit("download failed 5 times, see the errors above")


def image_path(sample):
    """samples.json path -> file on disk (keep the repo-relative 'data/...' part)."""
    rel = sample["filepath"].replace("\\", "/")
    rel = rel[rel.index("data/"):] if "data/" in rel else rel.lstrip("/")
    return MIT_DIR / rel


def check():
    """Open every listed image, count per class, collect missing and broken files."""
    # samples.json lists every image of the dataset with its class (the list may sit under "samples")
    data = json.load(open(MIT_DIR / "samples.json", encoding="utf-8"))
    samples = data["samples"] if isinstance(data, dict) else data
    listed = collections.Counter()                  # images per class in samples.json
    ok = collections.Counter()                      # images per class that really open
    missing, broken = [], []                        # the bad files, with their class
    for i, s in enumerate(samples):
        label = s["ground_truth"]["label"]          # the class name, e.g. "corridor"
        path = image_path(s)
        listed[label] += 1
        if not path.is_file():                      # listed, but not on disk
            missing.append((label, path))
            continue
        try:
            with Image.open(path) as im:
                im.load()                            # decode all pixels: catches truncated / corrupt files
            ok[label] += 1
        except Exception as e:                      # on disk, but it does not open
            broken.append((label, path, e))
        if (i + 1) % 2000 == 0:                     # a progress line every 2000 images
            print(f"checked {i + 1} / {len(samples)}")

    # files on disk vs listed (a quick sanity check that nothing extra or odd is in data/)
    on_disk = [p for p in (MIT_DIR / "data").rglob("*") if p.is_file()]
    size_gb = sum(p.stat().st_size for p in on_disk) / 1e9

    # write the report
    lines = [
        "# MIT Indoor 67: full download check",
        "",
        f"- date: {datetime.date.today()}",
        f"- folder: `{CFG['mit_dir']}` (mit_dir in config/data.yaml)",
        f"- source: https://huggingface.co/datasets/{REPO}",
        f"- images listed in samples.json: {len(samples)} in {len(listed)} classes",
        f"- image files on disk: {len(on_disk)} ({size_gb:.2f} GB)",
        f"- opened OK: {sum(ok.values())}, missing: {len(missing)}, broken: {len(broken)}",
        "",
        "| class | listed | opened OK |",
        "|---|---|---|",
    ]
    lines += [f"| {c} | {listed[c]} | {ok[c]} |" for c in CLASSES_TO_COUNT]   # only the classes we use
    lines.append("")
    # then the full list of every missing or broken file, if any
    if missing:
        lines.append(f"## Missing files ({len(missing)})")
        lines += [f"- {label}: `{p}`" for label, p in missing]
        lines.append("")
    if broken:
        lines.append(f"## Broken files ({len(broken)})")
        lines += [f"- {label}: `{p}` ({e})" for label, p, e in broken]
        lines.append("")
    good = not missing and not broken               # PASS only when every listed image is there and opens
    lines.append("MIT FULL: PASS, every listed image is there and opens." if good
                 else "MIT FULL: FAIL, see the missing / broken files above.")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "dataset_check_full.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return good                                     # the caller turns it into the exit code (0 = PASS)


if __name__ == "__main__":
    if "--check" not in sys.argv:
        download()
    sys.exit(0 if check() else 1)
