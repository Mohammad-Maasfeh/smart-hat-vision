"""
Download the Places365 VALIDATION set, small 256 x 256 version (about 500 MB, 36 500 photos,
100 per category), with torchvision, and check the photos we use.

Where: places365_dir in config/data.yaml = data/raw/places365. On our laptop that folder is a junction,
so the files really live on D: (D:\\<folder>\\places365), same as MIT.

What it checks
  - every photo of the categories we use (places365_to_place + places365_stairs) exists and really opens
  - count per category

Run:   python scripts/1_data/02_places365.py            (download if not there yet, then check)
       python scripts/1_data/02_places365.py --check    (only check, no download)
Output: results/dataset_check_places365.md
"""
import sys
import datetime
import collections
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import places365_images            # noqa: E402

cfg = load_config("data")
PLACES_DIR = ROOT / cfg["places365_dir"]
USED = list(cfg["places365_to_place"]) + [cfg["places365_stairs"]]


def download():
    """torchvision downloads the file lists and val_256.tar (md5 checked) and unpacks them.
    It refuses to unpack a second time, so we skip it when val_256/ is already there."""
    from torchvision.datasets import Places365
    if (PLACES_DIR / "val_256").exists():
        print("val_256/ is already there, no download")
        return
    Places365(str(PLACES_DIR), split="val", small=True, download=True)


def check():
    """Open every photo of the categories we use, count per category, collect missing and broken files."""
    photos = places365_images(PLACES_DIR)           # (path, category) of every photo in the file list
    if not photos:
        sys.exit(f"no Places365 file list in {PLACES_DIR}")
    listed, ok = collections.Counter(), collections.Counter()   # photos per category: listed / really open
    missing, broken = [], []
    for path, category in photos:
        if category not in USED:                    # only the categories config/data.yaml uses
            continue
        listed[category] += 1
        if not path.is_file():                      # listed, but not on disk
            missing.append((category, path))
            continue
        try:
            with Image.open(path) as im:
                im.load()                            # decode all pixels: catches truncated / corrupt files
            ok[category] += 1
        except Exception as e:                      # on disk, but it does not open
            broken.append((category, path, e))
    on_disk = len(list((PLACES_DIR / "val_256").glob("*.jpg")))   # all photos, of every category

    # the report
    # which of our classes each category feeds (the staircase photos go to the labelling tool 06_label_stairs.py)
    to_class = dict(cfg["places365_to_place"], **{cfg["places365_stairs"]: "stairs labelling tool (06)"})
    lines = ["# Places365 validation set (small, 256 px): download check", "",
             f"- date: {datetime.date.today()}",
             f"- folder: `{PLACES_DIR}` (places365_dir in config/data.yaml)",
             "- source: http://places2.csail.mit.edu/ (downloaded with torchvision.datasets.Places365, "
             "split=\"val\", small=True)",
             f"- photos listed: {len(photos)} in {len(set(c for _, c in photos))} categories; "
             f"files in val_256/: {on_disk}",
             f"- categories we use: opened OK {sum(ok.values())}, missing {len(missing)}, broken {len(broken)}",
             "", "| Places365 category | goes to | listed | opened OK |", "|---|---|---|---|"]
    lines += [f"| {c} | {to_class[c]} | {listed[c]} | {ok[c]} |" for c in USED]
    lines.append("")
    # then the full list of every missing or broken file, if any
    if missing:
        lines += [f"## Missing files ({len(missing)})"] + [f"- {c}: `{p}`" for c, p in missing] + [""]
    if broken:
        lines += [f"## Broken files ({len(broken)})"] + [f"- {c}: `{p}` ({e})" for c, p, e in broken] + [""]
    # PASS: nothing missing or broken, and every category we use has photos
    good = not missing and not broken and all(listed[c] for c in USED)
    lines.append("PLACES365: PASS, every photo we use is there and opens." if good
                 else "PLACES365: FAIL, see above (a category with 0 photos = wrong name in config/data.yaml).")
    (ROOT / "results" / "dataset_check_places365.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return good


if __name__ == "__main__":
    if "--check" not in sys.argv:
        download()
    sys.exit(0 if check() else 1)
