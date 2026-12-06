"""
Download the big files that are not in git and unzip them into the right folders: the trained models, the demo
video and the dataset. GitHub refuses files over 100 MB in git, so they are zip files attached to the GitHub
Release "assets" of https://github.com/Mohammad-Maasfeh/smart-hat-vision .

  models      -> models/          637 MB  the trained models of app.py and approaches/app1.py ... app6.py
  demo        -> data/demo/        11 MB  the demo video (USE_VIDEO = True at the top of app.py)
  dataset     -> data/processed/, data/qu_photos/   354 MB  only to train or evaluate again (what is in it and why
                                  some photos are not: data/processed/LICENSES.md after the download, or README.md)
  old-models  -> models/          507 MB  models/first_run, round2, v2: older training rounds, not used by any code

Run (in the project folder; any Python 3.8+, it needs no extra package):
  python scripts/4_demo_and_tools/download_assets.py               models + demo: enough to run the app
  python scripts/4_demo_and_tools/download_assets.py --dataset     also the dataset
  python scripts/4_demo_and_tools/download_assets.py --all         everything
A file that is already there is never overwritten (it is skipped and counted). Every zip is checked (size and
SHA-256) before anything is unzipped, and deleted after unzipping (--keep-zips keeps it in the project folder).
"""
import sys
import hashlib
import zipfile
import argparse
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
URL = "https://github.com/Mohammad-Maasfeh/smart-hat-vision/releases/download/assets/"
# what: (zip file, size in bytes, SHA-256, the only folders it may write to)
ASSETS = {
    "models": ("smart-hat-models.zip", 637162724,
               "f7d1c56885b9006fa014b4aabf774b3ff2a18fde3ff813018b8cd99d9898e7ed", ("models/",)),
    "demo": ("smart-hat-demo-video.zip", 10950521,
             "3ff0e8e55e26675ff902084726240a3254ad5cfc8717cbce290a73be9c9412d3", ("data/demo/",)),
    "dataset": ("smart-hat-dataset.zip", 353526252,
                "328928a416c653744e99d44fd0e66e7c99569798aefaa69f6a98124d2d303dfc", ("data/processed/", "data/qu_photos/")),
    "old-models": ("smart-hat-models-old-rounds.zip", 507402562,
                   "7447b782d78f8267974d0d8ef408e3c17e699c088c81fbf1160ca1f1957d3d6b", ("models/",)),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(name, size, digest):
    """The zip in the project folder (*.zip is in .gitignore), downloaded once and checked."""
    target, part = ROOT / name, ROOT / (name[:-4] + ".partial.zip")
    if target.exists() and target.stat().st_size == size and sha256(target) == digest:
        print(f"  {name}: already downloaded")
        return target
    print(f"  {name}: downloading {size / 1e6:.0f} MB ...")
    done, shown = 0, -1
    with urllib.request.urlopen(URL + name, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if done * 10 // max(size, 1) > shown:      # a line every 10 %
                shown = done * 10 // max(size, 1)
                print(f"    {min(100, shown * 10)} %  ({done / 1e6:.0f} MB)", flush=True)
    if part.stat().st_size != size or sha256(part) != digest:
        part.unlink()
        sys.exit(f"{name}: the download is not the expected file (size or SHA-256 differ): run this script again")
    part.replace(target)
    return target


def unzip(path, allowed):
    """Unzip into the project folder: only into the allowed folders, never over a file that is already there."""
    written = skipped = 0
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts or not info.filename.startswith(allowed):
                sys.exit(f"{path.name}: unexpected file {info.filename}: nothing more unzipped")
            target = ROOT.joinpath(*name.parts)
            if target.exists():
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            written += 1
    return written, skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the models, the demo video and the dataset")
    parser.add_argument("--dataset", action="store_true", help="also the dataset (data/processed, data/qu_photos)")
    parser.add_argument("--all", action="store_true", help="everything, also the older training rounds")
    parser.add_argument("--keep-zips", action="store_true", help="keep the downloaded zip files")
    args = parser.parse_args()
    wanted = ["models", "demo"] + (["dataset"] if args.dataset or args.all else []) + (["old-models"] if args.all else [])
    for what in wanted:
        name, size, digest, allowed = ASSETS[what]
        print(f"{what}:")
        path = download(name, size, digest)
        written, skipped = unzip(path, allowed)
        print(f"  unzipped: {written} files written, {skipped} already there (not changed)")
        if not args.keep_zips:
            path.unlink()
    print("done. Open app.py in VS Code and press Run (USE_VIDEO = True at the top of app.py plays the demo video).")
