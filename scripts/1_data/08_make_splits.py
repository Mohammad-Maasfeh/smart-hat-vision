"""
Data: split the selected photos into train / val / test and write the manifests (no file copies).
  public photos: 90 % train / 10 % test, stratified by class, seed 42; then 10 % of train -> val.
                 Grouped: a whole duplicate group, and a whole Mendeley WhatsApp series (IMG-<date>-WA...:
                 shots of the same staircase), always goes to the SAME split (split_group in src/dataset.py).
  QU photos:     split BY PLACE with config/qu_split.yaml (places not listed there -> test). A place can also be
                 "final": the final test set that nobody looks at before the end (from 05_frames_from_video.py);
                 no script trains on it, shows it or scores it.
Output: data/processed/<head>_manifest.csv  with columns path,label,source,place,split,dup_group

Re-runnable: when QU photos arrive, run 07_build_dataset.py and then this script again.
Run: python scripts/1_data/08_make_splits.py
"""
import sys
import collections
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, write_csv, split_group  # noqa: E402

cfg = load_config("data")
qu_split = load_config("qu_split") or {}


def split_off(rows, fraction):
    """Split rows into (rest, part), part = about `fraction` of the rows, stratified by label,
    never cutting a split_group in two (StratifiedGroupKFold; its first fold is the part)."""
    # why stratified: every split gets the same share of each class. why group: copies of one photo never end up in
    # two splits (that would be cheating). 10 % = the first of 10 folds
    folds = StratifiedGroupKFold(n_splits=round(1 / fraction), shuffle=True, random_state=cfg["seed"])
    labels = [r["label"] for r in rows]
    groups = [split_group(r) for r in rows]
    rest, part = next(folds.split(np.zeros(len(rows)), labels, groups))
    return [rows[i] for i in rest], [rows[i] for i in part]


for head in HEAD_CLASSES:
    rows = read_csv(PROCESSED / f"{head}_selected.csv")
    if not rows:
        sys.exit(f"no data/processed/{head}_selected.csv: run scripts/1_data/07_build_dataset.py first")

    # public photos: test first, then val out of train
    public = [r for r in rows if r["source"] != "qu"]
    # why the test photos first: they are put away before anything is chosen or trained
    train, test = split_off(public, cfg["public_test_fraction"])
    train, val = split_off(train, cfg["val_fraction_of_train"])
    for part, name in [(train, "train"), (val, "val"), (test, "test")]:
        for r in part:
            r["split"] = name

    # QU photos: the whole place goes to train, test or final
    places = qu_split.get(head) or {}
    for r in rows:
        if r["source"] == "qu":
            # why by place: the test then measures staircases and rooms the model has NEVER seen, like a new building
            r["split"] = places.get(r["place"], "test")
            if r["split"] not in ("train", "test", "final"):
                sys.exit(f"config/qu_split.yaml: {head} / {r['place']} must be train, test or final")

    # check: no duplicate group, WhatsApp series or QU place in two splits
    splits_of_group = collections.defaultdict(set)
    for r in rows:
        splits_of_group[r["dup_group"]].add(r["split"])
        splits_of_group[split_group(r)].add(r["split"])
    # why stop here: a leak between train and test would make every number of the report too good
    assert all(len(s) == 1 for s in splits_of_group.values()), "a duplicate group / series / place is in two splits"

    write_csv(PROCESSED / f"{head}_manifest.csv", rows, ["path", "label", "source", "place", "split", "dup_group"])

    # table in the terminal: class x split (QU separately)
    count = collections.Counter((r["label"], r["split"], r["source"] == "qu") for r in rows)
    print(f"\n{head}: {len(rows)} photos -> data/processed/{head}_manifest.csv")
    print(f"  {'class':10s} {'train':>6s} {'val':>6s} {'test':>6s} {'QU train':>9s} {'QU test':>8s} {'QU final':>9s}")
    for label in HEAD_CLASSES[head]:
        print(f"  {label:10s} {count[(label, 'train', False)]:6d} {count[(label, 'val', False)]:6d} "
              f"{count[(label, 'test', False)]:6d} {count[(label, 'train', True)]:9d} {count[(label, 'test', True)]:8d} "
              f"{count[(label, 'final', True)]:9d}")
