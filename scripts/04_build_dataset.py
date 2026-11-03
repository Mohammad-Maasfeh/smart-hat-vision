"""
Step 2: build the cleaned, balanced photo sets for both heads.

  sources -> clean every photo (EXIF rotation, 3-channel RGB, size check, shrink to 640)
          -> duplicate groups: same file stem (Mendeley / Roboflow "<stem>_output") OR same picture
             by phash, also when one copy is mirrored. Every group gets one id (dup_group).
          -> label conflicts: copies of one photo with different labels -> ALL copies dropped
          -> one copy per group is kept
          -> photos rejected in the review tool (07) are left out
          -> caps per class (stairs 450, "none" = size of the larger of up/down; place 250)
  Output: data/processed/<head>/<class>/*.jpg   cleaned copies (JPEG quality 95)
          data/processed/<head>_selected.csv    the chosen photos (path,label,source,place,dup_group,src)
          data/processed/<head>_dropped.csv     everything left out, with the reason

Re-run after the labelling tool (06), the review tool (07) or new QU photos; then run 05_make_splits.py.
Run: python scripts/04_build_dataset.py
"""
import sys
import collections
from pathlib import Path
import numpy as np
import imagehash
from PIL import ImageOps

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import (HEAD_CLASSES, PROCESSED, MANUAL_LABELS, REJECTED, rel, read_csv, write_csv,  # noqa: E402
                         clean_image, mit_images, stairs_public_images, qu_images, name_stem,
                         processed_path, random_key)

cfg = load_config("data")
MIT_DIR = ROOT / cfg["mit_dir"]
SOURCE_RANK = {"mendeley": 0, "mit": 1}             # which copy of a duplicate group we keep (lower first);
                                                     # Roboflow (640x640 stretched) and hand-labelled copies = 2


def collect(head, mit, manual):
    """All candidate photos of one head (dicts), and the ones already dropped (no usable label)."""
    cands, dropped = [], []

    def add(path, label, source, group_class="", place=""):
        cands.append(dict(src=path, label=label, source=source, group_class=group_class, place=place))

    def drop(path, label, source, reason):
        dropped.append(dict(src=path, label=label, source=source, reason=reason))

    if head == "stairs":
        for path, label, source in stairs_public_images():
            if label in ("up", "down"):
                add(path, label, source)
            elif label == "generic":                 # box without direction: usable only with a hand label
                hand = manual.get(rel(path))
                if hand in ("up", "down"):
                    add(path, hand, "roboflow_manual")
                else:
                    drop(path, "", source, "no direction: " + ("marked not usable" if hand else "not labelled yet"))
            else:
                drop(path, "", source, {"both": "both up and down boxes", "nolabel": "no label file"}[label])
        for path, mit_class in mit:
            if mit_class in cfg["stairs_none_from"]:
                add(path, "none", "mit", group_class=mit_class)
            elif mit_class == "stairscase" and manual.get(rel(path)) in ("up", "down"):
                add(path, manual[rel(path)], "mit_manual")
    else:
        for path, mit_class in mit:
            if mit_class in cfg["place_classes"]:
                add(path, mit_class, "mit", group_class=mit_class)
            elif mit_class in cfg["place_other_from"]:
                add(path, "other", "mit", group_class=mit_class)

    for path, label, place in qu_images(head):       # our QU photos (none yet is fine)
        add(path, label, "qu", place=place)
    return cands, dropped


def clean_and_hash(cands, dropped):
    """Open every candidate once: drop unreadable and too small photos, and compute the picture
    hash (phash) of the photo AND of its mirror image (Mendeley contains flipped copies)."""
    kept = []
    for i, c in enumerate(cands, start=1):
        try:
            img, (w, h) = clean_image(c["src"], cfg["long_side_px"])
        except Exception as e:
            dropped.append(dict(c, reason=f"unreadable: {type(e).__name__}"))
            continue
        if min(w, h) < cfg["min_short_side_px"]:
            dropped.append(dict(c, reason=f"too small: {w}x{h}"))
            continue
        c["pixels"] = w * h
        c["hash"] = int(str(imagehash.phash(img)), 16)
        c["hash_mirror"] = int(str(imagehash.phash(ImageOps.mirror(img))), 16)
        kept.append(c)
        if i % 500 == 0:
            print(f"  opened {i} / {len(cands)}")
    return kept


def duplicate_groups(cands):
    """Union-find: two photos are in the same group if
       - both come from Mendeley / Roboflow and have the same stem before "_output", or
       - their phashes differ in <= phash_max_distance bits (also comparing with the mirror image).
    Returns the group number of every candidate."""
    parent = list(range(len(cands)))

    def find(i):                                     # the group "leader" of photo i
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[find(i)] = find(j)

    # same file stem
    first_with_stem = {}
    for i, c in enumerate(cands):
        stem = name_stem(c["src"].name) if (c["source"] == "mendeley" or c["source"].startswith("roboflow")) else None
        if stem is not None:
            if stem in first_with_stem:
                join(i, first_with_stem[stem])
            else:
                first_with_stem[stem] = i

    # same picture: count differing bits of the 64-bit hashes (numpy, one photo against all later ones)
    h = np.array([c["hash"] for c in cands], dtype=np.uint64)
    h_mirror = np.array([c["hash_mirror"] for c in cands], dtype=np.uint64)
    t = cfg["phash_max_distance"]
    for i in range(len(cands) - 1):
        near = (np.bitwise_count(h[i + 1:] ^ h[i]) <= t) | (np.bitwise_count(h_mirror[i + 1:] ^ h[i]) <= t)
        for j in np.nonzero(near)[0]:
            join(i, i + 1 + int(j))
    return [find(i) for i in range(len(cands))]


def keep_one_per_group(head, cands, groups, dropped):
    """Give every group an id; drop ALL copies if they disagree on the label; else keep one copy
    (Mendeley / MIT original first, then the biggest)."""
    members = collections.defaultdict(list)
    for c, g in zip(cands, groups):
        members[g].append(c)
    kept = []
    ordered = sorted(members.values(), key=lambda group: min(rel(c["src"]) for c in group))
    for n, group in enumerate(ordered, start=1):
        for c in group:
            c["dup_group"] = f"{head}_{n:05d}"
        labels = sorted({c["label"] for c in group})
        if len(labels) > 1:
            for c in group:
                dropped.append(dict(c, reason="label conflict: copies say " + " vs ".join(labels)))
            continue
        group.sort(key=lambda c: (SOURCE_RANK.get(c["source"], 2), -c["pixels"], rel(c["src"])))
        kept.append(group[0])
        for c in group[1:]:
            dropped.append(dict(c, reason=f"duplicate: copy of {rel(group[0]['src'])}"))
    return kept


def pick(items, n):
    """n photos in a fixed random order, spread evenly over the MIT classes they came from
    (round robin; for up/down there is just one "class")."""
    by_class = collections.defaultdict(list)
    for c in sorted(items, key=lambda c: random_key(cfg["seed"], rel(c["src"]))):
        by_class[c["group_class"]].append(c)
    queues = [by_class[k] for k in sorted(by_class)]
    chosen = []
    while len(chosen) < n and any(queues):
        for q in queues:
            if q and len(chosen) < n:
                chosen.append(q.pop(0))
    return chosen


def apply_caps(head, kept, dropped):
    """Caps per class for the public photos. QU photos are never capped."""
    public = collections.defaultdict(list)
    for c in kept:
        if c["source"] != "qu":
            public[c["label"]].append(c)
    if head == "stairs":
        up = pick(public["up"], cfg["cap_stairs"])
        down = pick(public["down"], cfg["cap_stairs"])
        none = pick(public["none"], max(len(up), len(down)))   # balanced with the larger of up / down
        chosen = up + down + none
    else:
        chosen = [c for label in HEAD_CLASSES["place"] for c in pick(public[label], cfg["cap_place"])]
    chosen_ids = {id(c) for c in chosen}
    for label in public:
        for c in public[label]:
            if id(c) not in chosen_ids:
                dropped.append(dict(c, reason="over the cap"))
    return chosen + [c for c in kept if c["source"] == "qu"]


def write_images(head, selected):
    """Save the cleaned copy of every selected photo (skipped if already there) and delete old copies
    that are no longer selected, so the folders always match <head>_selected.csv."""
    wanted = {c["out"] for c in selected}
    for i, c in enumerate(selected, start=1):
        if not c["out"].exists():
            c["out"].parent.mkdir(parents=True, exist_ok=True)
            img, _ = clean_image(c["src"], cfg["long_side_px"])
            img.save(c["out"], quality=cfg["jpeg_quality"])
        if i % 500 == 0:
            print(f"  saved {i} / {len(selected)}")
    for label in HEAD_CLASSES[head]:
        for p in (PROCESSED / head / label).glob("*.jpg"):
            if p not in wanted:
                p.unlink()


def build(head, mit, manual, rejected):
    print(f"\n== {head} ==")
    cands, dropped = collect(head, mit, manual)
    print(f"  {len(cands)} candidate photos, opening them ...")
    cands = clean_and_hash(cands, dropped)
    kept = keep_one_per_group(head, cands, duplicate_groups(cands), dropped)

    # where each photo will be saved; photos marked wrong in the review tool are left out
    for c in kept:
        c["out"] = processed_path(head, c["label"], c["source"], c["src"])
    assert len({c["out"] for c in kept}) == len(kept), "two photos would get the same file name"
    reviewed_ok = []
    for c in kept:
        if rel(c["out"]) in rejected:
            dropped.append(dict(c, reason=f"rejected in review: {rejected[rel(c['out'])]}"))
        else:
            reviewed_ok.append(c)

    selected = apply_caps(head, reviewed_ok, dropped)
    write_images(head, selected)

    # the two CSV files
    write_csv(PROCESSED / f"{head}_selected.csv",
              [dict(c, path=rel(c["out"]), src=rel(c["src"])) for c in sorted(selected, key=lambda c: rel(c["out"]))],
              ["path", "label", "source", "place", "dup_group", "src"])
    write_csv(PROCESSED / f"{head}_dropped.csv",
              [dict(c, src=rel(c["src"])) for c in dropped],
              ["src", "label", "source", "dup_group", "reason"])

    # short summary in the terminal
    count = collections.Counter((c["label"], c["source"]) for c in selected)
    for label in HEAD_CLASSES[head]:
        parts = ", ".join(f"{s} {n}" for (lab, s), n in sorted(count.items()) if lab == label)
        print(f"  {label:10s} {sum(n for (lab, s), n in count.items() if lab == label):4d}  ({parts})")
    reasons = collections.Counter(d["reason"].split(":")[0] for d in dropped)
    print("  dropped:", ", ".join(f"{r} {n}" for r, n in reasons.most_common()))


if __name__ == "__main__":
    mit = mit_images(MIT_DIR)
    classes = collections.Counter(c for _, c in mit)
    print(f"MIT Indoor 67: {len(mit)} photos, {len(classes)} classes")
    print(", ".join(f"{k} ({v})" for k, v in sorted(classes.items())))
    for name in cfg["place_classes"] + cfg["place_other_from"] + cfg["stairs_none_from"]:
        assert name in classes, f"MIT has no class '{name}' (check the spelling in config/data.yaml)"

    manual = {r["file"]: r["label"] for r in read_csv(MANUAL_LABELS)}
    rejected = {r["path"]: r["reason"] for r in read_csv(REJECTED)}
    print(f"hand labels: {len(manual)}, rejected in review: {len(rejected)}")
    for head in HEAD_CLASSES:
        build(head, mit, manual, rejected)
    print("\nnext: python scripts/05_make_splits.py")
