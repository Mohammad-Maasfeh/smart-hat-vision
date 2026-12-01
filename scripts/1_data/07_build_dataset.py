"""
Data: build the cleaned, balanced photo sets for both heads.

  sources -> clean every photo (EXIF rotation, 3-channel RGB, size check, shrink to 640)
          -> duplicate groups, across ALL sources of a head: same file stem (Mendeley / Roboflow
             "<stem>_output") OR same picture by phash (also when one copy is mirrored) OR a near-copy
             (crop, burst photo: ResNet-18 features with cosine similarity >= 0.95).
             Every group gets one id (dup_group).
          -> label conflicts: copies of one photo with different labels -> ALL copies dropped
          -> a photo rejected in the review tool (09) or the team review (10) takes its whole group with it
  Stairs pool photos (06 / 10) are used only with a human-given or human-confirmed up / down label.
          -> one copy per group is kept
          -> only_checked_photos (config): public photos only if a human checked them (reviewed.csv)
          -> caps per class (stairs 450, "none" = size of the larger of up/down; place 350)
  Output: data/processed/<head>/<class>/*.jpg   cleaned copies (JPEG quality 95)
          data/processed/<head>_selected.csv    the chosen photos (path,label,source,place,dup_group,src)
          data/processed/<head>_dropped.csv     everything left out, with the reason

Re-run after the labelling tool (06), the review tool (09) or new QU photos; then run 08_make_splits.py.
Run: python scripts/1_data/07_build_dataset.py
"""
import sys
import collections
from pathlib import Path
import numpy as np
import imagehash
import torch
from PIL import ImageOps

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import (HEAD_CLASSES, PROCESSED, MANUAL_LABELS, REJECTED, REVIEWED, HUMAN_OK, rel, read_csv,  # noqa: E402
                         write_csv, clean_image, mit_images, places365_images, stairs_public_images,
                         qu_images, name_stem, processed_path, random_key, suspect_rejections)
from src.models.features import EVAL_TRANSFORM, feature_extractor  # noqa: E402

cfg = load_config("data")
MIT_DIR = ROOT / cfg["mit_dir"]
PLACES_DIR = ROOT / cfg["places365_dir"]
SOURCE_RANK = {"mendeley": 0, "mit": 1}             # which copy of a duplicate group we keep (lower first);
                                                     # Roboflow (640x640 stretched), Places365 (256x256) and
                                                     # hand-labelled copies = 2
FEATURE_CACHE = PROCESSED / "dedup_features.npz"     # ResNet-18 features of every candidate, by source path


def collect(head, mit, places, manual):
    """All candidate photos of one head (dicts), and the ones already dropped (no usable label)."""
    cands, dropped = [], []

    # a usable photo; group_class = the MIT / Places365 class it came from (the caps spread over these, see pick),
    # place = the QU place (QU photos are split by place)
    def add(path, label, source, group_class="", place=""):
        cands.append(dict(src=path, label=label, source=source, group_class=group_class, place=place))

    # a photo we cannot use, with the reason (it ends up in <head>_dropped.csv)
    def drop(path, label, source, reason):
        dropped.append(dict(src=path, label=label, source=source, reason=reason))

    def hand_labelled(path, source):
        """A photo of the labelling pool (06 / 10): used only when its up / down label was typed or
        confirmed by a human (AI-assisted labelling, human-verified)."""
        row = manual.get(rel(path))                 # its line in stairs_manual_labels.csv, if any
        if row is None:
            drop(path, "", source, "no direction: not labelled yet")
        elif row["label"] not in ("up", "down"):
            drop(path, "", source, "no direction: marked not usable")
        # typed or confirmed by a human (Claude's guess alone only counts if count_claude_suggested is on)
        elif row["decided_by"] in HUMAN_OK or (row["decided_by"] == "claude_suggested" and cfg["count_claude_suggested"]):
            add(path, row["label"], source)
        elif row["decided_by"] == "human_rejected":
            drop(path, "", source, f"no direction: a human rejected Claude's \"{row['label']}\"")
        else:
            drop(path, "", source, f"no direction: Claude's \"{row['label']}\" not confirmed yet")

    if head == "stairs":
        # the public stairs sets (Mendeley, Roboflow): the label comes from their own label files
        for path, label, source in stairs_public_images():
            if label in ("up", "down"):
                add(path, label, source)
            elif label == "generic":                 # box without direction: usable only with a hand label
                hand_labelled(path, "roboflow_manual")
            else:
                drop(path, "", source, {"both": "both up and down boxes", "nolabel": "no label file"}[label])
        # MIT: some rooms give "none" (no stairs); MIT's staircase class has no up / down, so it needs a hand label
        for path, mit_class in mit:
            if mit_class in cfg["stairs_none_from"]:
                add(path, "none", "mit", group_class=mit_class)
            elif mit_class == "stairscase":
                hand_labelled(path, "mit_manual")
        # Places365 staircase photos: also only with a hand label
        for path, category in places:
            if category == cfg["places365_stairs"]:
                hand_labelled(path, "places365_manual")
    else:
        # place head: MIT rooms of our classes keep their name, the rooms of place_other_from become "other"
        for path, mit_class in mit:
            if mit_class in cfg["place_classes"]:
                add(path, mit_class, "mit", group_class=mit_class)
            elif mit_class in cfg["place_other_from"]:
                add(path, "other", "mit", group_class=mit_class)
        for path, category in places:                # Places365: extra photos for 5 of the 6 classes
            if category in cfg["places365_to_place"]:
                add(path, cfg["places365_to_place"][category], "places365", group_class="places365/" + category)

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
        # why a picture hash: two files can hold the same picture (saved again, shrunk, mirrored); the hash
        # looks at the picture itself, not at the file
        c["hash"] = int(str(imagehash.phash(img)), 16)
        c["hash_mirror"] = int(str(imagehash.phash(ImageOps.mirror(img))), 16)
        kept.append(c)
        if i % 500 == 0:
            print(f"  opened {i} / {len(cands)}")
    return kept


def resnet_features(cands):
    """ImageNet ResNet-18 features (512 numbers) of every candidate, scaled to length 1 so that a dot
    product is the cosine similarity. Cached by source path in data/processed/dedup_features.npz,
    so a rebuild only computes the new photos."""
    cache = {}
    if FEATURE_CACHE.exists():
        data = np.load(FEATURE_CACHE)
        cache = dict(zip(data["paths"], data["features"]))
    todo = [c for c in cands if rel(c["src"]) not in cache]
    if todo:
        print(f"  ResNet-18 features of {len(todo)} new photos (CPU, about 1 minute per 1500) ...")
        model = feature_extractor()
        with torch.no_grad():
            for i in range(0, len(todo), 32):        # batches of 32, photos opened like everywhere else
                batch = todo[i:i + 32]
                x = torch.stack([EVAL_TRANSFORM(clean_image(c["src"], cfg["long_side_px"])[0]) for c in batch])
                for c, f in zip(batch, model(x).numpy()):
                    cache[rel(c["src"])] = f
        np.savez(FEATURE_CACHE, paths=np.array(list(cache)), features=np.array(list(cache.values())))
    feats = np.array([cache[rel(c["src"])] for c in cands])
    # why length 1: then a simple dot product of two photos is their cosine similarity (1 = the same)
    return feats / np.linalg.norm(feats, axis=1, keepdims=True)


def duplicate_groups(cands, feats=None):
    """Union-find: two photos are in the same group if
       - both come from Mendeley / Roboflow and have the same stem before "_output", or
       - their phashes differ in <= phash_max_distance bits (also comparing with the mirror image), or
       - (only when feats is given) their ResNet-18 features have cosine similarity >= near_copy_min_cosine:
         crops and burst photos of the same scene, which phash does not catch.
    Returns the group number of every candidate."""
    # why groups and not pairs: if A is like B and B is like C, all three must stay together (union-find)
    parent = list(range(len(cands)))

    def find(i):                                     # the group "leader" of photo i
        """Follow the parent links up to the group leader, shortening them on the way so later look-ups are fast."""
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
        # why also the mirror image: some datasets contain flipped copies, and a flipped copy is still the same photo
        near = (np.bitwise_count(h[i + 1:] ^ h[i]) <= t) | (np.bitwise_count(h_mirror[i + 1:] ^ h[i]) <= t)
        for j in np.nonzero(near)[0]:
            join(i, i + 1 + int(j))

    # near-copy: cosine similarity of the features (one photo against all later ones)
    if feats is not None:
        for i in range(len(cands) - 1):
            # why 0.95: crops and burst photos of one scene are this similar, and the hash does not find them
            near = feats[i + 1:] @ feats[i] >= cfg["near_copy_min_cosine"]
            for j in np.nonzero(near)[0]:
                join(i, i + 1 + int(j))
    return [find(i) for i in range(len(cands))]


def keep_one_per_group(head, cands, groups, copies, rejected, dropped):
    """Give every group an id; drop ALL copies if they disagree on the label or if one of them was
    rejected in the review tool; else keep one copy (Mendeley / MIT original first, then the biggest).
    groups = all groups (with near-copies); copies = groups without near-copies (only for the reason text)."""
    # the photos of each group together; copy_group only decides "duplicate" or "near-copy" in the reason text
    members = collections.defaultdict(list)
    for c, g, k in zip(cands, groups, copies):
        c["copy_group"] = k
        members[g].append(c)
    kept = []
    # number the groups in a fixed order (by the smallest path in the group), not in the order photos were read
    ordered = sorted(members.values(), key=lambda group: min(rel(c["src"]) for c in group))
    for n, group in enumerate(ordered, start=1):
        for c in group:
            c["dup_group"] = f"{head}_{n:05d}"
            c["out"] = processed_path(head, c["label"], c["source"], c["src"])   # where it would be saved
        labels = sorted({c["label"] for c in group})  # the labels the copies have
        # the review reasons of the copies a human rejected (rejected.csv uses the processed path, c["out"])
        marked = [rejected[rel(c["out"])] for c in group if rel(c["out"]) in rejected]
        # a label conflict or a rejected copy: the whole group goes
        # why the whole group goes: if two copies have different labels, we cannot know which label is right
        if len(labels) > 1 or marked:
            reason = ("label conflict: copies say " + " vs ".join(labels) if len(labels) > 1
                      else f"rejected in review: {marked[0]}")
            for c in group:
                dropped.append(dict(c, reason=reason))
            continue
        # keep the best copy: Mendeley / MIT first, then the most pixels, then the path (so the choice never changes)
        group.sort(key=lambda c: (SOURCE_RANK.get(c["source"], 2), -c["pixels"], rel(c["src"])))
        kept.append(group[0])
        # the other copies are dropped, the reason names the copy that was kept
        for c in group[1:]:
            what = "duplicate: copy of" if c["copy_group"] == group[0]["copy_group"] else "near-copy: almost the same as"
            dropped.append(dict(c, reason=f"{what} {rel(group[0]['src'])}"))
    return kept


def only_checked(kept, checked, dropped):
    """After the team review: a public photo is used only if a human has seen it (in reviewed.csv), so
    photos that were never checked do not slip in to fill a class up to its cap. QU photos always count."""
    out = []
    for c in kept:
        # why only checked photos: a wrong label teaches the model something wrong,
        # so a person must have seen the photo
        if c["source"] == "qu" or rel(c["out"]) in checked:
            out.append(c)
        else:
            dropped.append(dict(c, reason="not checked by a human"))
    return out


def pick(items, n):
    """n photos in a fixed random order, spread evenly over the MIT classes they came from
    (round robin; for up/down there is just one "class")."""
    by_class = collections.defaultdict(list)
    for c in sorted(items, key=lambda c: random_key(cfg["seed"], rel(c["src"]))):
        by_class[c["group_class"]].append(c)
    queues = [by_class[k] for k in sorted(by_class)]
    chosen = []
    # why in turns: no single MIT class (for example only libraries) may fill a whole class of ours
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
        # why caps: one very big class would teach the model to guess it all the time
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


def build(head, mit, places, manual, rejected, checked):
    """All steps for one head: collect, clean, group the copies, keep one per group, caps, save photos and CSVs."""
    print(f"\n== {head} ==")
    cands, dropped = collect(head, mit, places, manual)
    print(f"  {len(cands)} candidate photos, opening them ...")
    cands = clean_and_hash(cands, dropped)
    # the groups WITH near-copies (ResNet-18 features) decide what is kept; the second call, without features,
    # only tells a true duplicate from a near-copy in the reason text
    groups = duplicate_groups(cands, resnet_features(cands))
    kept = keep_one_per_group(head, cands, groups, duplicate_groups(cands), rejected, dropped)
    assert len({c["out"] for c in kept}) == len(kept), "two photos would get the same file name"
    if cfg["only_checked_photos"]:                  # only photos a human has checked (config/data.yaml)
        kept = only_checked(kept, checked, dropped)

    # the caps per class, then the cleaned copies in data/processed/<head>/<class>/
    selected = apply_caps(head, kept, dropped)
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

    places = places365_images(PLACES_DIR)
    if places:
        categories = collections.Counter(c for _, c in places)
        print(f"Places365 val: {len(places)} photos, used: "
              + ", ".join(f"{k} ({categories[k]})" for k in list(cfg["places365_to_place"]) + [cfg["places365_stairs"]]))
        for name in list(cfg["places365_to_place"]) + [cfg["places365_stairs"]]:
            assert name in categories, f"Places365 has no category '{name}' (check config/data.yaml)"
    else:
        print("Places365: not downloaded (python scripts/1_data/02_places365.py), continuing without it")

    manual = {r["file"]: dict(r, decided_by=r.get("decided_by") or "human_labelled")   # old CSV: typed in 06
              for r in read_csv(MANUAL_LABELS)}
    rejected = suspect_rejections(cfg["count_claude_suggested"])           # suspects Claude / a human judged wrong
    rejected.update({r["path"]: r["reason"] for r in read_csv(REJECTED)})  # marked in 09_review.py / team review
    checked = {r["path"] for r in read_csv(REVIEWED)}                      # photos a human has seen
    who = collections.Counter(r["decided_by"] for r in manual.values())
    print(f"stairs pool labels: {len(manual)} {dict(who)}; rejected photos: {len(rejected)}; "
          f"checked by a human: {len(checked)} (only these: {cfg['only_checked_photos']})")
    for head in HEAD_CLASSES:
        build(head, mit, places, manual, rejected, checked)
    print("\nnext: python scripts/1_data/08_make_splits.py")
