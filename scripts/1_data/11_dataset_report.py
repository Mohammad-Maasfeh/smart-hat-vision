"""
Data: write results/dataset_report.md and the sample grids results/samples_stairs.jpg and
results/samples_place.jpg (8 photos per class, to spot label mistakes).
Leakage check below the near-copy rule: every train / val photo with a test photo closer than
near_pair_check_cosine -> results/near_pairs.csv, the 20 closest pairs -> results/near_pairs.jpg.
Run after 07_build_dataset.py and 08_make_splits.py.

Run: python scripts/1_data/11_dataset_report.py
"""
import sys
import datetime
import collections
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import (HEAD_CLASSES, PROCESSED, MANUAL_LABELS, SUSPECT_REVIEW, REJECTED, REVIEWED, read_csv,  # noqa: E402
                         write_csv, name_stem, random_key)
from src.models.features import cached_features     # noqa: E402

cfg = load_config("data")
RESULTS = ROOT / "results"
near_pairs = []                                      # (train / val photo, test photo) pairs of both heads


def table(header, rows):
    """Markdown table lines."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]


def sample_grid(head, manifest):
    """One row per class: the class name, then 8 random photos of that class (never the QU "final" photos)."""
    thumb_w, thumb_h, name_w = 160, 120, 130
    rows = []
    for label in HEAD_CLASSES[head]:
        paths = sorted((r["path"] for r in manifest if r["label"] == label and r["split"] != "final"),
                       key=lambda p: random_key(cfg["seed"], p))[:8]
        row = np.full((thumb_h, name_w + 8 * thumb_w, 3), 255, np.uint8)
        cv2.putText(row, label, (8, thumb_h // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
        for k, p in enumerate(paths):
            img = cv2.imread(str(ROOT / p))
            scale = min((thumb_w - 4) / img.shape[1], (thumb_h - 4) / img.shape[0])
            img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
            x = name_w + k * thumb_w + (thumb_w - img.shape[1]) // 2
            y = (thumb_h - img.shape[0]) // 2
            row[y:y + img.shape[0], x:x + img.shape[1]] = img
        rows.append(row)
    cv2.imwrite(str(RESULTS / f"samples_{head}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def pair_grid(pairs, path, thumb_w=160, thumb_h=120):
    """4 pairs per row: train / val photo and test photo side by side, cosine and labels below."""
    text_h, cols, pair_w = 34, 4, 2 * thumb_w + 12
    rows = max(1, (len(pairs) + cols - 1) // cols)
    canvas = np.full((rows * (thumb_h + text_h), cols * pair_w, 3), 255, np.uint8)
    for k, p in enumerate(pairs):
        x0, y0 = k % cols * pair_w, k // cols * (thumb_h + text_h)
        for n, photo in enumerate((p["train_val"], p["test"])):
            img = cv2.imread(str(ROOT / photo))
            scale = min((thumb_w - 4) / img.shape[1], (thumb_h - 4) / img.shape[0])
            img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
            x = x0 + n * thumb_w + (thumb_w - img.shape[1]) // 2
            canvas[y0:y0 + img.shape[0], x:x + img.shape[1]] = img
        lines = [f"{k + 1}. {p['head']}  cosine {p['cosine']:.3f}",
                 f"{p['split']} {p['label']} | test {p['test_label']}"]
        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (x0 + 4, y0 + thumb_h + 13 + 14 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def head_section(head):
    """The report part of one head (markdown lines): counts, dropped photos, copies, leak checks, class weights."""
    # the split list (08_make_splits.py) and the list of dropped photos (07_build_dataset.py) of this head
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    dropped = read_csv(PROCESSED / f"{head}_dropped.csv")
    classes = HEAD_CLASSES[head]
    out = [f"## {head.capitalize()} head ({len(manifest)} photos)", ""]

    # photos per class and split (public and QU apart)
    n = collections.Counter((r["label"], r["split"], r["source"] == "qu") for r in manifest)
    rows = [[c, n[(c, "train", False)], n[(c, "val", False)], n[(c, "test", False)],
             n[(c, "train", False)] + n[(c, "val", False)] + n[(c, "test", False)],
             n[(c, "train", True)], n[(c, "test", True)], n[(c, "final", True)]] for c in classes]
    rows.append(["**total**"] + [sum(r[k] for r in rows) for k in range(1, 8)])   # sum of every number column
    out += ["### Photos per class and split", "",
            "QU final = the final test set from new places (05_frames_from_video.py): counted here, never shown or "
            "scored before the end.", ""]
    out += table(["class", "train", "val", "test", "public total", "QU train", "QU test", "QU final"], rows) + [""]

    # photos per class and source
    sources = sorted({r["source"] for r in manifest})
    n = collections.Counter((r["label"], r["source"]) for r in manifest)
    rows = [[c] + [n[(c, s)] for s in sources] + [sum(n[(c, s)] for s in sources)] for c in classes]
    out += ["### Photos per class and source", ""] + table(["class"] + sources + ["total"], rows) + [""]

    # everything dropped, by reason and class
    reason_of = lambda d: d["reason"].split(":")[0]       # noqa: E731  ("duplicate: copy of x" -> "duplicate")
    n = collections.Counter((reason_of(d), d["label"] or "-") for d in dropped)
    labels = classes + (["-"] if any(not d["label"] for d in dropped) else [])   # "-" column only when needed
    reasons = sorted({reason_of(d) for d in dropped})
    rows = [[r] + [n[(r, c)] for c in labels] + [sum(n[(r, c)] for c in labels)] for r in reasons]
    out += ["### Dropped, and why", "",
            "\"-\" = no usable class yet. Full list: `data/processed/" + head + "_dropped.csv`.", ""]
    out += table(["reason"] + labels + ["total"], rows) + [""]

    # duplicates and near-copies
    dups = [d for d in dropped if d["reason"].startswith(("duplicate", "near-copy"))]
    copies = [d for d in dups if d["reason"].startswith("duplicate")]
    # the duplicates found by the file name: same "<stem>_output" as the copy that was kept ("copy of <path>")
    by_name = sum(1 for d in copies if name_stem(Path(d["src"]).name) is not None and
                  name_stem(Path(d["src"]).name) == name_stem(Path(d["reason"].split("copy of ")[1]).name))
    # leak check: all photos of one dup_group must be in the same split
    splits_of_group = collections.defaultdict(set)
    for r in manifest:
        splits_of_group[r["dup_group"]].add(r["split"])
    leak_free = all(len(s) == 1 for s in splits_of_group.values())

    # check on the built data set (all splits): the most similar pair of photos in two different splits
    feats = cached_features(head, [r["path"] for r in manifest])
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)   # length 1: a dot product is the cosine
    split = np.array([r["split"] for r in manifest])
    # each photo against the later photos of another split (each pair once); the highest cosine of all
    worst = max(float((feats[i + 1:] @ feats[i])[split[i + 1:] != split[i]].max(initial=0))
                for i in range(len(manifest) - 1))

    # below the rule: every (train / val photo, test photo) pair closer than near_pair_check_cosine (the QU
    # "final" photos are left out: nobody looks at them before the end)
    test = np.nonzero(split == "test")[0]           # row numbers of the test photos
    pairs = []
    for i in np.nonzero((split == "train") | (split == "val"))[0]:
        sims = feats[test] @ feats[i]               # cosine of this train / val photo with every test photo
        for j in np.nonzero(sims > cfg["near_pair_check_cosine"])[0]:
            t = manifest[test[j]]
            pairs.append({"head": head, "cosine": round(float(sims[j]), 3), "train_val": manifest[i]["path"],
                          "split": manifest[i]["split"], "label": manifest[i]["label"], "test": t["path"],
                          "test_label": t["label"]})
    near_pairs.extend(pairs)                        # kept for near_pairs.csv / .jpg, written at the end
    # the report text of the copy and leak checks
    out += ["### Duplicates and near-copies", "",
            f"- {len({d['dup_group'] for d in dups})} groups with 2 or more copies; "
            f"{len(dups)} extra copies dropped, one copy per group kept (Mendeley / MIT original first).",
            f"- matched by file-name stem (\"<stem>_output\"): {by_name}; by picture only "
            f"(phash distance <= {cfg['phash_max_distance']}, also mirrored copies): {len(copies) - by_name}; "
            f"near-copies (crops, burst photos: ResNet-18 cosine >= {cfg['near_copy_min_cosine']}): "
            f"{len(dups) - len(copies)}.",
            f"- every dup_group is in ONE split only: {'PASS' if leak_free else 'FAIL'}.",
            f"- most similar pair of photos in two different splits: cosine {worst:.3f} "
            f"({'PASS' if worst < cfg['near_copy_min_cosine'] else 'FAIL'}, must be under "
            f"{cfg['near_copy_min_cosine']}).",
            f"- check below the rule: {len({p['train_val'] for p in pairs})} train / val photos have a test photo "
            f"with cosine over {cfg['near_pair_check_cosine']} ({len(pairs)} pairs, "
            f"{len({p['test'] for p in pairs})} test photos, {sum(p['label'] == p['test_label'] for p in pairs)} "
            f"pairs with the same label). List: `near_pairs.csv`; the 20 closest pairs of both heads: "
            f"`near_pairs.jpg`.", ""]

    # label conflicts, rejected, too small / unreadable: full lists
    conflicts = collections.defaultdict(list)       # the copies of each conflict, listed together
    for d in dropped:
        if d["reason"].startswith("label conflict"):
            conflicts[d["dup_group"]].append(d)
    out += ["### Label conflicts (all copies dropped)", ""]
    out += [f"- {g}: " + "; ".join(f"`{d['src']}` = {d['label']}" for d in ds) for g, ds in sorted(conflicts.items())] or ["- none"]
    rejected = [d for d in dropped if d["reason"].startswith("rejected in review")]
    out += ["", f"### Rejected in the review ({len(rejected)})", ""]
    out += [f"- {d['label']}: `{d['src']}` ({d['reason'].split(': ', 1)[1]})" for d in rejected] or ["- none"]
    bad = [d for d in dropped if reason_of(d) in ("too small", "unreadable")]
    out += ["", "### Too small or unreadable", ""]
    out += [f"- {d['label']}: `{d['src']}` ({d['reason']})" for d in bad] or ["- none"]

    # class weights for the training: weight = all train photos / (number of classes x photos of the class)
    train = collections.Counter(r["label"] for r in manifest if r["split"] == "train")
    total = sum(train.values())
    rows = [[c, train[c], f"{total / (len(classes) * train[c]):.2f}" if train[c] else "-"] for c in classes]
    out += ["", "### Class weights for the training (from the train split)", ""]
    out += table(["class", "train photos", "weight"], rows) + [""]

    sample_grid(head, manifest)                     # results/samples_<head>.jpg, shown in the report
    out += ["### Sample grid (8 random photos per class)", "", f"![{head} samples](samples_{head}.jpg)", ""]
    return out


if __name__ == "__main__":
    # who decided what: stairs pool labels (an old row without decided_by was typed by a human in 06),
    # Claude's verdicts on the suspects, and the rejected photos
    hand = collections.Counter(f"{r['label']} {r.get('decided_by') or 'human_labelled'}" for r in read_csv(MANUAL_LABELS))
    checked = collections.Counter(f"{r['claude_says']} {r['decided_by']}" for r in read_csv(SUSPECT_REVIEW))
    rejected = collections.Counter(f"{r['reason']} ({r.get('decided_by') or '-'})" for r in read_csv(REJECTED))
    # the top of the report: the cleaning rules with the numbers from config/data.yaml, then the human checks
    lines = ["# Dataset report", "",
             f"Date: {datetime.date.today()}. Built with `scripts/1_data/07_build_dataset.py` and "
             f"`scripts/1_data/08_make_splits.py`; settings in `config/data.yaml`.", "",
             "Rules: every photo EXIF-rotated, made 3-channel RGB, shrunk to a long side of "
             f"{cfg['long_side_px']} px (never enlarged), saved as JPEG quality {cfg['jpeg_quality']}; "
             f"photos with a short side under {cfg['min_short_side_px']} px dropped. Caps: stairs "
             f"{cfg['cap_stairs']} per class (\"none\" = size of the larger of up/down), place {cfg['cap_place']} "
             f"per class. Public split {100 - round(100 * cfg['public_test_fraction'])} / "
             f"{round(100 * cfg['public_test_fraction'])} train/test (stratified, seed {cfg['seed']}, grouped by "
             f"dup_group), then {round(100 * cfg['val_fraction_of_train'])} % of train -> val. QU photos split by place.",
             "",
             "AI-assisted labelling, human-verified: Claude suggested the stairs pool labels and a verdict on "
             "the step-3 suspects; the team then checked every photo of the class folders "
             "(`scripts/1_data/10_team_review.py`). Only labels a human typed or confirmed are used"
             + (", and only photos a human has checked." if cfg["only_checked_photos"] else "."), "",
             f"- photos checked by a human (`data/processed/reviewed.csv`): {len(read_csv(REVIEWED))}",
             f"- rejected photos (`data/processed/rejected.csv`), reason and who decided: "
             f"{dict(sorted(rejected.items())) if rejected else 'none yet'}",
             f"- stairs pool labels (`data/raw/stairs_manual_labels.csv`), label and who decided: "
             f"{dict(sorted(hand.items())) if hand else 'none yet'}",
             f"- suspects (`data/processed/suspect_review.csv`), Claude's verdict and who decided: "
             f"{dict(sorted(checked.items())) if checked else 'none yet'}", ""]
    # one section per head (this also fills near_pairs and draws the sample grids)
    for head in HEAD_CLASSES:
        lines += head_section(head)
    (RESULTS / "dataset_report.md").write_text("\n".join(lines), encoding="utf-8")

    # near pairs of both heads, closest first
    near_pairs.sort(key=lambda p: -p["cosine"])
    write_csv(RESULTS / "near_pairs.csv", near_pairs,
              ["head", "cosine", "split", "label", "train_val", "test_label", "test"])
    pair_grid(near_pairs[:20], RESULTS / "near_pairs.jpg")   # the 20 closest pairs, to look at by eye
    print(f"wrote results/dataset_report.md, results/samples_stairs.jpg, results/samples_place.jpg, "
          f"results/near_pairs.csv ({len(near_pairs)} pairs), results/near_pairs.jpg")
