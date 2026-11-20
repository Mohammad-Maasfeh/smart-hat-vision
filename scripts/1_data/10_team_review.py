"""
Data: the team checks EVERY photo of the built data set (AI-assisted labelling, human-verified).
Pack: one zip per class and one with everything, for teammates on other laptops:
  ../SmartHat_extras/photo_packages/review/team_review_<head>_<class>.zip   and   .../review/team_review.zip
  (SmartHat_extras is next to the project folder: the photos stay outside the project)
  inside: <head>/<class>/  with the photos and an EMPTY _wrong subfolder, plus READ_ME.txt
  photo names: <class>__<source>_<id>.jpg   (e.g. down__mendeley_3f2a91c0.jpg)
               id = first 8 characters of md5(processed path), so every photo maps back to
               data/processed/<head>/<class>/ (list: .../review/review_map.csv)
Teammates move photos that do not belong into _wrong, zip the folder back and return it.

Apply (BEFORE the next rebuild: it needs the duplicate groups of the build the team checked):
  every photo in a _wrong folder (returned zip AND data/processed/<head>/<class>/_wrong/)
    -> data/processed/rejected.csv, reason "team review", decided_by team, together with the other
       photos of its duplicate / near-copy group
  every photo the team saw -> data/processed/reviewed.csv (photos a human has checked)
  Claude's labels and suspect verdicts on those photos -> decided_by human_confirmed / human_rejected
  photos whose name does not match their folder (moved to another class, renamed, missing) are listed

Run: python scripts/1_data/10_team_review.py                      make the zips
     python scripts/1_data/10_team_review.py --apply <zip>        read a returned zip, e.g.
                                     ../SmartHat_extras/photo_packages/review/returned/team_review.zip
"""
import sys
import hashlib
import zipfile
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.dataset import (HEAD_CLASSES, PROCESSED, REJECTED, REJECTED_COLUMNS, REVIEWED, MANUAL_LABELS,  # noqa: E402
                         MANUAL_COLUMNS, SUSPECT_REVIEW, SUSPECT_COLUMNS, read_csv, write_csv, processed_path)

REVIEW = ROOT.parent / "SmartHat_extras" / "photo_packages" / "review"   # next to the project: photos, never in git
README = ("Open the class folder with View > Large icons. Move any photo that does not belong into THIS "
          "folder's _wrong. Do not rename or delete anything. Zip the folder back and return it.")
BELONGS = {"up": "stairs going UP in front of the camera (you stand at the bottom)",
           "down": "stairs going DOWN in front of the camera (you stand at the top)",
           "none": "an indoor place with NO stairs in view",
           "corridor": "a corridor or hallway",
           "elevator": "an elevator: its doors, its inside, or an elevator lobby",
           "classroom": "a classroom or lecture room",
           "office": "an office (desks, computers, cubicles)",
           "bathroom": "a bathroom or toilet",
           "other": "another indoor place (library, lobby, indoor pool, lab, waiting room, staircase hall, "
                    "gym, fast-food restaurant), NOT a corridor, elevator, classroom, office or bathroom"}


def review_name(row):
    """down__mendeley_3f2a91c0.jpg: class, source, 8-character id from the processed path."""
    pid = hashlib.md5(row["path"].encode()).hexdigest()[:8]
    return f"{row['label']}__{row['source'].replace('_', '-')}_{pid}.jpg"


def readme(classes):
    """READ_ME.txt: the instruction, then what belongs in each class of this zip."""
    lines = ["Smart Hat: team review", "", README, "", "What belongs in the class folder:"]
    lines += [f"  {head} / {label}: {BELONGS[label]}" for head, label in classes]
    lines += ["", "Also move to _wrong: photos with a recognisable face, and photos too bad to tell",
              "(very blurry, a drawing, text written over the photo)."]
    return "\r\n".join(lines) + "\r\n"                # Windows line ends, for Notepad


def pack(zip_path, classes, rows):
    """One zip: READ_ME.txt + <head>/<class>/ (photos, empty _wrong) for every class given.
    Photos are stored, not compressed (JPEG does not get smaller)."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("READ_ME.txt", readme(classes))
        for head, label in classes:
            z.writestr(f"{head}/{label}/_wrong/", "")  # the empty _wrong folder
            for r in rows[(head, label)]:
                z.write(ROOT / r["path"], f"{head}/{label}/{review_name(r)}")


def returned_photos(zip_path):
    """(photo name, head, class, in _wrong?) of every photo in a returned zip. Only the last folders
    count (<head>/<class>/ or <head>/<class>/_wrong/): teammates may zip it back inside another folder."""
    photos = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.lower().endswith(".jpg"):
                parts = name.split("/")
                wrong = parts[-2] == "_wrong"
                head, label = parts[-4:-2] if wrong else parts[-3:-1]
                photos.append((parts[-1], head, label, wrong))
    return photos


def group_members(head, paths):
    """The other photos of the duplicate / near-copy groups of the given photos (processed paths),
    from the CSV files of the build the team checked."""
    groups = {r["dup_group"] for r in read_csv(PROCESSED / f"{head}_selected.csv") if r["path"] in paths}
    return [dict(r, path=processed_path(head, r["label"], r["source"], ROOT / r["src"]).relative_to(ROOT).as_posix())
            for r in read_csv(PROCESSED / f"{head}_dropped.csv")
            if r["dup_group"] in groups and r["reason"].startswith(("duplicate:", "near-copy:"))]


def apply(zip_path):
    """Read the team's _wrong folders; update rejected.csv, reviewed.csv and the decided_by columns."""
    by_name = {m["review_name"]: m for m in read_csv(REVIEW / "review_map.csv")}
    seen, wrong, problems = {}, {}, []

    # 1. the returned zip: map every photo name back to its processed path
    for name, head, label, in_wrong in returned_photos(zip_path):
        folder = f"{head}/{label}" + ("/_wrong" if in_wrong else "")
        m = by_name.get(name)
        if m is None:
            problems.append(f"{folder}/{name}: not one of our photo names (renamed?), ignored")
            continue
        if (m["head"], m["label"]) != (head, label):
            problems.append(f"{folder}/{name}: belongs to {m['head']}/{m['label']}")
        seen[m["path"]] = m
        if in_wrong:
            wrong[m["path"]] = m

    # 2. the _wrong folders on this laptop (they hold processed names, not review names)
    for head, labels in HEAD_CLASSES.items():
        for label in labels:
            for p in sorted((PROCESSED / head / label / "_wrong").glob("*.jpg")):
                path = f"data/processed/{head}/{label}/{p.name}"
                seen[path] = wrong[path] = {"path": path, "head": head, "label": label}
    problems += [f"{m['head']}/{m['label']}/{m['review_name']}: missing in the returned zip"
                 for m in by_name.values() if m["path"] not in seen]

    # 3. rejected.csv: the photos in _wrong and the other photos of their groups, with the class they came from
    rejected = {r["path"]: r for r in read_csv(REJECTED)}
    copies = 0
    for head in HEAD_CLASSES:
        photos = [m for m in wrong.values() if m["head"] == head]
        for r in photos + group_members(head, {m["path"] for m in photos}):
            copies += r["path"] not in wrong
            rejected[r["path"]] = {"path": r["path"], "head": head, "label": r["label"],
                                   "reason": "team review", "decided_by": "team"}
    write_csv(REJECTED, sorted(rejected.values(), key=lambda r: r["path"]), REJECTED_COLUMNS)

    # 4. reviewed.csv: every photo the team saw (kept or not)
    reviewed = {r["path"] for r in read_csv(REVIEWED)} | set(seen)
    write_csv(REVIEWED, [{"path": p} for p in sorted(reviewed)], ["path"])

    # 5. who decided: Claude's stairs pool labels and suspect verdicts on the photos the team saw
    # (stairs head only: MIT "stairscase" photos are also in place / other, where they have another label)
    src_to_path = {r["src"]: r["path"] for r in read_csv(PROCESSED / "stairs_selected.csv")}
    manual = read_csv(MANUAL_LABELS)
    for r in manual:
        path = src_to_path.get(r["file"])
        if path in seen:
            r["decided_by"] = "human_rejected" if path in wrong else "human_confirmed"
    write_csv(MANUAL_LABELS, manual, MANUAL_COLUMNS)
    suspects = read_csv(SUSPECT_REVIEW)
    for r in suspects:
        if r["path"] in seen:                        # kept by the team = "the label is right"
            agree = (r["path"] not in wrong) == (r["claude_says"] == "right")
            r["decided_by"] = "human_confirmed" if agree else "human_rejected"
    write_csv(SUSPECT_REVIEW, suspects, SUSPECT_COLUMNS)

    # 6. summary
    count = collections.Counter((m["head"], m["label"], m["path"] in wrong) for m in seen.values())
    print(f"{'class':18s} {'kept':>5s} {'_wrong':>6s}")
    for head, labels in HEAD_CLASSES.items():
        for label in labels:
            print(f"{head + '/' + label:18s} {count[head, label, False]:5d} {count[head, label, True]:6d}")
    print(f"{len(seen)} photos checked by the team, {len(wrong)} in _wrong, plus {copies} other photos of "
          f"their duplicate groups -> data/processed/rejected.csv ({len(rejected)} rows)")
    print(f"Claude's pool labels: {dict(collections.Counter(r['decided_by'] for r in manual))}")
    print(f"suspect verdicts:     {dict(collections.Counter(r['decided_by'] for r in suspects))}")
    print(f"name does not match its folder: {len(problems)}")
    for line in problems:
        print("  " + line)


if __name__ == "__main__":
    # --apply <zip>: read a returned zip and stop (the word after --apply is the zip's path)
    if "--apply" in sys.argv:
        apply(Path(sys.argv[sys.argv.index("--apply") + 1]))
        sys.exit()

    # every selected photo, per class (the same photos as in data/processed/<head>/<class>/)
    rows, mapping = {}, []
    for head, labels in HEAD_CLASSES.items():
        selected = read_csv(PROCESSED / f"{head}_selected.csv")
        for label in labels:
            rows[(head, label)] = [r for r in selected if r["label"] == label]
            for r in rows[(head, label)]:
                assert (ROOT / r["path"]).exists(), f"missing {r['path']}: rebuild with 07_build_dataset.py"
                # review name -> processed path: --apply uses this list to find each returned photo again
                mapping.append({"review_name": review_name(r), "head": head, "label": label, "path": r["path"]})
    # two photos with the same 8-character id would be mixed up when the zip comes back
    assert len({m["review_name"] for m in mapping}) == len(mapping), "two photos got the same review name"

    # the map, one zip per class, and one zip with every class
    REVIEW.mkdir(parents=True, exist_ok=True)
    write_csv(REVIEW / "review_map.csv", mapping, ["review_name", "head", "label", "path"])
    classes = list(rows)                            # (head, class) pairs
    for head, label in classes:
        pack(REVIEW / f"team_review_{head}_{label}.zip", [(head, label)], rows)
    pack(REVIEW / "team_review.zip", classes, rows)
    for z in sorted(REVIEW.glob("*.zip")):          # list every zip with its size in MB
        print(f"{z.name:38s} {z.stat().st_size / 1e6:6.1f} MB")
