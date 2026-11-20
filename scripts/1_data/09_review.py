"""
Data: human review of the photos in the manifests: both heads, class by class, 24 photos per page.

Click a photo to mark it WRONG (click again to undo). The reason is the one chosen with keys 1-4:
    1 = wrong label   2 = bad photo (blurry, dark, not a real photo)   3 = recognisable face   4 = other
Keys:   n or SPACE = next page    b = previous page    c = next class    q = save and quit
Marked photos go to data/processed/rejected.csv (path,head,label,reason,decided_by) and are left out of the
manifest the next time you run 07_build_dataset.py and 08_make_splits.py.
Pages you have seen are remembered (data/processed/reviewed.csv): after a rebuild only the NEW photos
are shown. To undo a rejection after a rebuild, delete its line in rejected.csv.

Run: python scripts/1_data/09_review.py                          all classes of both heads
     python scripts/1_data/09_review.py --head place --class office   start at one class
     python scripts/1_data/09_review.py --all                    show photos already reviewed too
     python scripts/1_data/09_review.py --suspects               only the suspects of 17_evaluate.py
                                    (results/<head>_suspects.csv), worst first, with what the model says
"""
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.dataset import HEAD_CLASSES, PROCESSED, REJECTED, REJECTED_COLUMNS, REVIEWED, read_csv, write_csv  # noqa: E402

WINDOW = "review (click = wrong)"
COLS, ROWS, CELL_W, CELL_H, TOP = 6, 4, 220, 165, 60   # 24 photos per page; window 1320 x 720
REASONS = {ord("1"): "wrong label", ord("2"): "bad photo", ord("3"): "face", ord("4"): "other"}

marks = {r["path"]: r for r in read_csv(REJECTED)}      # path -> {path, head, label, reason, decided_by}
reviewed = {r["path"] for r in read_csv(REVIEWED)}
captions = {}                                           # --suspects: text on each photo (path -> text)
ui = {"page": [], "head": "", "label": "", "reason": "wrong label", "changed": True}


def save():
    write_csv(REJECTED, sorted(marks.values(), key=lambda r: r["path"]), REJECTED_COLUMNS)
    write_csv(REVIEWED, [{"path": p} for p in sorted(reviewed)], ["path"])


def arg(name, default=None):
    """Value after --name on the command line, e.g. --head place."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def suspects(head, label):
    """--suspects: the photos of one class in results/<head>_suspects.csv, worst first (lowest
    probability the fine-tuned model gives to their own label). Photos gone after a rebuild are skipped."""
    rows = [r for r in read_csv(ROOT / "results" / f"{head}_suspects.csv") if r["label"] == label]
    rows.sort(key=lambda r: float(r["p_label"]))
    for r in rows:
        captions[r["path"]] = f"p={float(r['p_label']):.2f}  model: {r['model_says']}"
    gone = [r["path"] for r in rows if not (ROOT / r["path"]).exists()]
    if gone:
        print(f"{head} / {label}: {len(gone)} suspects no longer in data/processed, skipped")
    return [r["path"] for r in rows if r["path"] not in gone]


def classes_to_review():
    """(head, label, photo paths) for every class, starting at --head / --class if given."""
    todo = []
    for head, labels in HEAD_CLASSES.items():
        if "--suspects" in sys.argv:
            todo += [(head, label, suspects(head, label)) for label in labels]
            continue
        manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
        for label in labels:
            paths = sorted(r["path"] for r in manifest if r["label"] == label)
            if "--all" not in sys.argv:
                paths = [p for p in paths if p not in reviewed]
            todo.append((head, label, paths))
    start = next((k for k, (h, lab, _) in enumerate(todo)
                  if h == arg("--head", h) and lab == arg("--class", lab)), 0)
    return todo[start:]


def on_mouse(event, x, y, flags, param):
    """Left click on a photo: mark it wrong with the current reason, or undo the mark."""
    if event != cv2.EVENT_LBUTTONDOWN or y < TOP:
        return
    k = (y - TOP) // CELL_H * COLS + x // CELL_W
    if k < len(ui["page"]):
        path = ui["page"][k]
        if path in marks:
            del marks[path]
        else:
            marks[path] = {"path": path, "head": ui["head"], "label": ui["label"], "reason": ui["reason"],
                           "decided_by": "team"}
        ui["changed"] = True


def draw(page_no, n_pages, n_photos):
    """The page: a header with the help text, then 6 x 4 photos; marked ones get a red frame."""
    canvas = np.full((TOP + ROWS * CELL_H, COLS * CELL_W, 3), 40, np.uint8)
    cv2.putText(canvas, f"{ui['head']} / {ui['label'].upper()}   page {page_no + 1}/{n_pages}   ({n_photos} photos)"
                f"   reason now: {ui['reason']}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(canvas, "click = wrong   1 wrong label  2 bad photo  3 face  4 other   n/SPACE next  b back"
                "  c next class  q quit", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    for k, path in enumerate(ui["page"]):
        x, y = k % COLS * CELL_W, TOP + k // COLS * CELL_H
        img = cv2.imread(str(ROOT / path))
        scale = min((CELL_W - 6) / img.shape[1], (CELL_H - 6) / img.shape[0])   # fit, no stretching
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        ox, oy = x + (CELL_W - img.shape[1]) // 2, y + (CELL_H - img.shape[0]) // 2
        canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        if path in captions:                          # --suspects: what the model thinks, on top
            cv2.rectangle(canvas, (x + 2, y + 2), (x + CELL_W - 3, y + 22), (0, 0, 0), -1)
            cv2.putText(canvas, captions[path], (x + 6, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if path in marks:
            cv2.rectangle(canvas, (x + 2, y + 2), (x + CELL_W - 3, y + CELL_H - 3), (0, 0, 255), 5)
            cv2.rectangle(canvas, (x + 2, y + CELL_H - 26), (x + CELL_W - 3, y + CELL_H - 3), (0, 0, 255), -1)
            cv2.putText(canvas, "WRONG: " + marks[path]["reason"], (x + 8, y + CELL_H - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return canvas


def wait_key():
    """Wait for a key, redrawing after clicks. Closing the window counts as q."""
    while True:
        if ui["changed"]:
            return -1                                 # redraw needed
        key = cv2.waitKey(50)
        if key != -1:
            return key & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")


cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)          # window = image size, so clicks map 1:1
cv2.setMouseCallback(WINDOW, on_mouse)
quit_now = False
for head, label, paths in classes_to_review():
    if quit_now:
        break
    if not paths:
        print(f"{head} / {label}: nothing new to review")
        continue
    pages = [paths[i:i + COLS * ROWS] for i in range(0, len(paths), COLS * ROWS)]
    ui["head"], ui["label"] = head, label
    p = 0
    while p < len(pages):
        ui["page"], ui["changed"] = pages[p], False
        cv2.imshow(WINDOW, draw(p, len(pages), len(paths)))
        key = wait_key()
        if key == -1:                                 # a click: show the page again
            continue
        if key in REASONS:
            ui["reason"] = REASONS[key]
            continue
        reviewed.update(pages[p])                     # this page has been seen
        if key in (ord("n"), ord(" ")):
            p += 1
        elif key == ord("b"):
            p = max(0, p - 1)
        elif key == ord("c"):
            break
        elif key == ord("q"):
            quit_now = True
            break
        save()
    save()
cv2.destroyAllWindows()
save()
print(f"{len(marks)} photos marked wrong -> data/processed/rejected.csv")
print("Next: python scripts/1_data/07_build_dataset.py  then  python scripts/1_data/08_make_splits.py")
