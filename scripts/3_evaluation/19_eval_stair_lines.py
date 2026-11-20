"""
From scratch: the classic stair-line detector (src/scratch/stair_lines.py, no deep learning) against the THREE trained
stairs models (ResNet-18 SVM, fine-tuned ResNet-18, DINOv2 SVM = the live app's model since 2026-11-17), all
merged to 2 classes (up + down -> stairs, none), on the
SAME photos: the public test split of data/processed/stairs_manifest.csv, and the QU test photos separately
when there are any.
  -> results/stair_lines.json, results/stair_lines_confusion.png, and the section between the
     "stair_lines" markers in results/from_scratch.md: date, which model files, which split, the numbers
Re-runnable: run it again after every retrain (after 17_evaluate.py); it always takes the current
models/stairs_svm.joblib, models/stairs_svm_dinov2.joblib, models/stairs_resnet18.pt and manifest, and writes
which ones it used.
The detector settings (stair_lines in config/app.yaml) were chosen on the VAL split, never on test:
  python scripts/3_evaluation/19_eval_stair_lines.py --split val      (prints the table, writes nothing)

Run: python scripts/3_evaluation/19_eval_stair_lines.py
"""
import sys
import json
import time
import datetime
import argparse
from pathlib import Path
import numpy as np
import joblib
import torch
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id  # noqa: E402
from src.models.features import EVAL_TRANSFORM, load_finetuned, open_photo  # noqa: E402
from src.models.heads import chosen_model, svm_file  # noqa: E402
from src.models.train import SILENT, SVM_FEATURES, spoken, svm_probs  # noqa: E402
from src.scratch.stair_lines import detect_stairs  # noqa: E402

RESULTS = ROOT / "results"
CLASSES = ["stairs", "none"]
MARK_START = "<!-- stair_lines: start (written by scripts/3_evaluation/19_eval_stair_lines.py, do not edit by hand) -->"
MARK_END = "<!-- stair_lines: end -->"


def merge(label):
    """up / down -> stairs; none stays none"""
    return "none" if label == "none" else "stairs"


def scores(rows, pred):
    """Accuracy, stairs precision / recall, none recall, how many up and how many down photos were found
    as stairs, and the 2 x 2 confusion matrix (rows = true stairs / none, columns = predicted)."""
    true = np.array([merge(r["label"]) for r in rows])
    pred = np.array(pred)
    up, down = np.array([r["label"] == "up" for r in rows]), np.array([r["label"] == "down" for r in rows])
    said_stairs = pred == "stairs"
    return {"photos": len(rows), "accuracy": round(float((true == pred).mean()), 4),
            "stairs_recall": round(float(said_stairs[true == "stairs"].mean()), 4),
            "stairs_precision": round(float((true[said_stairs] == "stairs").mean()), 4) if said_stairs.any() else 0.0,
            "none_recall": round(float((pred[true == "none"] == "none").mean()), 4),
            "up_found": f"{int(said_stairs[up].sum())} / {int(up.sum())}",
            "down_found": f"{int(said_stairs[down].sum())} / {int(down.sum())}",
            "confusion": [[int(((true == t) & (pred == p)).sum()) for p in CLASSES] for t in CLASSES]}


def table(results, set_name):
    """Markdown table of the detector and the models on one photo set."""
    lines = [f"| model, {set_name} ({next(iter(results.values()))['photos']} photos) | accuracy | stairs recall | "
             "stairs precision | none recall | up found | down found |", "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['accuracy']:.3f} | {r['stairs_recall']:.3f} | {r['stairs_precision']:.3f} | "
                     f"{r['none_recall']:.3f} | {r['up_found']} | {r['down_found']} |")
    return lines


def confusion_figure(all_results):
    """One 2 x 2 confusion matrix per photo set (rows) and model (columns), numbers in the cells."""
    panels = [(s, m, r) for s, res in all_results.items() for m, r in res.items()]
    n_models = len(next(iter(all_results.values())))
    fig, axes = plt.subplots(len(all_results), n_models, figsize=(3.8 * n_models, 3.4 * len(all_results)),
                             squeeze=False)
    for ax, (set_name, model_name, r) in zip(axes.ravel(), panels):
        cm = np.array(r["confusion"])
        ax.imshow(cm, cmap="Blues")
        middle = (cm.max() + cm.min()) / 2            # colours go from the smallest to the largest cell
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > middle else "black")
        ax.set_xticks(range(2), CLASSES)
        ax.set_yticks(range(2), CLASSES)
        short = model_name.split(",")[0]            # "DINOv2 SVM, up + down merged" -> "DINOv2 SVM"
        ax.set(xlabel="predicted", ylabel="true", title=f"{short}\n{set_name}, accuracy {r['accuracy']:.3f}")
    fig.tight_layout()
    fig.savefig(RESULTS / "stair_lines_confusion.png", dpi=100)


def model_file(path):
    """`models/x` (trained <date of the file>)"""
    t = datetime.datetime.fromtimestamp(path.stat().st_mtime)
    return f"`{path.relative_to(ROOT).as_posix()}` (trained {t:%Y-%m-%d %H:%M})"


def write_section(text):
    """Replace the part between the two markers in results/from_scratch.md (add it at the end if missing)."""
    path = RESULTS / "from_scratch.md"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    section = f"{MARK_START}\n{text}\n{MARK_END}"
    if MARK_START in old and MARK_END in old:
        new = old.split(MARK_START)[0] + section + old.split(MARK_END, 1)[1]
    else:
        new = old.rstrip() + "\n\n" + section + "\n"
    path.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "val"], default="test",
                        help="val = for choosing the detector settings: prints only, writes nothing")
    split = parser.parse_args().split
    settings = load_config("app")["stair_lines"]
    classes = HEAD_CLASSES["stairs"]

    # the photos: one split of the stairs manifest, public and QU apart
    manifest = read_csv(PROCESSED / "stairs_manifest.csv")
    sets = {f"public {split}": [i for i, r in enumerate(manifest) if r["split"] == split and r["source"] != "qu"],
            f"QU {split}": [i for i, r in enumerate(manifest) if r["split"] == split and r["source"] == "qu"]}
    sets = {name: idx for name, idx in sets.items() if idx}            # no QU photos yet -> skipped
    every = [i for idx in sets.values() for i in idx]

    # 1. the stair-line detector on every photo (and its time per photo)
    print(f"stair-line detector on {len(every)} photos ...")
    detector, t0 = {}, time.perf_counter()
    for i in every:
        detector[i] = detect_stairs(np.array(open_photo(manifest[i]["path"])), settings)[0]
    ms_per_photo = (time.perf_counter() - t0) * 1000 / len(every)

    # 2. the trained models, merged to stairs / none
    files, probs = {}, {}
    for model in load_config("train")["svm_models"]:
        files[model] = svm_file("stairs", model)
        feats = SVM_FEATURES[model]("stairs", [r["path"] for r in manifest])
        probs[model] = svm_probs(joblib.load(files[model])["model"], feats[every], classes)
    files["fine-tuned"] = ROOT / "models" / "stairs_resnet18.pt"
    net = load_finetuned("stairs", len(classes))
    with torch.no_grad():
        out = [torch.softmax(net(torch.stack([EVAL_TRANSFORM(open_photo(manifest[i]["path"]))
                                              for i in every[k:k + 32]])), 1) for k in range(0, len(every), 32)]
    probs["fine-tuned"] = torch.cat(out).numpy()

    # 3. scores per photo set (the same photos for all); also the kept model as the voice of the app speaks
    #    (only when sure, speak_min_prob in config/app.yaml; silent = "none")
    names = {"stair-line detector (from scratch)": detector}
    for model in ("ResNet-18 SVM", "fine-tuned", "DINOv2 SVM"):
        label = "fine-tuned ResNet-18" if model == "fine-tuned" else model
        names[f"{label}, up + down merged"] = dict(zip(every, np.array(classes)[probs[model].argmax(1)]))
    kept = chosen_model("stairs")[0]
    voice = spoken(probs[kept], classes, load_config("app")["speak_min_prob"])
    voice[voice == SILENT] = "none"
    names[f"{kept}, as the voice speaks (silent = none), up + down merged"] = dict(zip(every, voice))
    results = {s: {name: scores([manifest[i] for i in idx], [merge(p[i]) for i in idx]) for name, p in names.items()}
               for s, idx in sets.items()}
    for s in results:
        print("\n".join(table(results[s], s)))
    print(f"detector: {ms_per_photo:.0f} ms per photo on the CPU")
    if split == "val":
        print("--split val: nothing written")
        sys.exit()

    # 4. what was used, the numbers, the figure, the section in from_scratch.md
    metrics = RESULTS / "stairs_metrics.json"
    kept = json.loads(metrics.read_text())["kept"] if metrics.exists() else "?"
    public = sets[f"public {split}"]
    count = {c: sum(manifest[i]["label"] == c for i in public) for c in classes}
    used = {"date": f"{datetime.datetime.now():%Y-%m-%d %H:%M}",
            "split": f"public {split} split of data/processed/stairs_manifest.csv, {len(public)} photos "
                     f"({', '.join(f'{c} {n}' for c, n in count.items())}); "
                     f"train + val fingerprint {train_val_id(manifest)}",
            "models": {m: model_file(path) for m, path in files.items()}, "kept_stairs_model": kept,
            "detector_settings": settings, "detector_ms_per_photo": round(ms_per_photo, 1)}
    (RESULTS / "stair_lines.json").write_text(json.dumps({"used": used, "results": results}, indent=2))
    confusion_figure(results)
    text = [f"Run: {used['date']}, `python scripts/3_evaluation/19_eval_stair_lines.py`.",
            "", f"- **Photos**: the {used['split']}. The same photos for all.",
            "- **Models**: " + "; ".join(f"{m} {f}" for m, f in used["models"].items()) + f". Kept stairs model "
            f"(14_choose_model.py): {kept}. The models predict up / down / none; up and down are merged to "
            f"\"stairs\".",
            f"- **Detector**: settings `stair_lines` in config/app.yaml (chosen on the val split); "
            f"{ms_per_photo:.0f} ms per photo on the CPU.", ""]
    for s in results:
        text += table(results[s], s) + [""]
    text += ["Confusion matrices (rows = true, columns = predicted):", "",
             "![stair-line detector vs trained models](stair_lines_confusion.png)"]
    write_section("\n".join(text))
    print("wrote results/stair_lines.json, results/stair_lines_confusion.png, section in results/from_scratch.md")
