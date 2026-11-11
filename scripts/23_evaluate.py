"""
Step 3: evaluate BOTH models of one head (SVM baseline and fine-tuned ResNet-18), SEPARATELY on the
public test set, on the QU test set (only when there are QU photos) and on both together ("combined test").
Stairs: also the kept model with the down safety rule ("down" when P(down) >= t, t from 22_choose_model.py),
and what the live app says per photo (also with the direction share of config/app.yaml: "stairs going down",
"stairs ahead, careful", "stairs going up" or nothing), per test set and true class:
  - accuracy, per-class precision / recall / F1, confusion matrix -> results/<head>_metrics.json,
                                                                     results/<head>_confusion.png
  - 12 example mistakes of the model the app uses, on the public test set -> results/<head>_mistakes.jpg
  - CPU time per photo, one photo at a time like the live app (GPU: blocked, see docs/gpu_options.md)
  - suspects: per class the 15 photos (all splits) where the fine-tuned model most disagrees with the
    label (lowest probability for the labelled class), to find wrong labels -> results/<head>_suspects.jpg
    and results/<head>_suspects.csv (same photos with their paths)
The kept model is the one chosen by 5-fold cross-validation on train + val (22_choose_model.py,
results/<head>_choice.json): the test set is never used to choose.

Run: python scripts/23_evaluate.py --head stairs      (or --head place)
"""
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import joblib
import cv2
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, write_csv, random_key  # noqa: E402
from src.models.features import (EVAL_TRANSFORM, cached_features, feature_extractor,  # noqa: E402
                                 load_finetuned, open_photo)
from src.models.heads import down_threshold, read_choice  # noqa: E402  (the live app reads the same choice)
from src.models.train import stairs_answer, svm_probs, with_down_rule  # noqa: E402

RESULTS = ROOT / "results"


def net_probabilities(model, paths):
    """Class probabilities (softmax) of the fine-tuned model for every photo, in batches of 32."""
    probs = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([EVAL_TRANSFORM(open_photo(p)) for p in paths[i:i + 32]])
            probs.append(torch.softmax(model(x), dim=1).numpy())
    return np.concatenate(probs)


def scores(true, pred):
    """Accuracy, per-class precision / recall / F1 and the confusion matrix (rows = true, columns = predicted)."""
    report = classification_report(true, pred, labels=classes, output_dict=True, zero_division=0)
    return {"photos": len(true), "accuracy": round(accuracy_score(true, pred), 4),
            "per_class": {c: {"precision": round(report[c]["precision"], 3), "recall": round(report[c]["recall"], 3),
                              "f1": round(report[c]["f1-score"], 3), "support": int(report[c]["support"])}
                          for c in classes},
            "confusion": confusion_matrix(true, pred, labels=classes).tolist()}


def ms_per_photo(predict_one, paths):
    """CPU time for ONE photo (preprocessing + model), averaged over 20 photos after 5 warm-up photos."""
    photos = [open_photo(p) for p in paths[:25]]
    with torch.no_grad():
        for im in photos[:5]:
            predict_one(im)
        t0 = time.perf_counter()
        for im in photos[5:]:
            predict_one(im)
    return round((time.perf_counter() - t0) * 1000 / len(photos[5:]), 1)


def confusion_figure(results):
    """One confusion matrix per model (rows) and test set (columns), numbers in the cells."""
    panels = [(m, s, r) for m, sets in results.items() for s, r in sets.items()]
    n_sets = len(next(iter(results.values())))
    fig, axes = plt.subplots(len(results), n_sets, figsize=(4.6 * n_sets, 4.2 * len(results)), squeeze=False)
    for ax, (model_name, set_name, r) in zip(axes.ravel(), panels):
        cm = np.array(r["confusion"])
        ax.imshow(cm, cmap="Blues")
        middle = (cm.max() + cm.min()) / 2            # colours go from the smallest to the largest cell
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > middle else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set(xlabel="predicted", ylabel="true", title=f"{model_name}, {set_name}\naccuracy {r['accuracy']:.3f}")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{head}_confusion.png", dpi=100)


def photo_grid(cells, cols, path, cell_w=180, cell_h=135):
    """cells = list of (photo path, [text lines]) -> one JPEG, photos fitted into cells with text below."""
    text_h = 34
    rows = max(1, (len(cells) + cols - 1) // cols)
    canvas = np.full((rows * (cell_h + text_h), cols * cell_w, 3), 255, np.uint8)
    for k, (photo, lines) in enumerate(cells):
        x, y = k % cols * cell_w, k // cols * (cell_h + text_h)
        img = cv2.imread(str(ROOT / photo))
        scale = min((cell_w - 4) / img.shape[1], (cell_h - 4) / img.shape[0])
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        ox, oy = x + (cell_w - img.shape[1]) // 2, y + (cell_h - img.shape[0]) // 2
        canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (x + 4, y + cell_h + 13 + 14 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    classes = HEAD_CLASSES[head]
    seed = load_config("data")["seed"]

    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")

    # which model we keep: chosen by cross-validation on train + val (22_choose_model.py), never by test
    kept, why_not = read_choice(head)
    if why_not:
        sys.exit(why_not)
    choice = json.loads((RESULTS / f"{head}_choice.json").read_text())
    paths = [r["path"] for r in manifest]
    labels = np.array([r["label"] for r in manifest])

    # predictions of both models for EVERY photo (the suspects need all splits)
    svm = joblib.load(ROOT / "models" / f"{head}_svm.joblib")["model"]
    svm_p = svm_probs(svm, cached_features(head, paths), classes)
    net = load_finetuned(head, len(classes))
    print(f"fine-tuned model on all {len(paths)} photos ...")
    probs = net_probabilities(net, paths)
    net_pred = np.array(classes)[probs.argmax(1)]
    preds = {"SVM": np.array(classes)[svm_p.argmax(1)], "fine-tuned": net_pred}
    # stairs: the kept model with the down safety rule, the same t as the live app (= what the app says)
    t = down_threshold(head)
    used = kept
    if t is not None:
        used = f"{kept} + down rule"
        preds[used] = with_down_rule(svm_p if kept == "SVM" else probs, classes, t)

    # val accuracy of the final training runs (for the report; the choice was made above)
    val_acc = {"SVM": json.loads((RESULTS / f"{head}_svm.json").read_text())["best"]["val_accuracy"],
               "fine-tuned": json.loads((RESULTS / f"{head}_finetune.json").read_text())["val_accuracy"]}

    # scores on each test set, separately
    test_sets = {"public test": [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] != "qu"],
                 "QU test": [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] == "qu"]}
    test_sets = {name: idx for name, idx in test_sets.items() if idx}   # no QU photos yet -> skipped
    if len(test_sets) == 2:
        test_sets["combined test"] = test_sets["public test"] + test_sets["QU test"]

    # stairs: what the app says for every test photo (down rule + direction share)
    app_answers = {}
    if head == "stairs":
        share = load_config("app")["stairs_direction_min_share"]
        said = stairs_answer(svm_p if kept == "SVM" else probs, classes, t, share)
        words = {"down": "stairs going down", "unsure": "stairs ahead, careful", "up": "stairs going up",
                 "none": "nothing"}
        app_answers = {s: {c: {w: int(((labels[idx] == c) & (said[idx] == a)).sum()) for a, w in words.items()}
                           for c in classes} for s, idx in test_sets.items()}
    results = {m: {s: scores(labels[idx], preds[m][idx]) for s, idx in test_sets.items()} for m in preds}
    confusion_figure(results)

    # 12 example mistakes of the kept model on the public test set (fixed random choice)
    public = test_sets["public test"]
    wrong = sorted((i for i in public if preds[used][i] != labels[i]), key=lambda i: random_key(seed, paths[i]))
    photo_grid([(paths[i], [f"true {labels[i]}", f"{kept}: {preds[used][i]}"]) for i in wrong[:12]],
               6, RESULTS / f"{head}_mistakes.jpg")

    # suspects: per class, the 15 photos with the lowest fine-tuned probability for their own label
    # (grid to look at + CSV with the paths, same order, to find them for the review tool)
    cells, rows = [], []
    for c, name in enumerate(classes):
        idx = sorted(np.nonzero(labels == name)[0], key=lambda i: probs[i, c])[:15]
        cells += [(paths[i], [f"{name} p={probs[i, c]:.2f}", f"says {net_pred[i]} ({manifest[i]['split']})"]) for i in idx]
        rows += [{"label": name, "rank": k + 1, "p_label": round(float(probs[i, c]), 3), "model_says": net_pred[i],
                  "split": manifest[i]["split"], "path": paths[i]} for k, i in enumerate(idx)]
    photo_grid(cells, 15, RESULTS / f"{head}_suspects.jpg", cell_w=150, cell_h=112)
    write_csv(RESULTS / f"{head}_suspects.csv", rows, ["label", "rank", "p_label", "model_says", "split", "path"])

    # CPU time per photo, one at a time (both need one ResNet-18 pass)
    backbone = feature_extractor()
    timing = {"SVM": ms_per_photo(lambda im: svm.predict(backbone(EVAL_TRANSFORM(im)[None]).numpy()), paths),
              "fine-tuned": ms_per_photo(lambda im: net(EVAL_TRANSFORM(im)[None]), paths)}

    (RESULTS / f"{head}_metrics.json").write_text(json.dumps(
        {"val_accuracy": val_acc, "kept": kept, "used_by_the_app": used, "down_threshold": t,
         "app_answers": app_answers,
         "qu_weight": choice["qu_weight"],
         "kept_by": f"{choice['folds']}-fold cross-validation on train + val, {choice['choose_by']}",
         "cross_validation": {m: {k: v for k, v in sc.items() if k != "confusion"}
                              for m, sc in choice["scores"].items()},
         "cpu_ms_per_photo": timing, "gpu_ms_per_photo": None,
         "test": results}, indent=2))
    for m in results:
        line = ", ".join(f"{s} {r['accuracy']:.3f} ({r['photos']} photos)" for s, r in results[m].items())
        print(f"{m:22s} val {val_acc.get(m, val_acc[kept]):.3f} | {line} | CPU {timing.get(m, timing[kept])} ms/photo")
    print(f"kept ({choice['folds']}-fold cross-validation on train + val, {choice['choose_by']}): {kept}")
    for s, per_class in app_answers.items():
        print(f"app answers, {s}: " + "; ".join(f"{c} photos {per_class[c]}" for c in classes))
    print(f"wrote results/{head}_metrics.json, _confusion.png, _mistakes.jpg, _suspects.jpg")
