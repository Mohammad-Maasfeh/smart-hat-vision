"""
Step 3, QU photos: the worst mistakes of the kept models on the QU test photos (our own hat-camera photos).
"Worst" = the kept model (22_choose_model.py) was wrong AND most sure of its wrong answer. Both heads together.
Stairs: as the live app says it (down rule + direction share); "stairs ahead, careful" counts as right for
up / down photos (the wearer is warned) and as wrong for photos without stairs.
  -> results/qu_mistakes.jpg (grid) and results/qu_mistakes.csv (the same photos with the numbers)
Confidence: fine-tuned = softmax probability; SVM = softmax of its decision scores (a relative score, not a
calibrated probability), as in the live app. Predictions are made the same way as in 23_evaluate.py.

Run after 23_evaluate.py: python scripts/25_qu_mistakes.py          (or --n 10, the default)
"""
import sys
import argparse
from pathlib import Path
import cv2
import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, write_csv  # noqa: E402
from src.models.features import EVAL_TRANSFORM, cached_features, load_finetuned, open_photo  # noqa: E402
from src.models.heads import down_threshold, read_choice  # noqa: E402
from src.app.config import load_config              # noqa: E402
from src.models.train import stairs_answer, svm_probs  # noqa: E402

RESULTS = ROOT / "results"
CELL_W, CELL_H, TEXT_H, COLS = 320, 180, 36, 5


def qu_test_mistakes(head):
    """Every QU test photo the kept model gets wrong, as dicts (head, model, path, place, true, said, confidence)."""
    kept, why_not = read_choice(head)
    if why_not:
        sys.exit(why_not)
    classes = HEAD_CLASSES[head]
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] == "qu"]
    if kept == "SVM":
        svm = joblib.load(ROOT / "models" / f"{head}_svm.joblib")["model"]
        probs = svm_probs(svm, cached_features(head, [r["path"] for r in manifest])[idx], classes)
    else:
        net = load_finetuned(head, len(classes))
        with torch.no_grad():
            x = torch.stack([EVAL_TRANSFORM(open_photo(manifest[i]["path"])) for i in idx])
            probs = torch.softmax(net(x), 1).numpy()
    if head == "stairs":
        preds = stairs_answer(probs, classes, down_threshold(head), load_config("app")["stairs_direction_min_share"])
    else:
        preds = np.array(classes)[probs.argmax(1)]
    out = []
    for i, p, said in zip(idx, probs, preds):
        true = manifest[i]["label"]
        if said != true and not (said == "unsure" and true != "none"):
            out.append({"head": head, "model": kept, "path": manifest[i]["path"], "place": manifest[i]["place"],
                        "true": true, "said": "stairs ahead, careful" if said == "unsure" else said,
                        "confidence": round(float(p[classes.index("up")] + p[classes.index("down")] if said == "unsure"
                                                  else p[classes.index(said)]), 3)})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="how many mistakes to show")
    n = parser.parse_args().n

    # all QU test mistakes of both heads, the most confident first
    mistakes = [m for head in HEAD_CLASSES for m in qu_test_mistakes(head)]
    mistakes.sort(key=lambda m: -m["confidence"])
    for head in HEAD_CLASSES:
        print(f"{head}: {sum(m['head'] == head for m in mistakes)} QU test mistakes")
    worst = mistakes[:n]
    write_csv(RESULTS / "qu_mistakes.csv", worst, ["head", "model", "confidence", "true", "said", "place", "path"])

    # grid: photo, then "head / place" and "true -> said (confidence)"
    rows = max(1, (len(worst) + COLS - 1) // COLS)
    canvas = np.full((rows * (CELL_H + TEXT_H), COLS * CELL_W, 3), 255, np.uint8)
    for k, m in enumerate(worst):
        x, y = k % COLS * CELL_W, k // COLS * (CELL_H + TEXT_H)
        img = cv2.imread(str(ROOT / m["path"]))
        scale = min((CELL_W - 4) / img.shape[1], (CELL_H - 4) / img.shape[0])
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        ox, oy = x + (CELL_W - img.shape[1]) // 2, y + (CELL_H - img.shape[0]) // 2
        canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        lines = [f"{k + 1}. {m['head']}, place {m['place']} ({m['model']})",
                 f"true {m['true']} -> said {m['said']} ({m['confidence']:.2f})"]
        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (x + 4, y + CELL_H + 14 + 15 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.imwrite(str(RESULTS / "qu_mistakes.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote results/qu_mistakes.jpg and results/qu_mistakes.csv ({len(worst)} of {len(mistakes)} mistakes)")
