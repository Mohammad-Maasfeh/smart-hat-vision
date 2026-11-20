"""
Models, QU photos: the worst mistakes of the kept models on the QU test photos (our own hat-camera photos).
"Worst" = the kept model (14_choose_model.py) was wrong (its top class) AND most sure of its wrong answer. Both
heads together. For each one: what the voice would do with it (speak_min_prob in config/app.yaml): say the wrong
class ("voice: said ...") or stay silent (a mistake the wearer does not hear).
  -> results/qu_mistakes.jpg (grid) and results/qu_mistakes.csv (the same photos with the numbers)
Confidence: fine-tuned = softmax probability; SVM (ResNet-18 or DINOv2) = softmax of its decision scores (a
relative score, not a calibrated probability), as in the live app. Predictions as in 17_evaluate.py.

Run after 17_evaluate.py: python scripts/3_evaluation/18_qu_mistakes.py          (or --n 10, the default)
"""
import sys
import argparse
from pathlib import Path
import cv2
import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, write_csv  # noqa: E402
from src.models.features import EVAL_TRANSFORM, load_finetuned, open_photo  # noqa: E402
from src.models.heads import read_choice, svm_file  # noqa: E402
from src.app.config import load_config              # noqa: E402
from src.models.train import SILENT, SVM_FEATURES, spoken, svm_probs  # noqa: E402

RESULTS = ROOT / "results"
CELL_W, CELL_H, TEXT_H, COLS = 320, 180, 36, 5


def qu_test_mistakes(head):
    """Every QU test photo the kept model gets wrong, as dicts (head, model, path, place, true, said, confidence,
    voice)."""
    kept, why_not = read_choice(head)               # the model 14_choose_model.py kept for this head
    if why_not:                                     # no usable choice yet: stop with the reason
        sys.exit(why_not)
    classes = HEAD_CLASSES[head]
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] == "test" and r["source"] == "qu"]   # QU test rows
    # class probabilities of every QU test photo: an SVM on frozen features, or the fine-tuned ResNet-18
    if kept in SVM_FEATURES:
        svm = joblib.load(svm_file(head, kept))["model"]
        probs = svm_probs(svm, SVM_FEATURES[kept](head, [r["path"] for r in manifest])[idx], classes)
    else:
        net = load_finetuned(head, len(classes))
        with torch.no_grad():
            x = torch.stack([EVAL_TRANSFORM(open_photo(manifest[i]["path"])) for i in idx])
            probs = torch.softmax(net(x), 1).numpy()
    preds = np.array(classes)[probs.argmax(1)]      # the model's answer: its top class
    voice = spoken(probs, classes, load_config("app")["speak_min_prob"])   # what the voice would say, or SILENT
    # keep only the wrong answers
    out = []
    for i, p, said, v in zip(idx, probs, preds, voice):
        true = manifest[i]["label"]
        if said != true:
            out.append({"head": head, "model": kept, "path": manifest[i]["path"], "place": manifest[i]["place"],
                        "true": true, "said": said, "confidence": round(float(p.max()), 3),
                        "voice": "silent" if v == SILENT else f"said {v}"})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="how many mistakes to show")
    n = parser.parse_args().n

    # all QU test mistakes of both heads, the most confident first
    mistakes = [m for head in HEAD_CLASSES for m in qu_test_mistakes(head)]
    mistakes.sort(key=lambda m: -m["confidence"])
    # per head: how many mistakes, and how many of them the voice would really say out loud
    for head in HEAD_CLASSES:
        mine = [m for m in mistakes if m["head"] == head]
        print(f"{head}: {len(mine)} QU test mistakes, {sum(m['voice'] != 'silent' for m in mine)} of them spoken")
    worst = mistakes[:n]                            # the n most confident mistakes of both heads
    write_csv(RESULTS / "qu_mistakes.csv", worst, ["head", "model", "confidence", "true", "said", "voice", "place", "path"])

    # grid: photo, then "head / place" and "true -> said (confidence)"
    rows = max(1, (len(worst) + COLS - 1) // COLS)  # rows of COLS cells (rounded up, at least 1)
    canvas = np.full((rows * (CELL_H + TEXT_H), COLS * CELL_W, 3), 255, np.uint8)   # white background
    for k, m in enumerate(worst):
        x, y = k % COLS * CELL_W, k // COLS * (CELL_H + TEXT_H)   # top-left corner of cell k
        # the photo shrunk to fit its cell (same shape), centred in it
        img = cv2.imread(str(ROOT / m["path"]))
        scale = min((CELL_W - 4) / img.shape[1], (CELL_H - 4) / img.shape[0])
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        ox, oy = x + (CELL_W - img.shape[1]) // 2, y + (CELL_H - img.shape[0]) // 2
        canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        # two lines of text below the photo
        lines = [f"{k + 1}. {m['head']}, place {m['place']} ({m['model']}), voice: {m['voice']}",
                 f"true {m['true']} -> model {m['said']} ({m['confidence']:.2f})"]
        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (x + 4, y + CELL_H + 14 + 15 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.imwrite(str(RESULTS / "qu_mistakes.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote results/qu_mistakes.jpg and results/qu_mistakes.csv ({len(worst)} of {len(mistakes)} mistakes)")
