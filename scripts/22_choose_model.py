"""
Step 3: choose between the SVM and the fine-tuned ResNet-18 with 5-fold cross-validation on train + val.
The test sets are never used. One val split of about 100 photos is too small to choose with (data round 2:
88 against 87 right); here every train and val photo is predicted once, by a model that did not see it.
  - folds (cv_folds in config/train.yaml): stratified by class, seed 42, a whole duplicate / near-copy group
    in one fold (QU photos: a whole place); the SAME folds for both models
  - in every fold the other folds are the training data; 10 % of it (grouped the same way, like
    05_make_splits.py) is the inner val split. Both models are trained exactly like 20_train_svm.py and
    21_finetune.py (same code: src/models/train.py): SVM kernel and C chosen on the inner val,
    fine-tuning stops early on it. Then both predict the held-out fold.
  - all held-out predictions together are scored and compared in the order of choose_by (config):
      stairs: recall of "down" first, then accuracy      place: macro F1 (small classes count the same)
    a tie keeps the simpler SVM
  -> results/<head>_choice.json (23_evaluate.py reads "kept" from it)
Time on the CPU: 5 fine-tunings on 72 % of train + val each, about 4 to 8 min per fold:
about 20 to 40 min for stairs and 25 to 50 min for place (data round 2 sizes).

Run after 05_make_splits.py, before 23_evaluate.py: python scripts/22_choose_model.py --head stairs
"""
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id  # noqa: E402
from src.models.features import EVAL_TRANSFORM, cached_features  # noqa: E402
from src.models.train import finetune, load_photos, say, train_svm  # noqa: E402


def group_of(r):
    """Fold group: a whole duplicate / near-copy group; for QU photos a whole place (split by place)."""
    return "qu/" + r["place"] if r["source"] == "qu" else r["dup_group"]


def folds(rows, k, seed):
    """k (fit, held-out) pairs of row numbers: stratified by class, a whole group always in one fold."""
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(rows)), [r["label"] for r in rows], [group_of(r) for r in rows]))


def score(name, true, pred, classes):
    """One number from the held-out predictions: accuracy, macro_f1 or recall_<class>."""
    if name == "accuracy":
        return accuracy_score(true, pred)
    if name == "macro_f1":
        return f1_score(true, pred, labels=classes, average="macro", zero_division=0)
    if name.startswith("recall_") and name[7:] in classes:
        return recall_score(true, pred, labels=[name[7:]], average="macro", zero_division=0)
    sys.exit(f"config/train.yaml choose_by: unknown score '{name}' (accuracy, macro_f1 or recall_<class>)")


def net_predict(model, photos, classes):
    """Class predicted by the fine-tuned model for every photo, in batches of 32."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(photos), 32):
            x = torch.stack([EVAL_TRANSFORM(p) for p in photos[i:i + 32]])
            out += [classes[k] for k in model(x).argmax(1).tolist()]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    cfg = load_config("train")
    data_cfg = load_config("data")
    seed = data_cfg["seed"]
    classes = HEAD_CLASSES[head]
    choose_by = cfg["choose_by"][head]

    # train + val photos (public and QU train); the test sets stay out
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] in ("train", "val")]
    rows = [manifest[i] for i in idx]
    labels = np.array([r["label"] for r in rows])
    X = cached_features(head, [r["path"] for r in manifest])[idx]   # SVM: frozen features (cache of the manifest)
    say(f"{head}: {len(rows)} train + val photos, {cfg['cv_folds']} folds, choose by {choose_by}; loading photos ...")
    photos = load_photos(rows)

    pred = {"SVM": np.empty(len(rows), dtype=object), "fine-tuned": np.empty(len(rows), dtype=object)}
    per_fold = []
    t_start = time.time()
    for k, (fit, held) in enumerate(folds(rows, cfg["cv_folds"], seed), start=1):
        # inner split of the training folds: about 10 % val, for SVM kernel / C and for early stopping
        inner_train, inner_val = folds([rows[i] for i in fit], round(1 / data_cfg["val_fraction_of_train"]), seed)[0]
        tr, va = fit[inner_train], fit[inner_val]
        say(f"\n== fold {k} / {cfg['cv_folds']}: train {len(tr)}, val {len(va)}, held out {len(held)} ==")
        t0 = time.time()

        # SVM, like 20_train_svm.py
        svm, kernel, C, _, _ = train_svm(X[tr], labels[tr], X[va], labels[va], cfg, log=lambda text: None)
        pred["SVM"][held] = svm.predict(X[held])

        # fine-tuned ResNet-18, like 21_finetune.py
        model, best_epoch, _, history, _ = finetune(
            [photos[i] for i in tr], [classes.index(labels[i]) for i in tr],
            [photos[i] for i in va], [classes.index(labels[i]) for i in va], len(classes), cfg, seed)
        pred["fine-tuned"][held] = net_predict(model, [photos[i] for i in held], classes)

        minutes = (time.time() - t0) / 60
        fold = {"fold": k, "held_out": len(held), "svm_kernel": kernel, "svm_C": C, "best_epoch": best_epoch,
                "epochs_run": len(history), "minutes": round(minutes, 1)}
        fold.update({f"{m} accuracy": round(accuracy_score(labels[held], list(pred[m][held])), 4) for m in pred})
        per_fold.append(fold)
        say(f"fold {k}: SVM {fold['SVM accuracy']:.3f} ({kernel}, C={C}), fine-tuned {fold['fine-tuned accuracy']:.3f} "
            f"(best epoch {best_epoch}), {minutes:.1f} min")
        if k == 1:
            say(f"-> all {cfg['cv_folds']} folds about {minutes * cfg['cv_folds']:.0f} min")

    # score all held-out predictions together; compare in the order of choose_by (a tie keeps the SVM)
    scores = {}
    for m, p in pred.items():
        p = list(p)
        scores[m] = {"accuracy": round(score("accuracy", labels, p, classes), 4),
                     "macro_f1": round(score("macro_f1", labels, p, classes), 4),
                     "recall": {c: round(score("recall_" + c, labels, p, classes), 4) for c in classes},
                     "rank": [round(score(n, labels, p, classes), 4) for n in choose_by],
                     "confusion": confusion_matrix(labels, p, labels=classes).tolist()}
    kept = "fine-tuned" if scores["fine-tuned"]["rank"] > scores["SVM"]["rank"] else "SVM"
    minutes = (time.time() - t_start) / 60

    (ROOT / "results" / f"{head}_choice.json").write_text(json.dumps(
        {"kept": kept, "choose_by": choose_by, "folds": cfg["cv_folds"], "photos": len(rows),
         "train_val_id": train_val_id(manifest), "minutes": round(minutes, 1), "scores": scores,
         "per_fold": per_fold}, indent=2))
    say("")
    for m, s in scores.items():
        ranks = ", ".join(f"{n} {v:.3f}" for n, v in zip(choose_by, s["rank"]))
        say(f"{m:10s} {ranks} | accuracy {s['accuracy']:.3f}, macro F1 {s['macro_f1']:.3f}")
    say(f"kept ({cfg['cv_folds']}-fold cross-validation): {kept}; {minutes:.0f} min; wrote results/{head}_choice.json")
