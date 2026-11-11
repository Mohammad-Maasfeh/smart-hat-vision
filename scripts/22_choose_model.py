"""
Step 3: choose, with 5-fold cross-validation on train + val, (1) how much the QU photos count in training,
(2) SVM or fine-tuned ResNet-18, and (3) for stairs a safety threshold for "down". The test sets are never used.
  - folds (cv_folds in config/train.yaml): stratified by class, seed 42, a whole duplicate / near-copy group,
    Mendeley WhatsApp series or QU place in one fold (split_group in src/dataset.py); the SAME folds for all
  - in every fold the other folds are the training data; 10 % of it (grouped the same way, like
    05_make_splits.py) is the inner val split. Four versions are trained exactly like 20_train_svm.py and
    21_finetune.py (same code: src/models/train.py): SVM and fine-tuned, each with the QU train photos counted
    once or 3 times (qu_weights: oversampling, only in the training part). All four predict the held-out fold.
  - (1) QU weight, per model: the weight that does better on the QU photos of the held-out folds (choose_by
    on those photos only; a tie keeps weight 1)
  - (2) model: SVM or fine-tuned (each with its weight), compared on all held-out photos in the order of
    choose_by: stairs: fewest "down" called "none" (no warning at the top of the stairs), then down recall,
    then accuracy; place: macro F1. A tie keeps the simpler SVM.
  - (3) stairs only: t = the largest P(down) threshold for which "say down when P(down) >= t" reaches
    down_safety_recall (0.90) on the held-out photos of the kept model; the app and 23_evaluate.py use this t
  - (4) stairs only: the direction share s = the smallest share of P(up) + P(down) the winning direction needs
    so that a SPOKEN direction is right on at least direction_min_precision (0.95) of the held-out stairs
    photos; below it the app says "stairs ahead, careful". Goes into config/app.yaml
    (stairs_direction_min_share), printed at the end
  -> also data/processed/<head>_cv_probs.npz: the held-out probabilities of every version
  -> results/<head>_choice.json (kept model, QU weight per model, t; read by 20, 21, 23, 25, 30 and the app)
Time on the CPU: 10 fine-tunings (5 folds x 2 weights), about 30 min for stairs and 40 min for place.

Run after 05_make_splits.py, BEFORE 20_train_svm.py and 21_finetune.py (they use the chosen QU weight):
    python scripts/22_choose_model.py --head stairs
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
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, split_group, train_val_id  # noqa: E402
from src.models.features import EVAL_TRANSFORM, cached_features  # noqa: E402
from src.models.train import (finetune, load_photos, oversample_qu, say, stairs_answer, svm_probs,  # noqa: E402
                              train_svm, with_down_rule)

MODELS = ["SVM", "fine-tuned"]


def folds(rows, k, seed):
    """k (fit, held-out) pairs of row numbers: stratified by class, a whole group always in one fold."""
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(rows)), [r["label"] for r in rows], [split_group(r) for r in rows]))


def score(name, true, pred, classes):
    """One number from held-out predictions, higher = better: accuracy, macro_f1 (over the classes that are
    there), recall_<class>, or fewer_<a>_as_<b> = minus the number of <a> photos called <b>."""
    if name == "accuracy":
        return accuracy_score(true, pred)
    if name == "macro_f1":
        return f1_score(true, pred, labels=sorted(set(true)), average="macro", zero_division=0)
    if name.startswith("recall_") and name[7:] in classes:
        return recall_score(true, pred, labels=[name[7:]], average="macro", zero_division=0)
    if name.startswith("fewer_") and "_as_" in name:
        a, b = name[6:].split("_as_")
        return -int(((np.asarray(true) == a) & (np.asarray(pred) == b)).sum())
    sys.exit(f"config/train.yaml choose_by: unknown score '{name}'")


def rank(true, pred, choose_by, classes):
    """The numbers of choose_by, compared in this order (Python compares lists element by element)."""
    return [round(float(score(n, true, pred, classes)), 4) for n in choose_by]


def net_probs(model, photos):
    """Class probabilities (softmax) of the fine-tuned model for every photo, in batches of 32."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(photos), 32):
            x = torch.stack([EVAL_TRANSFORM(p) for p in photos[i:i + 32]])
            out.append(torch.softmax(model(x), dim=1).numpy())
    return np.concatenate(out)


def down_threshold(probs, true, classes, target):
    """The largest t with down recall >= target when "down" is said for every photo with P(down) >= t.
    Candidates: the P(down) values of the real down photos (lower t = more down photos found)."""
    def recall(t):
        return score("recall_down", true, with_down_rule(probs, classes, t), classes)
    if recall(None) >= target:
        return None                                  # already enough without the rule
    for t in sorted(probs[true == "down", classes.index("down")], reverse=True):
        if recall(t) >= target:
            return float(t)
    return 0.0


def direction_share(probs, true, classes, t, target):
    """The smallest share s for which the direction said is right on at least `target` of the held-out stairs
    photos that get a direction (the others would get "stairs ahead, careful"). Candidates: 0.5 (= always a
    direction) and the shares of the stairs photos themselves."""
    ruled = with_down_rule(probs, classes, t)
    stairs = (true != "none") & (ruled != "none")                                  # stairs, and found
    p_up, p_down = probs[stairs, classes.index("up")], probs[stairs, classes.index("down")]
    share = np.where(ruled[stairs] == "up", p_up, p_down) / np.maximum(p_up + p_down, 1e-12)
    right = ruled[stairs] == true[stairs]                                          # direction of the down rule
    for s in sorted({0.5} | set(share.tolist())):
        said = share >= s
        if not said.any() or right[said].mean() >= target:
            return float(s)
    return 1.0


def answers(true, said, label):
    """For the photos whose true class is `label`: how many got each answer of the app."""
    return {a: int(((true == label) & (said == a)).sum()) for a in ("down", "unsure", "up", "none")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    cfg = load_config("train")
    data_cfg = load_config("data")
    seed = data_cfg["seed"]
    classes = HEAD_CLASSES[head]
    choose_by = cfg["choose_by"][head]
    weights = cfg["qu_weights"]

    # train + val photos (public and QU train); the test sets stay out
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] in ("train", "val")]
    rows = [manifest[i] for i in idx]
    labels = np.array([r["label"] for r in rows])
    is_qu = np.array([r["source"] == "qu" for r in rows])
    X = cached_features(head, [r["path"] for r in manifest])[idx]   # SVM: frozen features (cache of the manifest)
    say(f"{head}: {len(rows)} train + val photos ({is_qu.sum()} QU), {cfg['cv_folds']} folds, QU weights {weights}, "
        f"choose by {choose_by}; loading photos ...")
    photos = load_photos(rows)
    for r, i in zip(rows, range(len(rows))):
        r["i"] = i                                   # row number, to find the photo again after oversampling

    configs = [(m, w) for m in MODELS for w in weights]
    probs = {c: np.zeros((len(rows), len(classes))) for c in configs}
    per_fold = []
    t_start = time.time()
    for k, (fit, held) in enumerate(folds(rows, cfg["cv_folds"], seed), start=1):
        # inner split of the training folds: about 10 % val, for SVM kernel / C and for early stopping
        inner_train, inner_val = folds([rows[i] for i in fit], round(1 / data_cfg["val_fraction_of_train"]), seed)[0]
        tr, va = fit[inner_train], fit[inner_val]
        say(f"\n== fold {k} / {cfg['cv_folds']}: train {len(tr)} ({is_qu[tr].sum()} QU), val {len(va)}, "
            f"held out {len(held)} ({is_qu[held].sum()} QU) ==")
        t0 = time.time()
        fold = {"fold": k, "held_out": len(held), "held_out_qu": int(is_qu[held].sum())}
        for w in weights:
            tr_w = np.array([r["i"] for r in oversample_qu([rows[i] for i in tr], w)])   # QU photos w times
            # SVM, like 20_train_svm.py
            svm, kernel, C, _, _ = train_svm(X[tr_w], labels[tr_w], X[va], labels[va], cfg, log=lambda text: None)
            probs[("SVM", w)][held] = svm_probs(svm, X[held], classes)
            # fine-tuned ResNet-18, like 21_finetune.py
            model, best_epoch, _, history, _ = finetune(
                [photos[i] for i in tr_w], [classes.index(labels[i]) for i in tr_w],
                [photos[i] for i in va], [classes.index(labels[i]) for i in va], len(classes), cfg, seed)
            probs[("fine-tuned", w)][held] = net_probs(model, [photos[i] for i in held])
            fold[f"weight {w}"] = {"svm": f"{kernel}, C={C}", "best_epoch": best_epoch, "epochs_run": len(history)}
            for m in MODELS:
                pred = np.array(classes)[probs[(m, w)][held].argmax(1)]
                fold[f"weight {w}"][f"{m} accuracy"] = round(accuracy_score(labels[held], pred), 4)
        fold["minutes"] = round((time.time() - t0) / 60, 1)
        per_fold.append(fold)
        say(f"fold {k}: " + "; ".join(f"weight {w}: SVM {fold[f'weight {w}']['SVM accuracy']:.3f}, fine-tuned "
                                      f"{fold[f'weight {w}']['fine-tuned accuracy']:.3f}" for w in weights)
            + f" ({fold['minutes']} min)")
        if k == 1:
            say(f"-> all {cfg['cv_folds']} folds about {fold['minutes'] * cfg['cv_folds']:.0f} min")

    # score every version on all held-out photos and on the QU held-out photos alone
    scores = {}
    for (m, w), p in probs.items():
        pred = np.array(classes)[p.argmax(1)]
        scores[f"{m}, QU weight {w}"] = {
            "accuracy": round(score("accuracy", labels, pred, classes), 4),
            "macro_f1": round(score("macro_f1", labels, pred, classes), 4),
            "recall": {c: round(score("recall_" + c, labels, pred, classes), 4) for c in classes},
            "rank": rank(labels, pred, choose_by, classes),
            "rank_on_qu": rank(labels[is_qu], pred[is_qu], choose_by, classes),
            "accuracy_on_qu": round(score("accuracy", labels[is_qu], pred[is_qu], classes), 4),
            "confusion": confusion_matrix(labels, pred, labels=classes).tolist(),
            "confusion_on_qu": confusion_matrix(labels[is_qu], pred[is_qu], labels=classes).tolist()}

    # (1) QU weight per model: better on the QU held-out photos (a tie keeps weight 1)
    qu_weight = {}
    for m in MODELS:
        best = weights[0]
        for w in weights[1:]:
            if scores[f"{m}, QU weight {w}"]["rank_on_qu"] > scores[f"{m}, QU weight {best}"]["rank_on_qu"]:
                best = w
        qu_weight[m] = best
    # (2) model: on all held-out photos, each with its weight (a tie keeps the SVM)
    better = scores[f"fine-tuned, QU weight {qu_weight['fine-tuned']}"]["rank"] > \
        scores[f"SVM, QU weight {qu_weight['SVM']}"]["rank"]
    kept = "fine-tuned" if better else "SVM"
    # (3) stairs: the down safety threshold of the kept model
    out = {"kept": kept, "qu_weight": qu_weight, "choose_by": choose_by, "folds": cfg["cv_folds"],
           "photos": len(rows), "qu_photos": int(is_qu.sum()), "train_val_id": train_val_id(manifest)}
    if "down" in classes:
        p = probs[(kept, qu_weight[kept])]
        t = down_threshold(p, labels, classes, cfg["down_safety_recall"])
        plain, ruled = np.array(classes)[p.argmax(1)], with_down_rule(p, classes, t)
        out["down_threshold"] = t
        out["down_rule_on_held_out"] = {
            "target_down_recall": cfg["down_safety_recall"],
            "down_recall": [round(score("recall_down", labels, x, classes), 4) for x in (plain, ruled)],
            "down_as_none": [int(((labels == "down") & (x == "none")).sum()) for x in (plain, ruled)],
            "none_said_down": [int(((labels == "none") & (x == "down")).sum()) for x in (plain, ruled)],
            "up_said_down": [int(((labels == "up") & (x == "down")).sum()) for x in (plain, ruled)],
            "accuracy": [round(score("accuracy", labels, x, classes), 4) for x in (plain, ruled)],
            "note": "each pair: [without the rule, with the rule]"}
        # (4) the direction share: say the direction only when the model is sure enough of it
        share = direction_share(p, labels, classes, t, cfg["direction_min_precision"])
        before, after = stairs_answer(p, classes, t, None), stairs_answer(p, classes, t, share)
        out["direction_min_share"] = share
        out["direction_rule_on_held_out"] = {
            "target_direction_precision": cfg["direction_min_precision"],
            "down photos": [answers(labels, x, "down") for x in (before, after)],
            "up photos": [answers(labels, x, "up") for x in (before, after)],
            "none photos": [answers(labels, x, "none") for x in (before, after)],
            "note": "each pair: [direction always said, direction only with the share]; unsure = stairs ahead, careful"}
    out.update({"minutes": round((time.time() - t_start) / 60, 1), "scores": scores, "per_fold": per_fold})
    np.savez(PROCESSED / f"{head}_cv_probs.npz", paths=np.array([r["path"] for r in rows]), labels=labels,
             **{f"{m.replace('-', '_')}_w{w}": p_ for (m, w), p_ in probs.items()})
    (ROOT / "results" / f"{head}_choice.json").write_text(json.dumps(out, indent=2))

    say("")
    for name, s in scores.items():
        say(f"{name:26s} rank {s['rank']} | on QU {s['rank_on_qu']} | accuracy {s['accuracy']:.3f}, "
            f"macro F1 {s['macro_f1']:.3f}")
    say(f"QU weight: {qu_weight}; kept: {kept}")
    if "down" in classes:
        r = out["down_rule_on_held_out"]
        say(f"down threshold t = {out['down_threshold']}: down recall {r['down_recall'][0]} -> {r['down_recall'][1]}, "
            f"down called none {r['down_as_none'][0]} -> {r['down_as_none'][1]}, none called down "
            f"{r['none_said_down'][0]} -> {r['none_said_down'][1]}, up called down {r['up_said_down'][0]} -> "
            f"{r['up_said_down'][1]}")
        r = out["direction_rule_on_held_out"]
        say(f"direction share s = {out['direction_min_share']:.3f} (put it in config/app.yaml as "
            f"stairs_direction_min_share): down photos {r['down photos'][0]} -> {r['down photos'][1]}, "
            f"up photos {r['up photos'][0]} -> {r['up photos'][1]}")
    say(f"{out['minutes']:.0f} min; wrote results/{head}_choice.json and data/processed/{head}_cv_probs.npz")
