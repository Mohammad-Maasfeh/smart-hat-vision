"""
Models: choose, with 5-fold cross-validation on train + val, (1) how much the QU photos count in training,
(2) how to fine-tune (stairs: the options of finetune_options), (3) which model, and (4) how sure the kept model
must be before the voice speaks. The test sets (and the QU "final" places) are never used.
The models compared (2026-11-17):
  - "ResNet-18 SVM": an SVM on the frozen ImageNet ResNet-18 features (512 per photo, src/models/features.py)
  - "DINOv2 SVM":    an SVM on the frozen DINOv2 ViT-S/14 features (384 per photo, src/models/backbone.py)
  - "fine-tuned":    ResNet-18 with its last layers trained on our photos (src/models/train.py)
How:
  - folds (cv_folds in config/train.yaml): stratified by class, seed 42, a whole duplicate / near-copy group,
    Mendeley WhatsApp series or QU place in one fold (split_group in src/dataset.py); the SAME folds for all
  - in every fold the other folds are the training data; 10 % of it (grouped the same way, like
    08_make_splits.py) is the inner val split (SVM kernel / C, early stopping). Every version is trained exactly
    like 15_train_svm.py / 16_finetune.py (same code: src/models/train.py) and predicts the held-out fold:
      each SVM (svm_models) with the QU train photos counted once or 3 times (qu_weights: oversampling);
      fine-tuned "now" (the settings of config/train.yaml) with QU weight 1 and 3;
      stairs: each option of finetune_options (ONE setting changed), with QU weight options_qu_weight; then the
      options that did better than "now" (same weight) all together, as one more version
    --reuse-finetuned: the fine-tuned versions are NOT trained again (hours on the CPU): their held-out
      probabilities from the last full run (data/processed/<head>_cv_probs.npz) are scored again; allowed only
      when that run used exactly the same train + val photos (so the same folds)
  - every version gets its own speak thresholds (speak_threshold in src/models/train.py: per class the smallest
    probability at which a SPOKEN class is right on at least speak_min_precision of the held-out photos: 0.90, and
    0.85 for stairs "down", whose miss is the dangerous mistake)
  - scores (choose_by, compared in this order, the next one only on a tie), on the QU photos of the held-out
    folds ("on QU") and on all held-out photos:
      stairs: down_spoken = real down photos the voice says "down" at the version's own thresholds, then
              recall_down (top class), then accuracy
      place:  macro F1
  - (1)+(2) per model the version that does best ON QU (a tie keeps the earlier one in the list above: weight 1
    before 3, "now" before the options)
  - (3) the model (each its best version) that does best on ALL held-out photos (a tie keeps the earlier, simpler
    one: the SVMs before the fine-tuned network)
  - (4) the speak thresholds of the kept version go into config/app.yaml (speak_min_prob, printed at the end);
    the thresholds at precision 0.85 / 0.90 / 0.95 are printed too (speak_table_targets), for the report
  -> data/processed/<head>_cv_probs.npz: the held-out probabilities of every version
  -> results/<head>_choice.json: kept model, QU weight per model, fine-tuning settings, speak thresholds, the
     scores of every version (read by 15, 16, 17, 18, 19 and the app)
  --thresholds-only: only (4) again, from the saved held-out probabilities (no training)
Time on the CPU: the SVMs a few minutes (the DINOv2 features of all photos are computed once, about 5 min); about
25 min per fine-tuned version (5 folds), more with layer3 or more epochs.

Run after 08_make_splits.py and 13_export_models.py, BEFORE 15_train_svm.py and 16_finetune.py (they use the choice):
    python scripts/2_training/14_choose_model.py --head stairs [--reuse-finetuned]
"""
import re
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, split_group, train_val_id  # noqa: E402
from src.models.features import EVAL_TRANSFORM      # noqa: E402
from src.models.train import (SVM_FEATURES, finetune, load_photos, oversample_qu, say, speak_report,  # noqa: E402
                              speak_threshold, spoken, svm_probs, train_svm)

# why never said: "no stairs" and "other place" do not help the wearer, they would only be noise
NEVER_SAID = ("none", "other")                        # stairs "none" and place "other" are never spoken


def folds(rows, k, seed):
    """k (fit, held-out) pairs of row numbers: stratified by class, a whole group always in one fold."""
    # why 5 folds: every train + val photo is held out exactly once, so we can test
    # on all of them without the test set
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(rows)), [r["label"] for r in rows], [split_group(r) for r in rows]))


def score(name, true, pred, said, classes):
    """One number from held-out predictions, higher = better: accuracy, macro_f1 (over the classes that are
    there), recall_<class> (top class), fewer_<a>_as_<b> (minus the <a> photos called <b>), or <class>_spoken
    (the real <class> photos the voice says, at the version's speak thresholds)."""
    if name == "accuracy":
        return accuracy_score(true, pred)
    if name == "macro_f1":
        # why macro F1 for rooms: every class counts the same, so the small elevator class is not forgotten
        return f1_score(true, pred, labels=sorted(set(true)), average="macro", zero_division=0)
    if name.startswith("recall_") and name[7:] in classes:
        return recall_score(true, pred, labels=[name[7:]], average="macro", zero_division=0)
    if name.startswith("fewer_") and "_as_" in name:
        a, b = name[6:].split("_as_")
        return -int(((true == a) & (pred == b)).sum())
    if name.endswith("_spoken") and name[:-7] in classes:
        # why count what the voice SAYS: for the wearer only a spoken "stairs going down" is worth something
        return int(((true == name[:-7]) & (said == name[:-7])).sum())
    sys.exit(f"config/train.yaml choose_by: unknown score '{name}'")


def net_probs(model, photos):
    """Class probabilities (softmax) of the fine-tuned model for every photo, in batches of 32."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(photos), 32):
            x = torch.stack([EVAL_TRANSFORM(p) for p in photos[i:i + 32]])
            out.append(torch.softmax(model(x), dim=1).numpy())
    return np.concatenate(out)


def target_of(targets, c):
    """The precision a spoken class c must reach: targets is one number for all classes, or
    {"default": number, <class>: number} (speak_min_precision in config/train.yaml)."""
    return targets.get(c, targets["default"]) if isinstance(targets, dict) else targets


def speak_settings(p, labels, is_qu, classes, targets):
    """The speak threshold of every class the voice can say, and what the voice does with the held-out
    photos at these thresholds (all of them, and the QU photos alone)."""
    thresholds = {c: speak_threshold(p, labels, classes, c, target_of(targets, c))
                  for c in classes if c not in NEVER_SAID}
    return thresholds, {"all held-out photos": speak_report(p, labels, classes, thresholds),
                        "QU held-out photos": speak_report(p[is_qu], labels[is_qu], classes, thresholds)}


def speak_table(p, labels, is_qu, classes, table_targets):
    """The speak thresholds and what the voice does with them, at each precision target of table_targets
    (the same target for every class): the threshold table of the report."""
    out = {}
    for t in table_targets:
        thresholds, report = speak_settings(p, labels, is_qu, classes, t)
        out[str(t)] = {"thresholds": thresholds, "report": report}
    return out


def print_speak(out):
    """The speak thresholds as lines for config/app.yaml, how many real photos stay silent, and the table."""
    say(f"speak thresholds (a spoken message right on at least {out['speak_min_precision']} of the held-out photos);"
        f" put them in config/app.yaml under speak_min_prob:")
    for c, t in out["speak_thresholds"].items():
        say(f"  {c}: {t}")
    for part, report in out["speak_on_held_out"].items():
        say(f"{part}: " + "; ".join(f"{c} {r['spoken_right']} of {r['real']} spoken, {r['silent']} silent, "
                                    f"{r['spoken_as_other_class']} as another class (precision {r['precision']})"
                                    for c, r in report.items()))
    say("\nthreshold table (kept version): class | target | threshold | all held-out: real / said right / missed "
        "/ false alarms / precision | QU held-out: the same")
    for t, entry in out["speak_table"].items():
        for c, threshold in entry["thresholds"].items():
            cells = []
            for part in ("all held-out photos", "QU held-out photos"):
                r = entry["report"][part][c]
                cells.append(f"{r['real']} / {r['spoken_right']} / {r['real'] - r['spoken_right']} / "
                             f"{r['spoken'] - r['spoken_right']} / {r['precision']}")
            say(f"  {c} | {t} | {threshold} | {cells[0]} | {cells[1]}")


def key(name):
    """The name of a version in data/processed/<head>_cv_probs.npz ("fine-tuned now, QU 3" -> "fine_tuned_now_QU_3")"""
    return re.sub(r"[^A-Za-z0-9+]+", "_", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    parser.add_argument("--thresholds-only", action="store_true",
                        help="only the speak thresholds again, from the saved held-out probabilities")
    parser.add_argument("--reuse-finetuned", action="store_true",
                        help="score the fine-tuned versions of the last full run again instead of training them")
    args = parser.parse_args()
    head = args.head
    # the settings: config/train.yaml (training, choosing) and config/data.yaml (seed, val share)
    cfg = load_config("train")
    data_cfg = load_config("data")
    seed = data_cfg["seed"]
    classes = HEAD_CLASSES[head]
    choose_by = cfg["choose_by"][head]              # the scores that rank the versions, in order
    targets = cfg["speak_min_precision"]            # how often a spoken message must be right
    choice_path = ROOT / "results" / f"{head}_choice.json"

    # train + val photos (public and QU train); the test sets and the QU "final" places stay out
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    idx = [i for i, r in enumerate(manifest) if r["split"] in ("train", "val")]   # their rows in the manifest
    # why only train + val: whoever chooses with the test photos gets a score that is too good
    rows = [manifest[i] for i in idx]
    labels = np.array([r["label"] for r in rows])   # the true class of every photo
    is_qu = np.array([r["source"] == "qu" for r in rows])   # our QU photos, scored apart too

    # the saved held-out probabilities of the last run, only if made on the same train + val photos (= same folds)
    def last_run():
        """The last full run: its choice JSON and its saved held-out probabilities; stops if the photos differ."""
        old, saved = json.loads(choice_path.read_text()), np.load(PROCESSED / f"{head}_cv_probs.npz")
        # same photo set (train_val_id) and the same rows in the same order, else the folds would not match
        if old["train_val_id"] != train_val_id(manifest) or list(saved["paths"]) != [r["path"] for r in rows]:
            sys.exit("the saved cross-validation was made on other train / val photos: run without "
                     "--thresholds-only / --reuse-finetuned")
        return old, saved

    # --thresholds-only: the saved held-out probabilities of the kept version
    if args.thresholds_only:
        out, saved = last_run()
        p = saved[key(out["kept_version"])]         # held-out probabilities of the kept version
        # new thresholds from the current speak_min_precision, written into the same choice file
        out["speak_min_precision"] = targets
        out["speak_thresholds"], out["speak_on_held_out"] = speak_settings(p, labels, is_qu, classes, targets)
        out["speak_table"] = speak_table(p, labels, is_qu, classes, cfg["speak_table_targets"])
        choice_path.write_text(json.dumps(out, indent=2))
        print_speak(out)
        sys.exit(0)
    # --reuse-finetuned: load the last run now, so a mismatch stops the script before any training
    old_run = last_run() if args.reuse_finetuned else None

    options = cfg["finetune_options"].get(head) or {}   # fine-tuning options to try (only stairs has some)
    say(f"{head}: {len(rows)} train + val photos ({is_qu.sum()} QU), {cfg['cv_folds']} folds, SVMs {cfg['svm_models']}, "
        f"QU weights {cfg['qu_weights']}, fine-tuning options {list(options)}"
        f"{' (reused from the last run)' if old_run else ''}, choose by {choose_by}")
    for r, i in zip(rows, range(len(rows))):
        r["i"] = i                                   # row number, to find the photo again after oversampling

    # the folds, and the inner train / val split of every fold (about 10 % val)
    splits = []
    for fit, held in folds(rows, cfg["cv_folds"], seed):
        # the first of 10 folds (1 / val_fraction_of_train) of the fit rows = about 10 % val, groups kept whole
        # why an inner val split: kernel and C must not be chosen on the held-out fold that gives the score
        inner_train, inner_val = folds([rows[i] for i in fit], round(1 / data_cfg["val_fraction_of_train"]), seed)[0]
        splits.append((fit[inner_train], fit[inner_val], held))   # back to row numbers of `rows`
    t_start = time.time()
    probs, info, scores = {}, {}, {}                # per version name: held-out probabilities, how trained, scores

    def evaluate(name, p):
        """The scores of one version, on all held-out photos and on the QU ones alone."""
        pred = np.array(classes)[p.argmax(1)]       # top class of every photo
        thresholds, report = speak_settings(p, labels, is_qu, classes, targets)
        said = spoken(p, classes, thresholds)       # what the voice would say for every photo (or SILENT)
        # rank / rank_on_qu: the choose_by scores that compare the versions; the rest is for the report
        scores[name] = {
            "rank": [round(float(score(n, labels, pred, said, classes)), 4) for n in choose_by],
            "rank_on_qu": [round(float(score(n, labels[is_qu], pred[is_qu], said[is_qu], classes)), 4) for n in choose_by],
            "accuracy": round(score("accuracy", labels, pred, said, classes), 4),
            "accuracy_on_qu": round(score("accuracy", labels[is_qu], pred[is_qu], said[is_qu], classes), 4),
            "macro_f1": round(score("macro_f1", labels, pred, said, classes), 4),
            "recall": {c: round(score("recall_" + c, labels, pred, said, classes), 4) for c in classes},
            "recall_on_qu": {c: round(score("recall_" + c, labels[is_qu], pred[is_qu], said[is_qu], classes), 4)
                             for c in classes},
            "speak_thresholds": thresholds, "speak_on_held_out": report,
            "confusion": confusion_matrix(labels, pred, labels=classes).tolist(),
            "confusion_on_qu": confusion_matrix(labels[is_qu], pred[is_qu], labels=classes).tolist()}
        say(f"{name}: rank {scores[name]['rank']} | on QU {scores[name]['rank_on_qu']} "
            f"({info[name]['minutes']} min)")

    # every SVM with every QU weight (fast once the frozen features are cached)
    for model in cfg["svm_models"]:
        X = SVM_FEATURES[model](head, [r["path"] for r in manifest])[idx]   # frozen features (cache of the manifest)
        for w in cfg["qu_weights"]:
            name, t0 = f"{model}, QU {w}", time.time()
            # filled fold by fold: every photo gets its probabilities from the fold in which it was held out
            probs[name], info[name] = np.zeros((len(rows), len(classes))), {"model": model, "qu_weight": w, "folds": []}
            for tr, va, held in splits:
                tr_w = np.array([r["i"] for r in oversample_qu([rows[i] for i in tr], w)])   # QU photos w times
                # the inner val split picks kernel and C (no log lines: too many for the terminal)
                # only the fold's own training photos are used here; the held-out
                # photos are predicted in the next line
                svm, kernel, C, _, _ = train_svm(X[tr_w], labels[tr_w], X[va], labels[va], cfg, log=lambda text: None)
                probs[name][held] = svm_probs(svm, X[held], classes)
                info[name]["folds"].append(f"{kernel}, C={C}")   # what each fold chose, for the JSON
            info[name]["minutes"] = round((time.time() - t0) / 60, 1)
            evaluate(name, probs[name])

    def cross_validate(name, settings, w):
        """One fine-tuned version (config/train.yaml changed by `settings`) over all folds."""
        run_cfg, t0 = {**cfg, **settings}, time.time()   # config/train.yaml with the option's settings on top
        probs[name] = np.zeros((len(rows), len(classes)))
        info[name] = {"model": "fine-tuned", "qu_weight": w, "settings": settings, "folds": []}
        for k, (tr, va, held) in enumerate(splits, start=1):
            say(f"\n== {name}: fold {k} / {len(splits)}, train {len(tr)} ({is_qu[tr].sum()} QU), val {len(va)}, "
                f"held out {len(held)} ({is_qu[held].sum()} QU) ==")
            tr_w = np.array([r["i"] for r in oversample_qu([rows[i] for i in tr], w)])   # QU photos w times
            # train on the fold's training rows, early stopping on its inner val split, then predict the held-out fold
            model, best_epoch, _, history, _ = finetune(
                [photos[i] for i in tr_w], [classes.index(labels[i]) for i in tr_w],
                [photos[i] for i in va], [classes.index(labels[i]) for i in va], classes, run_cfg, seed)
            probs[name][held] = net_probs(model, [photos[i] for i in held])
            info[name]["folds"].append({"best_epoch": best_epoch, "epochs_run": len(history)})
        info[name]["minutes"] = round((time.time() - t0) / 60, 1)
        evaluate(name, probs[name])

    w_opt = cfg["options_qu_weight"]                # the QU weight of the option versions
    if old_run:
        # --reuse-finetuned: the fine-tuned versions of the last full run, scored again (same folds, same photos)
        old, saved = old_run
        for name, version in old["versions"].items():
            if version["model"] == "fine-tuned":
                probs[name], info[name] = saved[key(name)], {**version, "reused": True}
                evaluate(name, probs[name])
        better = old["options_better_than_now"]
    else:
        # fine-tuned "now" with every QU weight, then each option (one setting changed), then the better ones together
        photos = load_photos(rows)                  # every photo opened once, in memory (cross_validate uses them)
        for w in cfg["qu_weights"]:
            cross_validate(f"fine-tuned now, QU {w}", {}, w)
        better = []
        for option, settings in options.items():
            cross_validate(f"fine-tuned {option}, QU {w_opt}", settings, w_opt)
            # lists compare score by score: the first score decides, the next one only on a tie
            if (scores[f"fine-tuned {option}, QU {w_opt}"]["rank_on_qu"]
                    > scores[f"fine-tuned now, QU {w_opt}"]["rank_on_qu"]):
                better.append(option)
        if len(better) >= 2:
            together = {k: v for option in better for k, v in options[option].items()}   # all their settings at once
            cross_validate(f"fine-tuned {'+'.join(better)}, QU {w_opt}", together, w_opt)

    # (1)+(2) per model the best version on the QU held-out photos (a tie keeps the earlier one)
    best = {}
    for name in scores:                              # in the order they were trained
        m = info[name]["model"]
        # why decide on the QU photos: they come from the hat camera, so they are the nearest to the real use
        if m not in best or scores[name]["rank_on_qu"] > scores[best[m]]["rank_on_qu"]:
            best[m] = name
    # (3) the best model on all held-out photos (a tie keeps the earlier, simpler one)
    kept = None
    for m in best:
        # why ">": on a tie the earlier, simpler model stays
        if kept is None or scores[best[m]]["rank"] > scores[best[kept]]["rank"]:
            kept = m
    # everything for results/<head>_choice.json (15 to 19 and the app read it)
    out = {"kept": kept, "kept_version": best[kept],
           "qu_weight": {m: info[best[m]]["qu_weight"] for m in best},
           "best_version_per_model": best,
           "finetune_version": best["fine-tuned"], "finetune_settings": info[best["fine-tuned"]]["settings"],
           "options_better_than_now": better, "choose_by": choose_by, "folds": cfg["cv_folds"],
           "photos": len(rows), "qu_photos": int(is_qu.sum()), "train_val_id": train_val_id(manifest),
           "speak_min_precision": targets,
           "speak_thresholds": scores[best[kept]]["speak_thresholds"],
           "speak_on_held_out": scores[best[kept]]["speak_on_held_out"],
           "speak_table": speak_table(probs[best[kept]], labels, is_qu, classes, cfg["speak_table_targets"]),
           "minutes": round((time.time() - t_start) / 60, 1), "scores": scores, "versions": info}
    # the held-out probabilities of every version, for --thresholds-only and --reuse-finetuned later
    np.savez(PROCESSED / f"{head}_cv_probs.npz", paths=np.array([r["path"] for r in rows]), labels=labels,
             **{key(name): p for name, p in probs.items()})
    choice_path.write_text(json.dumps(out, indent=2))

    # summary: one line per version, then the kept model and the speak thresholds for config/app.yaml
    say("")
    for name, s in scores.items():
        say(f"{name:40s} rank {s['rank']} | on QU {s['rank_on_qu']} | accuracy {s['accuracy']:.3f} "
            f"(QU {s['accuracy_on_qu']:.3f}), macro F1 {s['macro_f1']:.3f}")
    say(f"options better than now on QU: {better}; best per model: {best}; kept: {kept} ({best[kept]})")
    print_speak(out)
    say(f"{out['minutes']:.0f} min; wrote results/{head}_choice.json and data/processed/{head}_cv_probs.npz")
