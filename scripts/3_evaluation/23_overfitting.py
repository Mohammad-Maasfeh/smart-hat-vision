"""
Overfitting checks (2026-11-19) for Version C (hand-made features + SVM) and DINOv2 + SVM (the app's model),
both heads. Nothing is changed: the SVMs below are trained again in memory only, with the settings of the final
models (features, kernel, C, QU weight: results/<head>_svm_dinov2.json, results/<head>_version_c.json).
  a. three scores side by side: train accuracy (the final SVM on its own train photos), cross-validation accuracy
     (the held-out folds of 14 / 21: photos it was not trained on) and test accuracy (public, QU, combined);
     a gap of more than overfit_gap_points (10) between train and a test accuracy is flagged
  b. learning curve: trained on 25 / 50 / 75 / 100 % of the train split (stratified by class; 3 different random
     parts each, averaged), the same test sets -> results/learning_curve_<head>.png
  c. shuffled-labels test: the train labels shuffled, the SVM trained again (100 times): the test accuracy must fall
     to chance: balanced accuracy (the mean of the per-class accuracies) about 1/3 for stairs, 1/6 for rooms. More
     than 10 points above chance means that something leaks: the script says so and ends with an error
  d. leak check: no near-copy group (dup_group), Mendeley WhatsApp series or QU place in train (+ val) AND test
     (also counted, but not a rule of the data set: phone photo series of the same day, IMG_<date>_<time>);
     the closest train / test pair per head, by DINOv2 and ResNet-18 feature cosine and by perceptual hash (also
     mirrored) -> results/closest_pairs.jpg; the near-copy rules of the data set are phash <= 4 or ResNet-18
     cosine >= 0.95
  -> results/overfitting.json (all numbers)

Run after 14, 15, 17 and 21: python scripts/3_evaluation/23_overfitting.py
"""
import re
import sys
import json
from pathlib import Path
import cv2
import imagehash
import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, split_group  # noqa: E402
from src.models import backbone, version_c          # noqa: E402
from src.models.features import cached_features as resnet_features  # noqa: E402
from src.models.heads import svm_file               # noqa: E402
from src.models.train import oversample_qu          # noqa: E402

RESULTS = ROOT / "results"
PHONE = r"(?:IMG|PXL|DSC)_(\d{8})_\d{6}"          # a phone camera's file name: the day it was taken


def svm(kernel, C):
    """The same SVM as train_svm in src/models/train.py (scaling first, class weights), with a fixed kernel and C."""
    return make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, class_weight="balanced"))


def the_models(head, manifest):
    """The two models to check: {name: features of every photo, kernel, C, QU weight, final SVM, CV accuracy}."""
    paths = [r["path"] for r in manifest]
    choice = json.loads((RESULTS / f"{head}_choice.json").read_text())
    dino_cv = choice["scores"][choice["best_version_per_model"]["DINOv2 SVM"]]
    dino = json.loads((RESULTS / f"{head}_svm_dinov2.json").read_text())
    vc = json.loads((RESULTS / f"{head}_version_c.json").read_text())
    vc_cv = vc["cross_validation"][vc["kept_version"]]
    return {
        "Version C": {"X": version_c.cached_features(head, paths)[vc["setting"]], "kernel": vc["final_svm"]["kernel"],
                      "C": vc["final_svm"]["C"], "qu_weight": vc["qu_weight"],
                      "final": joblib.load(ROOT / "models" / f"{head}_svm_version_c.joblib")["model"],
                      "cv": vc_cv},
        "DINOv2 SVM": {"X": backbone.cached_features(head, paths), "kernel": dino["best"]["kernel"],
                       "C": dino["best"]["C"], "qu_weight": dino["qu_weight"],
                       "final": joblib.load(svm_file(head, "DINOv2 SVM"))["model"], "cv": dino_cv}}


def answers(model, X):
    """The answer of the SVM for every photo: the class with the highest decision score, the same rule as the app,
    14, 17 and 21 (svm_probs; SVC.predict votes class against class and can differ on a close photo)."""
    # why not model.predict: it lets the classes vote against each other and can differ from what the app says
    return model.classes_[model.decision_function(X).argmax(axis=1)]


def accuracies(model, X, y, sets):
    """Accuracy on each photo set {name: row numbers}."""
    pred = answers(model, X)
    return {s: round(float(accuracy_score(y[ix], pred[ix])), 4) for s, ix in sets.items()}


def stratified_part(rows_idx, y, fraction, rng):
    """A random part (fraction) of the photos rows_idx, the same fraction of every class."""
    part = []
    for c in np.unique(y[rows_idx]):
        mine = rows_idx[y[rows_idx] == c]
        part += list(rng.choice(mine, size=max(1, round(fraction * len(mine))), replace=False))
    return np.array(sorted(part))


def with_qu_weight(part, manifest, w):
    """The row numbers of a training part with every QU photo counted w times (as in training)."""
    return np.array([r["i"] for r in oversample_qu([manifest[i] for i in part], w)])


def phash_both(path):
    """Perceptual hash of a photo and of its mirror image (the data set's near-copy rule checks both)."""
    img = Image.open(ROOT / path).convert("RGB")
    return imagehash.phash(img), imagehash.phash(img.transpose(Image.FLIP_LEFT_RIGHT))


def leak_check(head, manifest, train_idx, test_idx):
    """d. Shared groups between train (+ val) and test, and the closest train / test pair by three measures."""
    def keys(kind, idx):
        """The names of the groups of one kind that the photos idx belong to, e.g. the dup_group ids or QU places."""
        out = set()
        for i in idx:
            r = manifest[i]
            if kind == "split group":
                out.add(split_group(r))
            elif kind == "near-copy group (dup_group)":
                out.add(r["dup_group"])
            elif kind == "WhatsApp series" and re.search(r"IMG-(\d{8})-WA\d+", r["path"]):
                out.add(re.search(r"IMG-(\d{8})-WA\d+", r["path"]).group(1))   # the date in the WhatsApp file name
            elif kind == "phone photo series (IMG_<date>_<time>, not a rule)" and re.search(PHONE, r["path"]):
                out.add(re.search(PHONE, r["path"]).group(1))   # the same day's photos of one phone camera
            elif kind == "QU place" and r["source"] == "qu":
                out.add(r["place"])
        return out
    # the groups found on both sides (train + val AND test); every list should be empty
    shared = {kind: sorted(keys(kind, train_idx) & keys(kind, test_idx))
              for kind in ("split group", "near-copy group (dup_group)", "WhatsApp series", "QU place",
                           "phone photo series (IMG_<date>_<time>, not a rule)")}

    # the closest train / test pair by feature cosine, with DINOv2 and with ResNet-18 features
    paths = [r["path"] for r in manifest]
    closest = {}
    for name, X in (("DINOv2 cosine", backbone.cached_features(head, paths)),
                    ("ResNet-18 cosine", resnet_features(head, paths))):
        # why look for the closest pair: if even the closest train and test photos are different, no copy is in both
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)   # length 1: a dot product is the cosine
        sim = Xn[test_idx] @ Xn[train_idx].T          # every test photo against every train photo
        t, k = np.unravel_index(np.argmax(sim), sim.shape)   # row (test) and column (train) of the highest cosine
        closest[name] = {"value": round(float(sim[t, k]), 4), "test": paths[test_idx[t]],
                         "train": paths[train_idx[k]], "test_label": manifest[test_idx[t]]["label"],
                         "train_label": manifest[train_idx[k]]["label"]}
        if name == "ResNet-18 cosine":              # how many test photos break the data set's 0.95 rule
            closest[name]["test photos at or above 0.95"] = int((sim.max(axis=1) >= 0.95).sum())
    # the closest pair by perceptual hash: fewest differing bits, the train photo also mirrored
    hashes = {i: phash_both(paths[i]) for i in list(train_idx) + list(test_idx)}
    best, near = None, 0                            # best = (distance, test row, train row); near = count <= 4
    for t in test_idx:
        d = min(min(hashes[t][0] - hashes[k][0], hashes[t][0] - hashes[k][1]) for k in train_idx)
        near += d <= 4                              # the data set's phash rule
        if best is None or d < best[0]:             # a new closest pair: find which train photo it was
            best = (d, t, min(train_idx, key=lambda k: min(hashes[t][0] - hashes[k][0], hashes[t][0] - hashes[k][1])))
    closest["perceptual hash distance (also mirrored)"] = {
        "value": int(best[0]), "test": paths[best[1]], "train": paths[best[2]],
        "test_label": manifest[best[1]]["label"], "train_label": manifest[best[2]]["label"],
        "test photos at or below 4": int(near)}
    return {"shared between train + val and test": shared, "closest pairs": closest}


if __name__ == "__main__":
    cfg, seed = load_config("train"), load_config("data")["seed"]
    out, figures_pairs = {}, []                     # all numbers for overfitting.json; the pairs for the picture
    for head in HEAD_CLASSES:
        classes = HEAD_CLASSES[head]
        manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
        for i, r in enumerate(manifest):
            r["i"] = i                              # row number, found again after oversampling (with_qu_weight)
        # the true class, split and QU flag of every photo, as arrays
        y = np.array([r["label"] for r in manifest])
        split, is_qu = np.array([r["split"] for r in manifest]), np.array([r["source"] == "qu" for r in manifest])
        # the photo sets: the train split, and the test sets public / QU / both (the QU "final" split is never used)
        train_idx = np.nonzero(split == "train")[0]
        sets = {"public test": np.nonzero((split == "test") & ~is_qu)[0], "QU test": np.nonzero((split == "test") & is_qu)[0]}
        sets["combined test"] = np.concatenate([sets["public test"], sets["QU test"]])
        out[head] = {}
        for name, m in the_models(head, manifest).items():   # Version C and DINOv2 + SVM
            X = m["X"]                              # the features of every photo of the manifest
            # a. train / cross-validation / test accuracy; flag a train - test gap above overfit_gap_points
            train_acc = accuracies(m["final"], X, y, {"train": train_idx})["train"]
            test_acc = accuracies(m["final"], X, y, sets)
            # why the gap: a model that is much better on its own training photos than on
            # new ones has learned them by heart
            gaps = {s: round(100 * (train_acc - a), 1) for s, a in test_acc.items() if s != "combined test"}   # points
            # all numbers of check a., for the JSON
            a = {"train": train_acc, "cross-validation (all held-out)": m["cv"]["accuracy"],
                 "cross-validation (QU held-out)": m["cv"]["accuracy_on_qu"], **test_acc,
                 "gap train - test, points": gaps,
                 "flag (gap > %d points)" % cfg["overfit_gap_points"]: any(g > cfg["overfit_gap_points"]
                                                                           for g in gaps.values())}
            print(f"{head}, {name}: train {train_acc:.3f}, CV {m['cv']['accuracy']:.3f} (QU {m['cv']['accuracy_on_qu']:.3f}), "
                  f"public test {test_acc['public test']:.3f}, QU test {test_acc['QU test']:.3f}; gaps {gaps}", flush=True)

            # b. learning curve: parts of the train split, same kernel / C / QU weight, the same test sets
            curve = []
            for fraction in cfg["learning_curve_fractions"]:
                runs = []
                for k in range(cfg["learning_curve_repeats"]):
                    # why several random parts: one lucky or unlucky part must not decide, so the mean of 3 is drawn
                    part = stratified_part(train_idx, y, fraction, np.random.default_rng(seed + k))   # seed 42, 43, ...
                    # a new SVM on this part only, QU photos counted as in the final training
                    model = svm(m["kernel"], m["C"]).fit(X[with_qu_weight(part, manifest, m["qu_weight"])],
                                                          y[with_qu_weight(part, manifest, m["qu_weight"])])
                    # accuracy on the photos it learned from, and on the test sets
                    runs.append({"train": accuracies(model, X, y, {"train": part})["train"],
                                 **accuracies(model, X, y, sets)})
                # the mean of the repeats, plus the lowest and highest (the error bars of the figure)
                curve.append({"fraction": fraction, "photos": len(part),
                              **{s: round(float(np.mean([r[s] for r in runs])), 4) for s in runs[0]},
                              "min": {s: min(r[s] for r in runs) for s in runs[0]},
                              "max": {s: max(r[s] for r in runs) for s in runs[0]}})
            print("  learning curve: " + "; ".join(f"{c['photos']} photos: train {c['train']:.2f}, public "
                                                    f"{c['public test']:.2f}, QU {c['QU test']:.2f}" for c in curve))

            # c. shuffled labels: the same SVM on shuffled train labels must fall to chance on the test sets
            shuffled = []
            for k in range(cfg["shuffle_repeats"]):
                # only the train labels are shuffled; the test labels stay true
                y_shuffled = y.copy()
                # why shuffle: with random labels there is nothing to learn; a score above
                # chance would mean that something leaks
                y_shuffled[train_idx] = np.random.default_rng(seed + k).permutation(y[train_idx])
                rows = with_qu_weight(train_idx, manifest, m["qu_weight"])
                pred = answers(svm(m["kernel"], m["C"]).fit(X[rows], y_shuffled[rows]), X)
                result = {}
                for s, ix in sets.items():
                    # chance accuracy for these answers: sum over the classes of (share truly c) x (share said c)
                    true_share = np.array([(y[ix] == c).mean() for c in classes])
                    said_share = np.array([(pred[ix] == c).mean() for c in classes])
                    result[s] = {"accuracy": float(accuracy_score(y[ix], pred[ix])),
                                 "balanced accuracy": float(recall_score(y[ix], pred[ix], labels=sorted(set(y[ix])),
                                                                         average="macro", zero_division=0)),
                                 "chance accuracy for its answers": float(true_share @ said_share)}
                shuffled.append(result)
            # per test set: the mean over all runs, and the lowest / highest balanced accuracy of one run
            c = {s: {**{k2: round(float(np.mean([r[s][k2] for r in shuffled])), 4) for k2 in shuffled[0][s]},
                     "balanced accuracy, lowest / highest run": [round(min(r[s]["balanced accuracy"] for r in shuffled), 3),
                                                                 round(max(r[s]["balanced accuracy"] for r in shuffled), 3)]}
                 for s in sets}
            chance = 1 / len(classes)               # balanced accuracy of pure guessing
            # more than 10 points above chance on shuffled labels: the SVM found a shortcut, so something leaks
            # why balanced accuracy: always saying the biggest class must not look better than guessing
            leak = any(v["balanced accuracy"] > chance + 0.10 for v in c.values())
            print("  shuffled labels: " + "; ".join(f"{s} accuracy {v['accuracy']:.2f} (chance for its answers "
                  f"{v['chance accuracy for its answers']:.2f}), balanced {v['balanced accuracy']:.2f} (chance "
                  f"{chance:.2f})" for s, v in c.items()) + ("  -> LEAK?" if leak else "  -> chance: no leak"))
            # everything about this model, for overfitting.json
            out[head][name] = {"a. train / cross-validation / test": a, "b. learning curve": curve,
                               "c. shuffled labels": {**c, "chance (balanced accuracy)": round(chance, 4),
                                                      "leak": leak},
                               "settings": {k2: m[k2] for k2 in ("kernel", "C", "qu_weight")}}

        # the learning-curve picture: one panel per model, train and test accuracy against the training photos
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, (name, r) in zip(axes, out[head].items()):
            curve = r["b. learning curve"]
            x = [c["photos"] for c in curve]
            for s, style in (("train", "o-"), ("public test", "s-"), ("QU test", "^-")):
                mean = np.array([100 * c[s] for c in curve])
                # error bars: from the lowest run (below the mean) to the highest run (above it)
                err = [mean - [100 * c["min"][s] for c in curve], [100 * c["max"][s] for c in curve] - mean]
                ax.errorbar(x, mean, yerr=err, fmt=style, capsize=3, label=s)
            ax.set(title=f"{name}, {head} head", xlabel="training photos (25 / 50 / 75 / 100 % of the train split)",
                   ylabel="accuracy, %")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / f"learning_curve_{head}.png", dpi=100)
        plt.close(fig)                              # free the figure: one per head

        # d. leak check (train + val against test), and the closest pairs for the picture
        trainval = np.nonzero(np.isin(split, ["train", "val"]))[0]
        out[head]["d. leak check"] = leak_check(head, manifest, trainval, sets["combined test"])
        print(f"  leak check: shared groups {{{', '.join(f'{k}: {len(v)}' for k, v in out[head]['d. leak check']['shared between train + val and test'].items())}}}; "
              + "; ".join(f"closest by {k}: {v['value']} ({v['test_label']} vs {v['train_label']})"
                          for k, v in out[head]["d. leak check"]["closest pairs"].items()), flush=True)
        for k, v in out[head]["d. leak check"]["closest pairs"].items():   # one row of the picture per measure
            figures_pairs.append((f"{head}: closest by {k} = {v['value']}", v))

    # the closest pairs picture: test photo left, train photo right, one row per head and measure
    rows = []
    for title, v in figures_pairs:
        pics = []
        for side in ("test", "train"):
            img = cv2.imread(str(ROOT / v[side]))
            img = cv2.resize(img, (300, 225))
            cv2.putText(img, f"{side}: {v[side + '_label']}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            pics.append(img)
        bar = np.full((24, 600, 3), 255, np.uint8)  # a white title bar above the two photos
        cv2.putText(bar, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows.append(np.vstack([bar, np.hstack(pics)]))
    cv2.imwrite(str(RESULTS / "closest_pairs.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (RESULTS / "overfitting.json").write_text(json.dumps(out, indent=2, default=str))
    print("wrote results/overfitting.json, results/learning_curve_<head>.png, results/closest_pairs.jpg")
    # a leak in any model of any head ends the script with an error (the files are written first)
    if any(r[n]["c. shuffled labels"]["leak"] for r in out.values() for n in r if n != "d. leak check"):
        sys.exit("LEAK? the shuffled-labels test is more than 10 points above chance: stop and look")
