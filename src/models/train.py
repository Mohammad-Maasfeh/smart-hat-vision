"""Training code shared by scripts 14 (5-fold cross-validation), 15 (SVM) and 16 (fine-tuning), so the
cross-validation trains both models exactly like the real training runs. Settings: config/train.yaml."""
import time
import cv2
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from PIL import Image
from torchvision.transforms import v2 as T

from src.models import backbone
from src.models.features import EVAL_TRANSFORM, MEAN, STD, cached_features, load_resnet18, open_photo

# the SVM models and their frozen features: model -> function (head, photo paths) -> one row of features per photo
SVM_FEATURES = {"ResNet-18 SVM": cached_features,          # ImageNet ResNet-18, 512 features (PyTorch)
                "DINOv2 SVM": backbone.cached_features}     # DINOv2 ViT-S/14, 384 features (ONNX, as in the app)


def motion_blur(img, p=0.3, longest=11):
    """With probability p: smear the photo along one random direction (a line kernel of 5 to `longest`
    pixels), like a picture taken while walking. Uses the torch random numbers, so a seed repeats it."""
    if float(torch.rand(1)) >= p:
        return img
    length = int(torch.randint(5, longest + 1, (1,)))
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0 / length                          # a horizontal line ...
    turn = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), float(torch.rand(1)) * 180, 1.0)
    kernel = cv2.warpAffine(kernel, turn, (length, length))         # ... turned to a random direction
    kernel /= kernel.sum()
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, kernel))


BASIC_TRANSFORM = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True),   # a random part of the photo
    T.RandomHorizontalFlip(),                                     # mirror: up stays up
    T.RandomRotation(10),                                         # head tilted a little
    T.ColorJitter(brightness=0.3, contrast=0.3),                  # other light
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),  # slight blur (walking, focus)
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])

# stronger, like the hat camera: nearer / partial views, the head turned or tilted, dim stairwells, walking
HAT_TRANSFORM = T.Compose([
    T.RandomResizedCrop(224, scale=(0.35, 1.0), antialias=True),  # random crop and zoom (down to 35 % of the photo)
    T.RandomHorizontalFlip(),                                     # mirror: up stays up
    T.RandomPerspective(distortion_scale=0.2, p=0.5),             # small perspective change (head turned / tilted)
    T.RandomRotation(10),                                         # head tilted a little
    T.ColorJitter(brightness=0.5, contrast=0.4, saturation=0.3),  # dim stairwells, bright windows
    motion_blur,                                                  # smeared while walking
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
TRAIN_TRANSFORMS = {"basic": BASIC_TRANSFORM, "hat": HAT_TRANSFORM}   # config/train.yaml: augment


def say(text):
    """print at once, also when the output goes to a log file"""
    print(text, flush=True)


def train_svm(X_train, y_train, X_val, y_val, cfg, log=say):
    """Try every kernel x C of the config (scaling first, class_weight="balanced"), trained on train,
    scored on val. Returns (best model, kernel, C, val accuracy, all results); ties keep the earlier
    (simpler) one."""
    results, best = [], None
    for kernel in cfg["svm_kernels"]:
        for C in cfg["svm_C"]:
            # why StandardScaler: an SVM compares distances; without it features with big numbers would count more.
            # why class_weight="balanced": "down" is rare (121 public train photos, "up" 354); without it the SVM
            # could ignore "down" and still look good, and "down" is the dangerous class
            model = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, class_weight="balanced"))
            model.fit(X_train, y_train)
            # why score on val: a strong SVM is always good on the photos it learned; only new photos tell the truth
            val_acc = float((model.predict(X_val) == y_val).mean())
            results.append({"kernel": kernel, "C": C, "val_accuracy": round(val_acc, 4)})
            log(f"  {kernel:6s} C={C:<6} val accuracy {val_acc:.3f}")
            # why ">" and not ">=": on a tie the earlier, simpler setting stays (linear before RBF, small C first)
            if best is None or val_acc > best[0]:
                best = (val_acc, kernel, C, model)
    val_acc, kernel, C, model = best
    return model, kernel, C, val_acc, results


def oversample_qu(rows, weight):
    """The rows with every QU photo (our hat-camera photos) repeated `weight` times in total: weight 3 = the
    QU photos count 3 times in training (oversampling). Weight 1 = unchanged."""
    # why repeat QU photos: we have few of them, but the hat camera is what the user really wears
    return rows + [r for r in rows if r["source"] == "qu"] * (weight - 1)


def load_photos(rows):
    """All photos of a split in memory, shrunk to 320 px (augmenting small photos is fast)."""
    photos = []
    for r in rows:
        im = open_photo(r["path"])
        im.thumbnail((320, 320))
        photos.append(im)
    return photos


def class_weights(labels, n_classes):
    """All train photos / (number of classes x photos of the class): rare classes count more in the loss."""
    # a class with half as many photos gets twice the weight, so every class counts the same in the loss
    counts = np.bincount(labels, minlength=n_classes)
    return len(labels) / (n_classes * counts)


def set_mode(model, train, cfg):
    """Train mode only for the layers that learn; frozen layers keep their ImageNet batch-norm statistics."""
    # why frozen layers stay in eval mode: their batch-norm numbers come from ImageNet and must not change
    model.eval()
    if train:
        for name in cfg["train_layers"]:
            getattr(model, name).train()


def run_epoch(model, photos, labels, train, optimizer, loss_fn, rng, cfg):
    """One pass over the photos in batches. Returns (mean loss, accuracy)."""
    set_mode(model, train, cfg)
    order = rng.permutation(len(photos)) if train else np.arange(len(photos))
    transform = TRAIN_TRANSFORMS[cfg["augment"]] if train else EVAL_TRANSFORM
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(train):
        for i in range(0, len(order), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            x = torch.stack([transform(photos[k]) for k in idx])
            y = torch.tensor([labels[k] for k in idx])
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (out.argmax(1) == y).sum().item()
    return total_loss / len(photos), correct / len(photos)


def finetune(train_photos, train_labels, val_photos, val_labels, classes, cfg, seed, max_minutes=None, log=say):
    """Fine-tune ResNet-18 (ImageNet): new last layer, only cfg["train_layers"] learn, class weights in the
    loss (times cfg["extra_class_weight"], e.g. {down: 2}), augmentation cfg["augment"] (basic / hat), AdamW,
    at most cfg["epochs"] epochs with early stopping (cfg["stop_on"]): on val accuracy (a tie: the lower val loss
    wins, so a later, better-trained epoch is kept instead of the first one), or on val loss. Epoch 1 is timed:
    with max_minutes, a run that would take longer stops (SystemExit, nothing saved).
    Returns (model with the weights of the best epoch, best epoch, best val accuracy, history, class weights)."""
    torch.manual_seed(seed)                          # same start every time
    rng = np.random.default_rng(seed)                # the shuffled order of the train photos in every epoch
    # class weights: rare classes count more in the loss; extra_class_weight lets a class (e.g. down) count even more
    n_classes = len(classes)
    weights = class_weights(train_labels, n_classes) * np.array(
        [cfg["extra_class_weight"].get(c, 1.0) for c in classes])

    # ResNet-18 with a new last layer; only train_layers learn
    model = load_resnet18()
    model.fc = torch.nn.Linear(512, n_classes)       # 512 features in, one score per class out
    # a weight learns only if its layer (first part of its name: "layer4.0.conv1.weight" -> "layer4") is in train_layers
    for name, p in model.named_parameters():
        p.requires_grad = name.split(".")[0] in cfg["train_layers"]
    learn = [p for p in model.parameters() if p.requires_grad]
    log(f"learning {sum(p.numel() for p in learn):,} of {sum(p.numel() for p in model.parameters()):,} weights")
    # AdamW changes only the learning weights; the loss counts each class with its class weight
    optimizer = torch.optim.AdamW(learn, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    # the best epoch so far (val accuracy, val loss, a copy of its weights, its number) and epochs since it got better
    history, best_acc, best_loss, best_state, best_epoch, waited = [], -1.0, 1e9, None, 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        # one epoch: learn on the train photos (shuffled, augmented), then score the val photos (no learning)
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_photos, train_labels, True, optimizer, loss_fn, rng, cfg)
        val_loss, val_acc = run_epoch(model, val_photos, val_labels, False, None, loss_fn, rng, cfg)
        secs = time.time() - t0
        # keep this epoch's numbers (16 saves them and draws the learning curves) and print them
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
                        "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4), "seconds": round(secs, 1)})
        log(f"epoch {epoch:2d}: train loss {train_loss:.3f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.3f} acc {val_acc:.3f} | {secs:.0f} s")

        # the timing rule: after epoch 1, estimate the whole run and stop if it is too long
        if epoch == 1:
            estimate = secs * cfg["epochs"] / 60
            log(f"epoch 1 took {secs:.0f} s -> {cfg['epochs']} epochs would take about {estimate:.0f} min")
            if max_minutes is not None and estimate > max_minutes:
                raise SystemExit(f"STOP: more than {max_minutes} min. Nothing saved.")

        # early stopping (val accuracy, tie: lower val loss; or val loss); keep the weights of the best epoch
        if cfg["stop_on"] == "val_loss":
            better = val_loss < best_loss
        else:
            # why early stopping: after some epochs the network only learns the training photos by heart (overfitting)
            better = val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
        if better:
            best_acc, best_loss, best_epoch, waited = val_acc, val_loss, epoch, 0
            # a COPY of the weights (clone): the model's own weights keep changing in the next epochs
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1                              # one more epoch without a better score
            if waited >= cfg["patience"]:
                log(f"early stop: no better {cfg['stop_on'].replace('_', ' ')} for {cfg['patience']} epochs")
                break

    # back to the weights of the best epoch (not the last one)
    model.load_state_dict(best_state)
    return model, best_epoch, best_acc, history, weights


def svm_probs(svm, X, classes):
    """SVM "probabilities": softmax of its decision scores (a relative score, not calibrated), one column per
    class in the order of `classes` (the SVM itself keeps its classes in alphabetical order)."""
    # why softmax of the scores: the app needs numbers it can average over time; the best class stays the best
    scores = svm.decision_function(X)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    return probs[:, [list(svm.classes_).index(c) for c in classes]]


SILENT = "-"                                         # the voice says nothing


def spoken(probs, classes, thresholds):
    """What the voice says for each photo (one row of probabilities per photo): the top class when its
    probability is at least that class's threshold, else SILENT. thresholds = {class: t}; a class without a
    threshold (stairs "none", place "other") or with t = None is never said. The live app does the same with
    the probabilities averaged over its time window (src/app/decide.py)."""
    top = np.array(classes)[probs.argmax(1)]
    t = np.array([np.inf if thresholds.get(c) is None else thresholds[c] for c in top])
    return np.where(probs.max(1) >= t, top, SILENT)


def speak_threshold(probs, true, classes, c, target):
    """The smallest threshold t (in steps of 0.001) for class c such that a SPOKEN c (c is the top class and
    P(c) >= t) is right on at least `target` of these photos (the held-out predictions of the cross-validation).
    None when no threshold reaches the target (then c is never said)."""
    i = classes.index(c)
    top = probs.argmax(1) == i
    # why the SMALLEST threshold that is safe enough: then the voice stays silent as rarely as possible
    for t in np.round(np.arange(0, 1.0005, 0.001), 3):
        said = top & (probs[:, i] >= t)
        if said.any() and (true[said] == c).mean() >= target:
            return float(t)
    return None


def speak_report(probs, true, classes, thresholds):
    """Per class with a threshold: the real photos of the class and what the voice does with them (right /
    another class / silent), and how often a spoken message of this class is right (precision)."""
    said = spoken(probs, classes, thresholds)
    out = {}
    for c in classes:
        if thresholds.get(c) is None and c not in thresholds:
            continue
        real = true == c
        out[c] = {"threshold": thresholds[c], "real": int(real.sum()), "spoken_right": int((real & (said == c)).sum()),
                  "spoken_as_other_class": int((real & (said != c) & (said != SILENT)).sum()),
                  "silent": int((real & (said == SILENT)).sum()), "spoken": int((said == c).sum()),
                  "precision": round(float((true[said == c] == c).mean()), 4) if (said == c).any() else None}
    return out
