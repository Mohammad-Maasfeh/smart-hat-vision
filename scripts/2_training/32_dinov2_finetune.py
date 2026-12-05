"""
app6: DINOv2 FINE-TUNED + OUR SOFTMAX LAYER (2026-12-05). A comparison for the doctor's question "why DINOv2 features
+ an SVM, and not the network itself, trained to the end?". The hat's app is NOT changed: the new models get their own
names, and app6 (approaches/app6.py) shows them.

WHAT LEARNS AND WHAT STAYS FROZEN
  - DINOv2 ViT-S/14 (the same network as the hat) has 12 blocks and NO classifier of its own: a picture goes in, 384
    numbers come out. We ADD the classifier (class Top below): one linear layer, scores = W x + b (one score per
    class), and softmax, which turns the scores into percentages that add up to 100. No SVM.
  - blocks 1 to 10 stay frozen (Meta's weights); blocks 11 and 12, the final norm and our new layer learn TOGETHER
    (end to end), so the network classifies by itself.

BALANCED CLASSES, WITH AUGMENTATION (no class weights)
  - in every epoch every class gets the same number of training pictures: the largest class as it is, each smaller
    class (e.g. stairs going down) keeps all its photos and is filled up with AUGMENTED copies of them, a new random
    version every time (balanced_epoch, augment). The classes are equal, so the loss has NO class weights.
  - augment() uses only operations from our lectures, all mild (the ranges are in AUG): mirror left-right, rotation,
    brightness Q = P + C, contrast Q = P x C, a small HSV colour change, Gaussian or motion blur (convolution),
    Gaussian noise. Only training photos are augmented: never the validation fold or the test photos.

FAST AND EXACT ON THE CPU (PyTorch has no GPU on our laptop)
  - the same picture preparation as the app (backbone.to_input: the whole picture squeezed to 224 x 224, ImageNet mean
    and std). A photo that is NOT augmented always gives the same numbers after block 10, so they are computed once and
    cached (data/processed/dinov2_tokens_<head>.npy); an augmented copy is new every time, so it goes through blocks 1
    to 10 again. Checked below: the cache + blocks 11-12 = the whole network (difference 0).

FAIR (like 21_version_c.py)
  - the same train + val photos, the same 5 folds and inner validation splits as 14 (14's own functions; checked: the
    DINOv2 SVM gives exactly 14's saved held-out probabilities). Versions: the learning rate of the 2 blocks (LRS) with
    the QU photos counted once, then the better one with the QU photos counted 3 times; kept by 14's rule (1)+(2): the
    best on the QU held-out photos (a tie keeps the earlier). The test photos are not used for any of this.
  - the kept version is trained once more on the train split, early stopping on the val split (like 16_finetune.py),
    then judged ONCE on the test photos (public and QU), plus its accuracy on its own train photos (the gap).
  - every training: early stopping (val accuracy, a tie: the lower val loss), at most `epochs` epochs, `patience`,
    batch_size, weight_decay of config/train.yaml; its learning curve (train loss, val loss, val accuracy per epoch)
    is saved in the results file.

SAVED AFTER EVERY FOLD (data/processed/dinov2_ft/<head>/): if the laptop stops, run the same command again and it
continues where it stopped (the same seed gives the same result).

  -> models/<head>_dinov2_finetuned.onnx (both heads: app6), results/<head>_dinov2_finetune.json
  --compare (after both heads): every model side by side -> results/dinov2_finetune_comparison.json
  --figure: one QU stairs photo and its augmented versions -> results/app6_augmentation.png

Run: python scripts/2_training/32_dinov2_finetune.py --head stairs      (then --head place, then --compare)
Time on our laptop (CPU, 2026-12-05): stairs about 2 h, rooms 2 h 54 min, --compare about 2 min. The table and the answer:
results/dinov2_finetune_comparison.md.
"""
import copy
import json
import sys
import time
import argparse
import importlib.util
import warnings
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv, train_val_id  # noqa: E402
from src.models import backbone                     # noqa: E402
from src.models.train import svm_probs, train_svm   # noqa: E402
from src.scratch import filters, geometry           # noqa: E402  our own lecture code (convolution, rotation)

# 14_choose_model.py's own functions (folds, scores): imported, so nothing is chosen differently
spec = importlib.util.spec_from_file_location("choose", ROOT / "scripts" / "2_training" / "14_choose_model.py")
choose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choose)                      # only the functions: its main part does not run
RESULTS, MODELS = ROOT / "results", ROOT / "models"
FROZEN = 10                                          # blocks 1 to 10 stay frozen, 11 and 12 learn
LRS = [1e-5, 3e-5]                                   # learning rates of the 2 blocks (compared by cross-validation)
HEAD_LR = 1e-3                                       # our new layer starts from random numbers: it may learn faster
QU_WEIGHTS = [1, 3]                                  # QU photos counted once, then 3 times (with the better lr)

# ---------- the augmentation: only lecture operations, every change mild ----------
# Pixels are 0-255; the picture is 224 x 224 (the app's own size for DINOv2), so blur sizes are in those pixels.
AUG = {
    "mirror_probability": 0.5,            # mirror left <-> right; NEVER upside down (stairs up would look like down)
    "rotation_degrees": 10,               # a random angle in -10 .. +10 degrees: the hat tilts while walking
    "brightness_add": 20,                 # Q = P + C with C in -20 .. +20
    "contrast_multiply": [0.85, 1.15],    # Q = P x C with C in 0.85 .. 1.15
    "hue_shift_degrees": 10,              # hue moved by -10 .. +10 degrees (of 360)
    "saturation_multiply": [0.9, 1.1],    # saturation times 0.9 .. 1.1
    "blur_choice": "none, Gaussian or motion blur: one third each",
    "gaussian_kernel": 5,                 # 5 x 5 Gaussian kernel ...
    "gaussian_sigma": [0.5, 1.0],         # ... with sigma 0.5 .. 1.0
    "motion_length": [3, 5],              # a line of 3 or 5 pixels: horizontal, vertical or one of the 2 diagonals
    "noise_sigma": [0.0, 6.0],            # Gaussian noise with a standard deviation of 0 .. 6
}
warnings.filterwarnings("ignore", message="xFormers")


def say(text):
    print(text, flush=True)


def rel(path):
    """A path as we write it: from the project folder."""
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def keep_awake():
    """Windows: the laptop does not go to sleep by itself while this script runs (ends with the script). Closing the
    lid can still stop it; then run the same command again and it continues."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


# ---------- the network ----------
def dinov2():
    """The same DINOv2 ViT-S/14 as the app (Meta's code and weights in models/, no download), in eval mode."""
    torch.hub.set_dir(str(MODELS))
    return torch.hub.load(str(MODELS / "facebookresearch_dinov2_main"), "dinov2_vits14", source="local").eval()


def frozen_part(net, x):
    """Blocks 1 to 10: picture -> 257 tokens of 384 numbers (the class token and 16 x 16 patches)."""
    t = net.prepare_tokens_with_masks(x)
    for b in net.blocks[:FROZEN]:
        t = b(t)
    return t


class Top(torch.nn.Module):
    """What learns: DINOv2's last 2 blocks and final norm (copies, starting from Meta's weights) + OUR new layer."""

    def __init__(self, net, n_classes):
        super().__init__()
        self.blocks = copy.deepcopy(net.blocks[FROZEN:])
        self.norm = copy.deepcopy(net.norm)
        # OUR CLASSIFIER: DINOv2 has none. scores = W x + b: x = the 384 numbers, W = n_classes x 384 weights,
        # b = n_classes numbers. Softmax (in predict, and in the app) turns the scores into percentages.
        self.fc = torch.nn.Linear(384, n_classes)
        for p in self.parameters():                  # the copies would stay frozen like net: unfreeze them
            p.requires_grad = True

    def forward(self, tokens):
        for b in self.blocks:                        # blocks 11 and 12
            tokens = b(tokens)
        return self.fc(self.norm(tokens)[:, 0])      # the class token (384 numbers) -> one score per class


class Full(torch.nn.Module):
    """The whole fine-tuned network, picture in, scores out: what is exported to ONNX for app6."""

    def __init__(self, net, top):
        super().__init__()
        self.net, self.top = net, top

    def forward(self, x):
        return self.top(frozen_part(self.net, x))


# ---------- the photos ----------
def to_network(small):
    """A 224 x 224 BGR picture -> the network input: exactly backbone.to_input after its resize (checked below)."""
    rgb = small[:, :, ::-1].astype(np.float32) / 255
    return np.ascontiguousarray(((rgb - backbone.MEAN) / backbone.STD).transpose(2, 0, 1)[None])


def small_photo(path):
    """A photo as the app shrinks it for DINOv2 (224 x 224, INTER_AREA): what augment() changes."""
    return cv2.resize(cv2.imread(str(ROOT / path)), (224, 224), interpolation=cv2.INTER_AREA)


def tokens_of(head, manifest, net):
    """The tokens after block 10 of every photo of the manifest, cached (computed again when the photos change)."""
    path = PROCESSED / f"dinov2_tokens_{head}.npy"
    ids = PROCESSED / f"dinov2_tokens_{head}_paths.json"
    paths = [r["path"] for r in manifest]
    if path.exists() and ids.exists() and json.loads(ids.read_text()) == paths:
        return np.load(path)                         # in memory: about 0.5 GB per head
    say(f"blocks 1 to 10 for {len(paths)} photos (CPU, about 55 ms each) ...")
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(paths), 257, 384))
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = np.concatenate([backbone.to_input(cv2.imread(str(ROOT / p))) for p in paths[i:i + 32]])
            out[i:i + 32] = frozen_part(net, torch.from_numpy(x)).numpy()
    out.flush()
    ids.write_text(json.dumps(paths))
    return np.load(path)


def small_photos(head, manifest):
    """The 224 x 224 pictures of the TRAIN and VAL photos only (the ones that may be augmented), cached:
    {manifest number: picture}. The test photos are not even loaded."""
    keep = [i for i, r in enumerate(manifest) if r["split"] in ("train", "val")]
    path = PROCESSED / f"dinov2_small_{head}.npy"
    ids = PROCESSED / f"dinov2_small_{head}_paths.json"
    paths = [manifest[i]["path"] for i in keep]
    if not (path.exists() and ids.exists() and json.loads(ids.read_text()) == paths):
        say(f"224 x 224 pictures of {len(paths)} train + val photos ...")
        np.save(path, np.stack([small_photo(p) for p in paths]))
        ids.write_text(json.dumps(paths))
    pictures = np.load(path)
    return {i: pictures[k] for k, i in enumerate(keep)}


# ---------- the augmentation ----------
def motion_kernel(length, direction):
    """Motion blur (blur lecture): a short line of equal weights (sum 1). Convolution with it = the camera moved a
    little while the picture was taken. direction 0 = horizontal (turning the head), 1 = vertical (the up and down
    of walking), 2 and 3 = the two diagonals."""
    if direction == 0:
        k = np.zeros((length, length))
        k[length // 2, :] = 1
    elif direction == 1:
        k = np.zeros((length, length))
        k[:, length // 2] = 1
    else:
        k = np.eye(length) if direction == 2 else np.fliplr(np.eye(length))
    return k / k.sum()


def convolve_colour(img, kernel):
    """Our own conv2d (src/scratch/filters.py, convolution lecture) on each colour channel. The border pixels are
    repeated first (and cut off after), so the edges of the picture do not get darker."""
    p = kernel.shape[0] // 2
    padded = np.pad(img, ((p, p), (p, p), (0, 0)), mode="edge")
    return np.stack([filters.conv2d(padded[:, :, c], kernel)[p:-p, p:-p] for c in range(3)], axis=2)


def augment(small, rng, fixed=None):
    """One new random version of a training picture (224 x 224 BGR, 0-255), mild, only lecture operations.
    fixed = {operation: value} only for the figure (one operation at a chosen value, the others off)."""
    x = small.astype(np.float64)
    pick = (lambda name, random_value: fixed.get(name)) if fixed is not None else (lambda name, random_value: random_value)
    # 1. mirror left <-> right (flipping): NumPy, columns in reverse order. Never upside down.
    if pick("mirror", rng.random() < AUG["mirror_probability"]):
        x = x[:, ::-1]
    # 2. small rotation (rotation lecture): our own geometry.rotate (nearest pixel; the corners become black)
    angle = pick("rotation", rng.uniform(-AUG["rotation_degrees"], AUG["rotation_degrees"]))
    if angle:
        x = geometry.rotate(x, angle)
    # 3. brightness (image arithmetic): Q = P + C, the same C for every pixel
    x = x + (pick("brightness", rng.uniform(-AUG["brightness_add"], AUG["brightness_add"])) or 0)
    # 4. contrast (image arithmetic): Q = P x C, the same C for every pixel
    x = np.clip(x * (pick("contrast", rng.uniform(*AUG["contrast_multiply"])) or 1), 0, 255)
    # 5. a small colour change in HSV (colour models lecture). OpenCV cvtColor: our src/scratch/color.py has
    #    RGB -> HSV but not the way back. OpenCV's hue is 0-179 (2 degrees per step).
    hue = pick("hue", rng.uniform(-1, 1) * AUG["hue_shift_degrees"]) or 0
    sat = pick("saturation", rng.uniform(*AUG["saturation_multiply"])) or 1
    if hue or sat != 1:
        hsv = cv2.cvtColor(np.round(x).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float64)
        hsv[..., 0] = np.round(hsv[..., 0] + hue / 2) % 180
        hsv[..., 1] = np.clip(np.round(hsv[..., 1] * sat), 0, 255)
        x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float64)
    # 6. blur by convolution (convolution and blur lectures): none, Gaussian or a short motion blur, one third each
    blur = pick("blur", ("none", "gaussian", "motion")[rng.integers(3)])
    if blur == "gaussian":
        sigma = pick("gaussian_sigma", rng.uniform(*AUG["gaussian_sigma"]))
        x = convolve_colour(x, filters.gaussian_kernel(AUG["gaussian_kernel"], sigma))   # our own Gaussian kernel
    elif blur == "motion":
        x = convolve_colour(x, motion_kernel(*pick("motion", (int(rng.choice(AUG["motion_length"])), int(rng.integers(4))))))
    # 7. Gaussian noise (noise lecture): every pixel + a random number from a normal distribution, NumPy
    sigma = pick("noise", rng.uniform(*AUG["noise_sigma"])) or 0
    if sigma:
        x = x + rng.normal(0, sigma, x.shape)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def balanced_epoch(rows, y, n_classes, rng):
    """One epoch: every class the same number of pictures. rows = manifest numbers (QU photos already counted w times),
    y = the class of every manifest number. The largest class as it is; each smaller class keeps all its photos and is
    filled up with augmented copies of them (every photo of the class used about equally often, a new choice and a new
    random version every epoch). Returns (manifest numbers, augmented yes / no), shuffled."""
    labels = y[rows]
    target = np.bincount(labels, minlength=n_classes).max()
    ids, aug = [rows], [np.zeros(len(rows), bool)]
    for c in range(n_classes):
        mine = rows[labels == c]
        if 0 < len(mine) < target:
            ids.append(np.resize(rng.permutation(mine), target - len(mine)))   # a shuffled list, repeated as needed
            aug.append(np.ones(target - len(mine), bool))
    ids, aug = np.concatenate(ids), np.concatenate(aug)
    order = rng.permutation(len(ids))
    return ids[order], aug[order]


# ---------- training ----------
class Data:
    """What a training needs: the cached tokens, the small pictures (for augmenting) and the class of every photo."""

    def __init__(self, tokens, small, y, n_classes):
        self.tokens, self.small, self.y, self.n_classes = tokens, small, y, n_classes

    def batch(self, net, ids, aug, rng):
        """The tokens after block 10 of a batch: from the cache, or for an augmented copy through blocks 1 to 10 now."""
        t = torch.from_numpy(self.tokens[ids])
        if aug.any():
            x = np.concatenate([to_network(augment(self.small[i], rng)) for i in ids[aug]])
            with torch.no_grad():                    # blocks 1 to 10 never learn
                t[torch.from_numpy(aug)] = frozen_part(net, torch.from_numpy(x))
        return t


def predict(top, tokens, ids, batch=64):
    """Softmax percentages (0-1) of the photos ids (rows of the token cache): scores -> softmax."""
    top.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            out.append(torch.softmax(top(torch.from_numpy(tokens[ids[i:i + batch]])), 1).numpy())
    return np.concatenate(out)


def fit(net, data, tr, va, lr, cfg, seed, log=say):
    """Train blocks 11-12 + the norm + our new layer on the photos tr (QU already counted w times), balanced every
    epoch with augmented copies; early stopping on va. Returns (the Top of the best epoch, best epoch, epochs run,
    learning curve)."""
    torch.manual_seed(seed)                          # the same seed = the same result (also after a restart)
    rng = np.random.default_rng(seed)
    top = Top(net, data.n_classes)
    learning = sum(p.numel() for p in top.parameters() if p.requires_grad)
    assert learning == sum(p.numel() for p in top.parameters()) > 3_000_000, "the 2 blocks must learn"
    # AdamW: two learning rates. The 2 blocks already know a lot (small steps); our new layer starts from zero knowledge
    groups = [{"params": [p for n, p in top.named_parameters() if not n.startswith("fc.")], "lr": lr},
              {"params": top.fc.parameters(), "lr": HEAD_LR}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    # the error (loss): cross-entropy = -log(the percentage given to the right class). NO class weights: every class
    # has the same number of pictures in every epoch already
    loss_fn = torch.nn.CrossEntropyLoss()
    best, curve, waited = None, [], 0
    for epoch in range(1, cfg["epochs"] + 1):
        top.train()
        ids, aug = balanced_epoch(tr, data.y, data.n_classes, rng)
        total = 0.0
        for i in range(0, len(ids), cfg["batch_size"]):
            b_ids, b_aug = ids[i:i + cfg["batch_size"]], aug[i:i + cfg["batch_size"]]
            scores = top(data.batch(net, b_ids, b_aug, rng))
            loss = loss_fn(scores, torch.from_numpy(data.y[b_ids]))
            opt.zero_grad()
            loss.backward()                          # how much each weight is to blame for the error
            opt.step()                               # every weight corrected a little, against its blame
            total += loss.item() * len(b_ids)
        p = predict(top, data.tokens, va)            # the validation photos: never augmented, never learned from
        val_acc = float((p.argmax(1) == data.y[va]).mean())
        val_loss = float(-np.log(p[np.arange(len(va)), data.y[va]] + 1e-12).mean())
        curve.append({"epoch": epoch, "train_loss": round(total / len(ids), 4), "val_loss": round(val_loss, 4),
                      "val_accuracy": round(val_acc, 4), "pictures": int(len(ids)), "augmented": int(aug.sum())})
        # early stopping, as src/models/train.py finetune: val accuracy, a tie: the lower val loss
        if best is None or val_acc > best[0] or (val_acc == best[0] and val_loss < best[1]):
            best, waited = (val_acc, val_loss, epoch, copy.deepcopy(top.state_dict())), 0
        else:
            waited += 1
            if waited >= cfg["patience"]:
                break
    log(f"    epochs run {len(curve)}, best epoch {best[2]}, val accuracy {best[0]:.3f} "
        f"({curve[0]['pictures']} pictures per epoch, {curve[0]['augmented']} of them augmented)")
    top.load_state_dict(best[3])
    return top, best[2], len(curve), curve


def oversample(ids, is_qu, w):
    """The rows with every QU photo counted w times (as oversample_qu in src/models/train.py)."""
    ids = list(ids)
    return np.array(ids + [i for i in ids if is_qu[i]] * (w - 1))


class Progress:
    """Every finished training in its own file (data/processed/dinov2_ft/<head>/): after a stop, the same command
    continues. setup.json = the settings and photos; other settings or photos -> start again (delete the folder)."""

    def __init__(self, head, setup):
        self.folder = PROCESSED / "dinov2_ft" / head
        self.folder.mkdir(parents=True, exist_ok=True)
        f, setup = self.folder / "setup.json", json.loads(json.dumps(setup))
        if f.exists() and json.loads(f.read_text()) != setup:
            sys.exit(f"{rel(f)} has other settings or photos: delete {rel(self.folder)} to start again")
        f.write_text(json.dumps(setup, indent=1))

    def get(self, name):
        f = self.folder / f"{name}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def put(self, name, value):
        tmp = self.folder / f"{name}.tmp"
        tmp.write_text(json.dumps(value))
        tmp.replace(self.folder / f"{name}.json")    # all or nothing, also if the laptop stops while writing


def run_head(head):
    keep_awake()
    cfg, data_cfg = load_config("train"), load_config("data")
    seed, classes = data_cfg["seed"], HEAD_CLASSES[head]
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    y_all = np.array([classes.index(r["label"]) for r in manifest], dtype=np.int64)
    qu_all = np.array([r["source"] == "qu" for r in manifest])
    split = np.array([r["split"] for r in manifest])
    net = dinov2()
    for p in net.parameters():
        p.requires_grad = False                      # blocks 1 to 10 (and the copies' originals) never change
    tokens = tokens_of(head, manifest, net)
    small = small_photos(head, manifest)
    data = Data(tokens, small, y_all, len(classes))

    # checks: (a) the cache + blocks 11-12 = the whole network; (b) a picture that goes the augmentation way, but
    # unchanged, gives exactly the app's input and the cached tokens
    with torch.no_grad():
        x = torch.from_numpy(np.concatenate([backbone.to_input(cv2.imread(str(ROOT / r["path"]))) for r in manifest[:8]]))
        whole = net(x).numpy()
        t = torch.from_numpy(tokens[:8])
        for b in net.blocks[FROZEN:]:
            t = b(t)
        split_diff = float(np.abs(net.norm(t)[:, 0].numpy() - whole).max())
        first = [i for i in range(len(manifest)) if split[i] == "train"][:4]
        mine = np.concatenate([to_network(small[i]) for i in first])
        app = np.concatenate([backbone.to_input(cv2.imread(str(ROOT / manifest[i]["path"]))) for i in first])
        same_input = float(np.abs(mine - app).max())
        same_tokens = float(np.abs(frozen_part(net, torch.from_numpy(mine)).numpy() - tokens[first]).max())
    say(f"{head}: cached blocks 1-10 + blocks 11-12 = the whole network: largest difference {split_diff:.1e}; "
        f"augmentation way, unchanged = the app's input {same_input:.1e}, = the cached tokens {same_tokens:.1e}")
    assert split_diff < 1e-4 and same_input == 0 and same_tokens < 1e-4

    # the train + val photos in manifest order, exactly as 14 takes them, and 14's folds and inner val splits
    idx = np.array([i for i, r in enumerate(manifest) if r["split"] in ("train", "val")])
    rows = [manifest[i] for i in idx]
    labels, is_qu = np.array([r["label"] for r in rows]), qu_all[idx]
    splits = []
    for fit_rows, held in choose.folds(rows, cfg["cv_folds"], seed):
        inner_train, inner_val = choose.folds([rows[i] for i in fit_rows], round(1 / data_cfg["val_fraction_of_train"]), seed)[0]
        splits.append((fit_rows[inner_train], fit_rows[inner_val], held))
    # check: the same folds as 14 (the DINOv2 SVM again must give exactly 14's saved held-out probabilities)
    old = json.loads((RESULTS / f"{head}_choice.json").read_text())
    saved = np.load(PROCESSED / f"{head}_cv_probs.npz")
    assert old["train_val_id"] == train_val_id(manifest) and list(saved["paths"]) == [r["path"] for r in rows]
    X = backbone.cached_features(head, [r["path"] for r in manifest])[idx]
    w_svm = old["qu_weight"]["DINOv2 SVM"]
    check = np.zeros((len(rows), len(classes)))
    for tr, va, held in splits:
        trw = oversample(tr, is_qu, w_svm)
        svm, _, _, _, _ = train_svm(X[trw], labels[trw], X[va], labels[va], cfg, log=lambda s: None)
        check[held] = svm_probs(svm, X[held], classes)
    same = float(np.abs(check - saved[choose.key(f"DINOv2 SVM, QU {w_svm}")]).max())
    say(f"same folds as 14: the DINOv2 SVM differs from 14's saved held-out probabilities by at most {same:.1e}")
    if same > 1e-6:
        sys.exit("the folds are not the same as 14's: stop")

    progress = Progress(head, {
        "photos": [r["path"] + "|" + r["split"] + "|" + r["label"] for r in manifest], "seed": seed,
        "frozen": FROZEN, "lrs": LRS, "head_lr": HEAD_LR, "qu_weights": QU_WEIGHTS, "augmentation": AUG,
        "training": {k: cfg[k] for k in ("epochs", "patience", "batch_size", "weight_decay", "cv_folds")},
        "balancing": "every class filled up to the largest with augmented copies, no class weights"})

    # the versions, by 5-fold cross-validation on train + val only (saved after every fold)
    def cross_validate(lr, w):
        name = f"DINOv2 fine-tuned + softmax, lr {lr:g}, QU {w}"
        say(f"== {name}")
        p, folds_info = np.zeros((len(rows), len(classes))), []
        for k, (tr, va, held) in enumerate(splits, start=1):
            key = f"lr{lr:g}_qu{w}_fold{k}"
            done = progress.get(key)
            if done is None:
                trw = oversample(tr, is_qu, w)
                say(f"  fold {k}: train {len(trw)} (QU x{w}), inner val {len(va)}, held out {len(held)}")
                t0 = time.time()
                top, best_epoch, run, curve = fit(net, data, idx[trw], idx[va], lr, cfg, seed)
                done = {"held": predict(top, tokens, idx[held]).tolist(), "best_epoch": best_epoch, "epochs_run": run,
                        "learning_curve": curve, "minutes": round((time.time() - t0) / 60, 2)}
                progress.put(key, done)
            else:
                say(f"  fold {k}: done before (saved)")
            p[held] = np.array(done["held"])
            folds_info.append({k2: done[k2] for k2 in ("best_epoch", "epochs_run", "minutes", "learning_curve")})
        pred = np.array(classes)[p.argmax(1)]
        thresholds, report = choose.speak_settings(p, labels, is_qu, classes, cfg["speak_min_precision"])
        said = choose.spoken(p, classes, thresholds)
        s = lambda n, m: round(float(choose.score(n, labels[m], pred[m], said[m], classes)), 4)   # noqa: E731
        every = np.ones(len(rows), bool)
        sc = {"rank": [s(n, every) for n in cfg["choose_by"][head]], "rank_on_qu": [s(n, is_qu) for n in cfg["choose_by"][head]],
              "accuracy": s("accuracy", every), "accuracy_on_qu": s("accuracy", is_qu), "macro_f1": s("macro_f1", every),
              "speak_thresholds": thresholds, "folds": folds_info, "lr": lr, "qu_weight": w,
              "minutes": round(sum(f["minutes"] for f in folds_info), 1)}
        say(f"  {name}: rank {sc['rank']} | on QU {sc['rank_on_qu']} | accuracy {sc['accuracy']:.3f} "
            f"(QU {sc['accuracy_on_qu']:.3f}) | {sc['minutes']} min")
        return name, sc

    versions = {}
    for lr in LRS:
        name, sc = cross_validate(lr, QU_WEIGHTS[0])
        versions[name] = sc
    better = max(versions, key=lambda v: versions[v]["rank_on_qu"])   # max keeps the first of equal ones
    name, sc = cross_validate(versions[better]["lr"], QU_WEIGHTS[1])
    versions[name] = sc
    kept = None
    for v in versions:                               # rule (1)+(2) of 14: the best on QU, a tie keeps the earlier
        if kept is None or versions[v]["rank_on_qu"] > versions[kept]["rank_on_qu"]:
            kept = v
    lr, w = versions[kept]["lr"], versions[kept]["qu_weight"]
    cv_minutes = round(sum(v["minutes"] for v in versions.values()), 1)
    say(f"kept: {kept} ({cv_minutes} min of cross-validation)")

    # the final model: train split (QU x w), early stopping on the val split, like 16 (saved when done)
    train = np.array([i for i in range(len(manifest)) if split[i] == "train"])
    val = np.array([i for i in range(len(manifest)) if split[i] == "val"])
    trw = oversample(train, qu_all, w)
    top = Top(net, len(classes))
    final = progress.get(f"final_lr{lr:g}_qu{w}")
    if final is None:
        say(f"== final model: train {len(trw)} (QU x{w}), val {len(val)}")
        t0 = time.time()
        top, best_epoch, run, curve = fit(net, data, trw, val, lr, cfg, seed)
        torch.save(top.state_dict(), progress.folder / f"final_lr{lr:g}_qu{w}.pt")
        final = {"best_epoch": best_epoch, "epochs_run": run, "learning_curve": curve,
                 "minutes": round((time.time() - t0) / 60, 1)}
        progress.put(f"final_lr{lr:g}_qu{w}", final)
    else:
        say("final model: done before (saved)")
        top.load_state_dict(torch.load(progress.folder / f"final_lr{lr:g}_qu{w}.pt"))
    # check: blocks 11-12 really learned (they are no longer Meta's weights)
    moved = max(float((a - b).detach().abs().max()) for a, b in zip(top.blocks.parameters(), net.blocks[FROZEN:].parameters()))
    say(f"blocks 11-12 changed by training: largest weight change {moved:.1e}")
    assert moved > 0, "blocks 11-12 did not learn"

    # ONE look at the test photos (public and QU), and the train photos (for the gap)
    sets = {"public test": np.array([i for i in range(len(manifest)) if split[i] == "test" and not qu_all[i]]),
            "QU test": np.array([i for i in range(len(manifest)) if split[i] == "test" and qu_all[i]])}
    sets["combined test"] = np.concatenate([sets["public test"], sets["QU test"]])
    sets["train"] = train
    test = {}
    for s_name, ids in sets.items():
        pred = predict(top, tokens, ids).argmax(1)
        true = y_all[ids]
        r = {"photos": int(len(ids)), "accuracy": round(float((pred == true).mean()), 4),
             "confusion": [[int(((true == a) & (pred == b)).sum()) for b in range(len(classes))] for a in range(len(classes))]}
        if head == "stairs":
            down = true == classes.index("down")
            r.update(down_photos=int(down.sum()), down_found=int((pred[down] == classes.index("down")).sum()),
                     down_called_up=int((pred[down] == classes.index("up")).sum()))
        test[s_name] = r
        say(f"{s_name}: accuracy {r['accuracy']:.3f} ({r['photos']} photos)" + (
            f", down found {r['down_found']} of {r['down_photos']}, down called up {r['down_called_up']}" if head == "stairs" else ""))

    # ONNX for app6: the whole network, picture in, scores out; checked against PyTorch on 8 photos
    full = Full(net, top).eval()
    onnx_path = MODELS / f"{head}_dinov2_finetuned.onnx"
    torch.onnx.export(full, torch.randn(1, 3, 224, 224), str(onnx_path), input_names=["image"], output_names=["logits"],
                      dynamo=False, opset_version=17)
    from src.app.onnx_models import open_model
    sess = open_model(onnx_path)
    with torch.no_grad():
        a = full(x).numpy()
    b = np.concatenate([sess.run(None, {"image": x[i:i + 1].numpy()})[0] for i in range(len(x))])
    onnx_diff = float(np.abs(a - b).max())
    say(f"saved {rel(onnx_path)}; largest difference to PyTorch {onnx_diff:.1e}")
    counts = np.bincount(y_all[trw], minlength=len(classes))
    results_path = RESULTS / f"{head}_dinov2_finetune.json"
    results_path.write_text(json.dumps(
        {"head": head, "classes": classes, "frozen_blocks": FROZEN,
         "learning": "blocks 11-12, final norm, our new linear layer (+ softmax)",
         "balancing": {"how": "every epoch every class filled up to the largest with augmented copies; no class weights",
                       "final_train_before": dict(zip(classes, counts.tolist())),
                       "final_train_after": {c: int(counts.max()) for c in classes},
                       "augmented_per_epoch": dict(zip(classes, (counts.max() - counts).tolist()))},
         "augmentation": AUG,
         "checks": {"split_max_difference": split_diff, "augmentation_way_input_difference": same_input,
                    "augmentation_way_tokens_difference": same_tokens, "same_folds_as_14_max_difference": same,
                    "onnx_max_difference": onnx_diff, "blocks_largest_weight_change": moved},
         "versions": versions, "kept_version": kept, "cv_minutes": cv_minutes,
         "final": {"lr": lr, "head_lr": HEAD_LR, "qu_weight": w, "best_epoch": final["best_epoch"],
                   "epochs_run": final["epochs_run"], "minutes": final["minutes"], "learning_curve": final["learning_curve"],
                   "learning_weights": sum(p.numel() for p in top.parameters()),
                   "train_photos": int(len(train)), "train_rows": int(len(trw)), "val_photos": int(len(val))},
         "test": test}, indent=1))
    say(f"wrote {rel(results_path)}")


def figure():
    """One QU stairs training photo and its augmented versions, each labelled with its lecture ->
    results/app6_augmentation.png. Each change alone at the END of its range (the strongest a training copy gets)."""
    from PIL import Image, ImageDraw, ImageFont
    manifest = read_csv(PROCESSED / "stairs_manifest.csv")
    photo = next(r for r in manifest if r["source"] == "qu" and r["split"] == "train" and r["label"] == "down"
                 and Path(r["path"]).name == FIGURE_PHOTO)
    small = small_photo(photo["path"])
    rng = np.random.default_rng(0)
    off = {"mirror": False, "rotation": 0, "brightness": 0, "contrast": 1, "hue": 0, "saturation": 1, "blur": "none", "noise": 0}
    panels = [("the photo as the hat sees it", "224 x 224, the app's own resize", small),
              ("mirror left-right", "flipping (never upside down)", augment(small, rng, {**off, "mirror": True})),
              (f"rotation +{AUG['rotation_degrees']} degrees", "rotation lecture (our geometry.rotate)",
               augment(small, rng, {**off, "rotation": AUG["rotation_degrees"]})),
              (f"brightness +{AUG['brightness_add']}", "image arithmetic: Q = P + C",
               augment(small, rng, {**off, "brightness": AUG["brightness_add"]})),
              (f"contrast x{AUG['contrast_multiply'][1]}", "image arithmetic: Q = P x C",
               augment(small, rng, {**off, "contrast": AUG["contrast_multiply"][1]})),
              (f"hue +{AUG['hue_shift_degrees']} deg, saturation x{AUG['saturation_multiply'][1]}", "colour models: HSV (OpenCV)",
               augment(small, rng, {**off, "hue": AUG["hue_shift_degrees"], "saturation": AUG["saturation_multiply"][1]})),
              (f"Gaussian blur, sigma {AUG['gaussian_sigma'][1]}", "convolution + blur (our conv2d)",
               augment(small, rng, {**off, "blur": "gaussian", "gaussian_sigma": AUG["gaussian_sigma"][1]})),
              (f"motion blur, {AUG['motion_length'][1]} px vertical", "convolution + blur (our conv2d)",
               augment(small, rng, {**off, "blur": "motion", "motion": (AUG["motion_length"][1], 1)})),
              (f"Gaussian noise, sigma {AUG['noise_sigma'][1]:g}", "noise lecture",
               augment(small, rng, {**off, "noise": AUG["noise_sigma"][1]})),
              ("all together, random", "one real training copy", augment(small, np.random.default_rng(7)))]
    size, cols, cap = 336, 5, 58                     # each picture shown 1.5 x bigger (nearest pixel: nothing smoothed)
    sheet = Image.new("RGB", (cols * size + (cols + 1) * 10, 2 * (size + cap) + 3 * 10 + 40), "white")
    d = ImageDraw.Draw(sheet)
    bold, normal = ImageFont.truetype("arialbd.ttf", 17), ImageFont.truetype("arial.ttf", 15)
    d.text((10, 10), "app6 training: a QU photo (stairs going down) and its augmented versions, each change alone at the "
           "end of its range", font=ImageFont.truetype("arialbd.ttf", 19), fill="black")
    for k, (title, lecture, pic) in enumerate(panels):
        x0, y0 = 10 + (k % cols) * (size + 10), 50 + (k // cols) * (size + cap + 10)
        sheet.paste(Image.fromarray(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)).resize((size, size), Image.NEAREST), (x0, y0))
        d.text((x0, y0 + size + 6), title, font=bold, fill="black")
        d.text((x0, y0 + size + 30), lecture, font=normal, fill=(70, 70, 70))
    out = RESULTS / "app6_augmentation.png"
    sheet.save(out)
    say(f"wrote {rel(out)} (photo {photo['path']})")


FIGURE_PHOTO = "qu__down__stairF_002_d549e5.jpg"    # the QU photo of the figure (chosen: no people in it)


# ---------- every model side by side ----------
NAMES = ["ResNet-18 + SVM", "fine-tuned ResNet-18", "Version C", "DINOv2 + SVM (the hat)", "DINOv2 fine-tuned + softmax (app6)"]


def compare():
    """Every model side by side. The numbers of the old models come from their own result files; added here what they
    never measured: their accuracy on their own train photos (the gap), the time of their training on this laptop
    now, and their speed now inside the app (per camera frame and the model alone, GPU and CPU)."""
    import joblib
    from src.app.config import load_config as app_config
    from src.app.onnx_models import open_model
    from src.app.pipeline import load_models, process
    from src.models.approaches import resnet_input
    from src.models.features import cached_features as resnet_features
    from src.models import version_c
    cfg = load_config("train")
    over = json.loads((RESULTS / "overfitting.json").read_text())
    out = {}
    for head, classes in HEAD_CLASSES.items():
        manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
        paths = [r["path"] for r in manifest]
        y = np.array([r["label"] for r in manifest])
        split = np.array([r["split"] for r in manifest])
        is_qu = np.array([r["source"] == "qu" for r in manifest])
        train = np.nonzero(split == "train")[0]
        metrics = json.loads((RESULTS / f"{head}_metrics.json").read_text())["test"]
        vc = json.loads((RESULTS / f"{head}_version_c.json").read_text())
        ft = json.loads((RESULTS / f"{head}_dinov2_finetune.json").read_text())
        tests = dict(zip(NAMES, (metrics["ResNet-18 SVM"], metrics["fine-tuned"], vc["test"], metrics["DINOv2 SVM"], ft["test"])))
        res = {}
        for name, t in tests.items():
            res[name] = {s: {k: v for k, v in t[s].items() if k in ("accuracy", "confusion", "photos")}
                         for s in ("public test", "QU test", "combined test")}
        # accuracy on their own train photos (the final model), for the gap
        X = resnet_features(head, paths)
        svm = joblib.load(MODELS / f"{head}_svm.joblib")["model"]
        res[NAMES[0]]["train"] = float((svm.classes_[svm.decision_function(X[train]).argmax(1)] == y[train]).mean())
        sess = open_model(MODELS / f"{head}_resnet18.onnx")
        pred = [classes[int(sess.run(None, {"image": resnet_input(cv2.imread(str(ROOT / paths[i])))})[0][0].argmax())] for i in train]
        res[NAMES[1]]["train"] = float((np.array(pred) == y[train]).mean())
        res[NAMES[2]]["train"] = over[head]["Version C"]["a. train / cross-validation / test"]["train"]
        res[NAMES[3]]["train"] = over[head]["DINOv2 SVM"]["a. train / cross-validation / test"]["train"]
        res[NAMES[4]]["train"] = ft["test"]["train"]["accuracy"]
        # time of the final training on this laptop: the SVMs again (in memory only, nothing saved), the same search
        for name, feats, w in ((NAMES[0], X, json.loads((RESULTS / f"{head}_svm.json").read_text())["qu_weight"]),
                               (NAMES[3], backbone.cached_features(head, paths),
                                json.loads((RESULTS / f"{head}_svm_dinov2.json").read_text())["qu_weight"]),
                               (NAMES[2], version_c.cached_features(head, paths)[vc["setting"]], vc["qu_weight"])):
            trw = oversample(train, is_qu, w)
            t0 = time.time()
            train_svm(feats[trw], y[trw], feats[split == "val"], y[split == "val"], cfg, log=lambda s: None)
            res[name]["svm_search_s"] = round(time.time() - t0, 1)
        res[NAMES[1]]["final_minutes"] = json.loads((RESULTS / f"{head}_finetune.json").read_text())["minutes"]
        res[NAMES[4]]["final_minutes"] = ft["final"]["minutes"]
        res[NAMES[4]]["cv_minutes"] = ft["cv_minutes"]
        out[head] = res
    # SPEED, measured inside the APP's own pipeline (src/app/pipeline.py process()), the same way as the device
    # check in tests/test_app.py: the same 60 test photos as camera-size frames, median after 5 warm-up frames.
    #   frame = one whole camera frame: light check + YOLO + the approach's stairs and rooms model
    #   model = the stairs and rooms model alone (process()'s own "ms"), on frames where both heads ran
    app_cfg = app_config("app")
    rows = [r for r in read_csv(PROCESSED / "place_manifest.csv") if r["split"] == "test"]
    rows = rows[::max(1, len(rows) // 60)][:60]
    frames = [cv2.resize(cv2.imread(str(ROOT / r["path"])), (app_cfg["width"], app_cfg["height"])) for r in rows]
    on = {"obstacles": True, "stairs": True, "place": True}
    ms = {"gpu": {}, "cpu": {}}
    for m, name in zip(("app2", "app3", "app4", "app5", "app6"), NAMES):
        for device in ("gpu", "cpu"):
            models, _ = load_models(app_cfg, device, m)   # Version C (app4) has no network: only YOLO uses the GPU
            for f in frames[:5]:                          # warm-up, not counted
                process(f, models, app_cfg, on)
            frame_ms, model_ms = [], []
            for f in frames:
                t0 = time.perf_counter()
                result = process(f, models, app_cfg, on)
                frame_ms.append((time.perf_counter() - t0) * 1000)
                if result["place"] is not None:           # both heads ran (in the dark only stairs runs)
                    model_ms.append(result["ms"])
            ms[device][name] = {"frame": round(float(np.median(frame_ms)), 1),
                                "model": round(float(np.median(model_ms)), 1)}
    out["ms_in_the_app"] = ms
    (RESULTS / "dinov2_finetune_comparison.json").write_text(json.dumps(out, indent=1))
    say(json.dumps(ms))
    say("wrote results/dinov2_finetune_comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare()
    elif args.figure:
        figure()
    elif args.head:
        run_head(args.head)
    else:
        parser.error("give --head stairs, --head place, --compare or --figure")
