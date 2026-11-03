"""
Step 3: fine-tune ResNet-18 (ImageNet) for one head, on the CPU.
  - new last layer (fc) with one output per class; everything frozen except layer4 and fc (CPU rule)
  - augmentation on train only: random resized crop, mirror, rotation up to 10 degrees,
    brightness / contrast jitter, slight blur
  - class weights in the loss (classes are unbalanced), AdamW, early stopping on val accuracy
  - epoch 1 is timed first: if all epochs would take longer than max_minutes_per_head, it stops
Saves models/<head>_resnet18.pt (state_dict of the best epoch), models/<head>_resnet18.onnx (checked
against PyTorch on 10 photos), results/<head>_curves.png and results/<head>_finetune.json.

Run: python scripts/21_finetune.py --head stairs      (or --head place)
"""
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402
from torchvision.transforms import v2 as T           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.features import EVAL_TRANSFORM, MEAN, STD, load_resnet18, open_photo  # noqa: E402

TRAIN_TRANSFORM = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True),   # a random part of the photo
    T.RandomHorizontalFlip(),                                     # mirror: up stays up
    T.RandomRotation(10),                                         # head tilted a little
    T.ColorJitter(brightness=0.3, contrast=0.3),                  # other light
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),  # slight blur (walking, focus)
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


def load_photos(rows):
    """All photos of a split in memory, shrunk to 320 px (augmenting small photos is fast)."""
    photos = []
    for r in rows:
        im = open_photo(r["path"])
        im.thumbnail((320, 320))
        photos.append(im)
    return photos


def set_mode(model, train):
    """Train mode only for the layers that learn; frozen layers keep their ImageNet batch-norm statistics."""
    model.eval()
    if train:
        for name in cfg["train_layers"]:
            getattr(model, name).train()


def run_epoch(model, photos, labels, train, optimizer, loss_fn, rng):
    """One pass over the photos in batches. Returns (mean loss, accuracy)."""
    set_mode(model, train)
    order = rng.permutation(len(photos)) if train else np.arange(len(photos))
    transform = TRAIN_TRANSFORM if train else EVAL_TRANSFORM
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


def export_onnx(model, val_photos):
    """Save the ONNX copy and check it gives the same output as PyTorch on 10 photos."""
    path = ROOT / "models" / f"{head}_resnet18.onnx"
    model.eval()
    torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(path), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      dynamo=False)                  # classic exporter: no extra package needed
    x = torch.stack([EVAL_TRANSFORM(p) for p in val_photos[:10]])
    with torch.no_grad():
        expected = model(x).numpy()
    got = ort.InferenceSession(str(path)).run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(expected - got).max())
    same = bool((expected.argmax(1) == got.argmax(1)).all())
    print(f"ONNX check on 10 photos: max difference {diff:.2e}, same predicted class: {same}")
    return diff, same


def plot_curves(history):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], "o-", label="val")
    ax1.set(title=f"{head}: loss", xlabel="epoch")
    ax2.plot(epochs, [h["train_acc"] for h in history], "o-", label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], "o-", label="val")
    ax2.set(title=f"{head}: accuracy", xlabel="epoch", ylim=(0, 1))
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"{head}_curves.png", dpi=100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=list(HEAD_CLASSES), required=True)
    head = parser.parse_args().head
    cfg = load_config("train")
    seed = load_config("data")["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = HEAD_CLASSES[head]

    # data: train split (public + QU train) and val split, kept in memory
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    train_rows = [r for r in manifest if r["split"] == "train"]
    val_rows = [r for r in manifest if r["split"] == "val"]
    train_labels = [classes.index(r["label"]) for r in train_rows]
    val_labels = [classes.index(r["label"]) for r in val_rows]
    print(f"{head}: loading {len(train_rows)} train and {len(val_rows)} val photos ...")
    train_photos, val_photos = load_photos(train_rows), load_photos(val_rows)

    # class weights: all train photos / (number of classes x photos of the class)
    counts = np.bincount(train_labels, minlength=len(classes))
    weights = len(train_labels) / (len(classes) * counts)
    print("class weights:", {c: round(float(w), 2) for c, w in zip(classes, weights)})

    # ResNet-18 with a new last layer; only train_layers learn
    model = load_resnet18()
    model.fc = torch.nn.Linear(512, len(classes))
    for name, p in model.named_parameters():
        p.requires_grad = name.split(".")[0] in cfg["train_layers"]
    learn = [p for p in model.parameters() if p.requires_grad]
    print(f"learning {sum(p.numel() for p in learn):,} of {sum(p.numel() for p in model.parameters()):,} weights")
    optimizer = torch.optim.AdamW(learn, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    history, best_acc, best_state, best_epoch, waited = [], -1.0, None, 0, 0
    t_start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_photos, train_labels, True, optimizer, loss_fn, rng)
        val_loss, val_acc = run_epoch(model, val_photos, val_labels, False, None, loss_fn, rng)
        secs = time.time() - t0
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
                        "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4), "seconds": round(secs, 1)})
        print(f"epoch {epoch:2d}: train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.3f} | {secs:.0f} s", flush=True)

        # the timing rule: after epoch 1, estimate the whole run and stop if it is too long
        if epoch == 1:
            estimate = secs * cfg["epochs"] / 60
            print(f"epoch 1 took {secs:.0f} s -> {cfg['epochs']} epochs would take about {estimate:.0f} min", flush=True)
            if estimate > cfg["max_minutes_per_head"]:
                sys.exit(f"STOP: more than {cfg['max_minutes_per_head']} min per head. Nothing saved.")

        # early stopping on val accuracy; keep the weights of the best epoch
        if val_acc > best_acc:
            best_acc, best_epoch, waited = val_acc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg["patience"]:
                print(f"early stop: no better val accuracy for {cfg['patience']} epochs")
                break

    minutes = (time.time() - t_start) / 60
    model.load_state_dict(best_state)
    torch.save(best_state, ROOT / "models" / f"{head}_resnet18.pt")
    print(f"best epoch {best_epoch}: val accuracy {best_acc:.3f}; saved models/{head}_resnet18.pt ({minutes:.1f} min)")
    diff, same = export_onnx(model, val_photos)
    plot_curves(history)
    (ROOT / "results" / f"{head}_finetune.json").write_text(json.dumps({
        "best_epoch": best_epoch, "val_accuracy": round(best_acc, 4), "minutes": round(minutes, 1),
        "class_weights": dict(zip(classes, [round(float(w), 3) for w in weights])),
        "onnx_max_difference": diff, "onnx_same_class": same, "history": history}, indent=2))
