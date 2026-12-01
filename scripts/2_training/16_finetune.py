"""
Models: fine-tune ResNet-18 (ImageNet) for one head, on the CPU.
  - the settings of config/train.yaml, changed by the fine-tuning option 14_choose_model.py chose
    (finetune_settings in results/<head>_choice.json): which layers learn (layer4 + fc, or also layer3),
    epochs and early stopping (val accuracy or val loss), augmentation (basic, or "hat": stronger, like the
    hat camera), extra class weight
  - new last layer (fc) with one output per class; the other layers stay frozen
  - class weights in the loss (classes are unbalanced), AdamW
  - epoch 1 is timed first: if all epochs would take longer than max_minutes_per_head, it stops
  The training loop itself is in src/models/train.py (14_choose_model.py uses the same one).
  - the QU train photos count as many times as 14_choose_model.py chose for the fine-tuned model (run 14 first)
Saves models/<head>_resnet18.pt (state_dict of the best epoch), models/<head>_resnet18.onnx (checked
against PyTorch on 10 photos), results/<head>_curves.png and results/<head>_finetune.json.

Run: python scripts/2_training/16_finetune.py --head stairs      (or --head place)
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

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv  # noqa: E402
from src.models.features import EVAL_TRANSFORM      # noqa: E402
from src.models.heads import choice_setting, qu_weight  # noqa: E402
from src.models.train import finetune, load_photos, oversample_qu  # noqa: E402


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
    # why compare: the app runs the ONNX copy, so it must give the same answers as the PyTorch model we tested
    diff = float(np.abs(expected - got).max())
    same = bool((expected.argmax(1) == got.argmax(1)).all())
    print(f"ONNX check on 10 photos: max difference {diff:.2e}, same predicted class: {same}")
    return diff, same


def plot_curves(history):
    """Loss (left) and accuracy (right) per epoch, train and val -> results/<head>_curves.png."""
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
    settings = choice_setting(head, "finetune_settings", {})      # chosen by 14 (cross-validation)
    # why a second dictionary on top: only the settings that cross-validation (14) found better are changed
    cfg = {**load_config("train"), **settings}
    seed = load_config("data")["seed"]
    classes = HEAD_CLASSES[head]

    # data: train split (public + QU train) and val split, kept in memory
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    w = qu_weight(head, "fine-tuned")                # QU train photos counted w times (oversampling)
    # why the test photos are not even loaded here: what is not loaded cannot leak into training
    train_rows = oversample_qu([r for r in manifest if r["split"] == "train"], w)
    val_rows = [r for r in manifest if r["split"] == "val"]
    train_labels = [classes.index(r["label"]) for r in train_rows]
    val_labels = [classes.index(r["label"]) for r in val_rows]
    print(f"{head}: loading {len(train_rows)} train (QU photos counted {w} times) and {len(val_rows)} val photos; "
          f"settings chosen by 14: {settings or 'none (config/train.yaml as it is)'} ...")
    train_photos, val_photos = load_photos(train_rows), load_photos(val_rows)

    # fine-tune (src/models/train.py): early stopping on val, the best epoch's weights come back
    t_start = time.time()
    model, best_epoch, best_acc, history, weights = finetune(
        train_photos, train_labels, val_photos, val_labels, classes, cfg, seed, cfg["max_minutes_per_head"])
    print("class weights:", {c: round(float(w), 2) for c, w in zip(classes, weights)})
    minutes = (time.time() - t_start) / 60
    # the weights of the BEST epoch, not of the last one (finetune gives them back)
    torch.save(model.state_dict(), ROOT / "models" / f"{head}_resnet18.pt")
    print(f"best epoch {best_epoch}: val accuracy {best_acc:.3f}; saved models/{head}_resnet18.pt ({minutes:.1f} min)")
    diff, same = export_onnx(model, val_photos)
    plot_curves(history)
    (ROOT / "results" / f"{head}_finetune.json").write_text(json.dumps({
        "settings": {"chosen_by_22": settings, **{k: cfg[k] for k in ("train_layers", "epochs", "patience", "stop_on",
                                                                     "augment", "extra_class_weight")}},
        "qu_weight": w, "best_epoch": best_epoch, "val_accuracy": round(best_acc, 4), "minutes": round(minutes, 1),
        "class_weights": dict(zip(classes, [round(float(w), 3) for w in weights])),
        "onnx_max_difference": diff, "onnx_same_class": same, "history": history}, indent=2))
