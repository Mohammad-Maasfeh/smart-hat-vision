"""Investigation (2026-11-16), items 3 and 5: how good are other frozen backbones for our two heads?
For each backbone: frozen features of every train + val photo -> SVM (same kernel x C grid, class_weight balanced)
-> the SAME 5 folds, inner splits and scores as scripts/22_choose_model.py (its functions are imported, not
copied). This is the "SVM, QU 1" version of 22, so it compares backbones with each other and with our ResNet-18
SVM; the fine-tuned ResNet-18 numbers come from results/<head>_choice.json. The test sets are never used.
Weights are downloaded into .venv_bench/data/weights, features cached in .venv_bench/data/features
(nothing is written to models/ or data/).
usage: .venv_bench\\Scripts\\python scripts/bench/backbones_cv.py [backbone ...]"""
import os
import sys
import json
import time
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / ".venv_bench" / "data"
os.environ["TORCH_HOME"] = str(BENCH / "weights")
os.environ["HF_HOME"] = str(BENCH / "weights" / "hf")
sys.path.insert(0, str(ROOT))
import torch                                                     # noqa: E402
import torchvision                                               # noqa: E402
from torchvision.transforms import v2 as T                       # noqa: E402
from src.app.config import load_config                           # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv        # noqa: E402
from src.models.features import EVAL_TRANSFORM, open_photo       # noqa: E402
from src.models.train import oversample_qu, svm_probs, train_svm  # noqa: E402

spec = importlib.util.spec_from_file_location("choose", ROOT / "scripts" / "22_choose_model.py")
choose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choose)                                  # only functions: its main part is not run
torch.hub.set_dir(str(BENCH / "weights" / "hub"))
CLIP_MEAN, CLIP_STD = [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]


def places365_resnet18():
    """ResNet-18 trained on Places365 by CSAILVision (github.com/CSAILVision/places365)."""
    path = BENCH / "weights" / "resnet18_places365.pth.tar"
    if not path.exists():
        torch.hub.download_url_to_file("http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar",
                                       str(path))
    model = torchvision.models.resnet18(num_classes=365)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    model.fc = torch.nn.Identity()
    return model


def torchvision_backbone(name):
    """A torchvision ImageNet model without its classifier: photo -> pooled features."""
    model = getattr(torchvision.models, name)(weights="DEFAULT")
    if name.startswith("resnet"):
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    return model


def clip_b32():
    """OpenAI CLIP ViT-B/32 image encoder (open_clip), photo -> 512 features."""
    import open_clip
    # the "openai" weights were trained with QuickGELU: the -quickgelu model name builds the same network
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    return model.visual


BACKBONES = {   # name -> (loader, transform)
    "resnet18_imagenet": (lambda: torchvision_backbone("resnet18"), EVAL_TRANSFORM),
    "resnet18_places365": (places365_resnet18, EVAL_TRANSFORM),
    "mobilenet_v3_small": (lambda: torchvision_backbone("mobilenet_v3_small"), EVAL_TRANSFORM),
    "mobilenet_v3_large": (lambda: torchvision_backbone("mobilenet_v3_large"), EVAL_TRANSFORM),
    "efficientnet_b0": (lambda: torchvision_backbone("efficientnet_b0"), EVAL_TRANSFORM),
    "dinov2_vits14": (lambda: torch.hub.load("facebookresearch/dinov2", "dinov2_vits14"), EVAL_TRANSFORM),
    "clip_vitb32": (clip_b32, T.Compose([T.Resize((224, 224), antialias=True), T.ToImage(),
                                         T.ToDtype(torch.float32, scale=True), T.Normalize(CLIP_MEAN, CLIP_STD)])),
}


def features(name, head, paths):
    """Frozen features of the photos (cached)."""
    cache = BENCH / "features" / f"{name}_{head}.npz"
    if cache.exists():
        data = np.load(cache)
        if list(data["paths"]) == list(paths):
            return data["features"]
    loader, transform = BACKBONES[name]
    model = loader().eval()
    feats, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([transform(open_photo(p)) for p in paths[i:i + 32]])
            feats.append(model(x).float().numpy().reshape(len(x), -1))
    feats = np.concatenate(feats)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=np.array(paths), features=feats)
    print(f"  {name} {head}: {feats.shape} features in {time.time() - t0:.0f} s")
    return feats


def cross_validate(head, X, rows, labels, is_qu, cfg, data_cfg):
    """SVM QU 1 over 22's folds; returns the scores 22 would print for this version."""
    classes = HEAD_CLASSES[head]
    seed = data_cfg["seed"]
    for i, r in enumerate(rows):
        r["i"] = i
    p = np.zeros((len(rows), len(classes)))
    for fit, held in choose.folds(rows, cfg["cv_folds"], seed):
        inner_train, inner_val = choose.folds([rows[i] for i in fit], round(1 / data_cfg["val_fraction_of_train"]),
                                              seed)[0]
        tr, va = fit[inner_train], fit[inner_val]
        tr_w = np.array([r["i"] for r in oversample_qu([rows[i] for i in tr], 1)])
        svm, *_ = train_svm(X[tr_w], labels[tr_w], X[va], labels[va], cfg, log=lambda text: None)
        p[held] = svm_probs(svm, X[held], classes)
    np.savez(BENCH / f"cvprobs_{head}.npz", p=p, labels=labels, is_qu=is_qu)   # last run (for thresholds tables)
    pred = np.array(classes)[p.argmax(1)]
    thresholds, report = choose.speak_settings(p, labels, is_qu, classes, cfg["speak_min_precision"])
    said = choose.spoken(p, classes, thresholds)
    s = lambda n, m: round(float(choose.score(n, labels[m], pred[m], said[m], classes)), 4)
    every, qu = np.ones(len(labels), bool), is_qu
    return {"accuracy": s("accuracy", every), "macro_f1": s("macro_f1", every),
            "accuracy_qu": s("accuracy", qu), "macro_f1_qu": s("macro_f1", qu),
            "recall": {c: s("recall_" + c, every) for c in classes},
            "recall_qu": {c: s("recall_" + c, qu) for c in classes},
            "spoken_qu": {c: s(c + "_spoken", qu) for c in classes if c in thresholds},
            "real_qu": {c: int((labels[qu] == c).sum()) for c in classes},
            "thresholds": thresholds}


if __name__ == "__main__":
    names = sys.argv[1:] or list(BACKBONES)
    cfg, data_cfg = load_config("train"), load_config("data")
    out_path = BENCH / "backbones_cv.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for head in ("stairs", "place"):
        rows = [r for r in read_csv(PROCESSED / f"{head}_manifest.csv") if r["split"] in ("train", "val")]
        labels = np.array([r["label"] for r in rows])
        is_qu = np.array([r["source"] == "qu" for r in rows])
        print(f"{head}: {len(rows)} train + val photos ({is_qu.sum()} QU)")
        for name in names:
            t0 = time.time()
            X = features(name, head, [r["path"] for r in rows])
            res = cross_validate(head, X, [dict(r) for r in rows], labels, is_qu, cfg, data_cfg)
            res["dims"], res["minutes"] = int(X.shape[1]), round((time.time() - t0) / 60, 1)
            out.setdefault(head, {})[name] = res
            print(f"  {name}: acc {res['accuracy']} macroF1 {res['macro_f1']} | QU acc {res['accuracy_qu']} "
                  f"macroF1 {res['macro_f1_qu']} | QU recall {res['recall_qu']} | QU spoken {res['spoken_qu']}")
            out_path.write_text(json.dumps(out, indent=1))
