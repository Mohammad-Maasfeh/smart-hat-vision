"""ResNet-18 (ImageNet) for both heads: the same preprocessing everywhere (training, evaluation, live app).
  photo -> whole photo squeezed to 224x224 (no crop: stairs at the edge of the view must stay in)
        -> ImageNet normalisation -> ResNet-18 -> 512 features (global average pool)"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parents[2]          # project folder
PROCESSED = ROOT / "data" / "processed"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet mean / std (RGB)
# why the same steps everywhere: a model only works on pictures prepared like its training pictures
EVAL_TRANSFORM = T.Compose([T.Resize((224, 224), antialias=True), T.ToImage(),
                            T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


def load_resnet18():
    """ResNet-18 with ImageNet weights (downloaded once into models/)."""
    torch.hub.set_dir(str(ROOT / "models"))
    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)


def load_finetuned(head, n_classes):
    """Our fine-tuned ResNet-18 of one head (models/<head>_resnet18.pt), ready for prediction."""
    model = resnet18()
    model.fc = torch.nn.Linear(512, n_classes)                # the last layer: one output per class
    model.load_state_dict(torch.load(ROOT / "models" / f"{head}_resnet18.pt", weights_only=True))
    return model.eval()


def open_photo(path):
    """A photo from the manifest (project-relative path) as RGB."""
    return Image.open(ROOT / path).convert("RGB")


def feature_extractor():
    """The frozen ImageNet ResNet-18 with its last layer removed: photo -> 512 features."""
    model = load_resnet18()
    # why remove the last layer: it names 1000 ImageNet things; we want the 512 numbers just before it
    model.fc = torch.nn.Identity()
    return model.eval()


def extract_features(paths, batch_size=32):
    """512 features per photo (batches of 32)."""
    model = feature_extractor()
    feats = []
    # no_grad: we only use the network here, nothing is learned, so it is faster
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            x = torch.stack([EVAL_TRANSFORM(open_photo(p)) for p in paths[i:i + batch_size]])
            feats.append(model(x).numpy())
    return np.concatenate(feats)


def cached_features(head, paths):
    """Features of the given photos, cached in data/processed/features_<head>.npz.
    Computed again when the list of photos changes (e.g. after a rebuild)."""
    cache = PROCESSED / f"features_{head}.npz"
    if cache.exists():
        data = np.load(cache)
        if list(data["paths"]) == list(paths):
            return data["features"]
    print(f"computing ResNet-18 features of {len(paths)} photos (CPU, about a minute) ...")
    feats = extract_features(paths)
    np.savez(cache, paths=np.array(paths), features=feats)
    return feats
