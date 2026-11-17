"""Investigation (2026-11-16): run the app's own pipeline (src/app/pipeline.process) ONCE on every frame of the test
video and save the results, so the voice rules can be replayed with other thresholds without running the models
again (thresholds_table.py). The place head runs on every frame here; the replay decides which frames it uses.
Nothing in the app, the models or config/ is changed. Output: .venv_bench/data/video_results.pkl
usage: .venv_bench\\Scripts\\python scripts/bench/cache_video_results.py"""
import sys
import pickle
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.app.config import load_config          # noqa: E402
from src.app.pipeline import load_models, process  # noqa: E402

VIDEO = ROOT / ".venv_bench" / "data" / "walk_test_fill.mp4"
OUT = ROOT / ".venv_bench" / "data" / "video_results.pkl"

cfg = load_config("app")
models, loaded = load_models(cfg)
print("\n".join(loaded))
switches = {"obstacles": True, "stairs": True, "place": True}
cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
results = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    results.append(process(frame, models, cfg, switches, run_place=True))
pickle.dump({"video": VIDEO.name, "fps": fps, "results": results}, open(OUT, "wb"))
print(f"{len(results)} frames ({fps} FPS video) -> {OUT}")
