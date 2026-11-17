"""Investigation (2026-11-16), item 7 for a candidate model: the same threshold table as thresholds_table.py
(precision targets 0.85 / 0.90 / 0.95; threshold, real cases missed, false alarms; all held-out photos and the QU
ones) from the held-out probabilities that backbones_cv.py saved for its LAST backbone (cvprobs_<head>.npz).
usage: .venv_bench\\Scripts\\python scripts/bench/backbones_cv.py dinov2_vits14
       .venv_bench\\Scripts\\python scripts/bench/thresholds_candidate.py dinov2_vits14"""
import sys
import json
import numpy as np

from bench_lib import BENCH
from src.dataset import HEAD_CLASSES
from src.models.train import speak_report, speak_threshold

name = sys.argv[1]
out = {}
print(f"| class | target | threshold | all held-out: real / said right / missed / false alarms / precision | "
      f"QU held-out: real / said right / missed / false alarms |\n|---|---|---|---|---|")
for head in ("stairs", "place"):
    d = np.load(BENCH / f"cvprobs_{head}.npz")
    p, labels, is_qu = d["p"], d["labels"], d["is_qu"]
    classes = HEAD_CLASSES[head]
    for c in classes:
        if c in ("none", "other"):
            continue
        for target in (0.85, 0.90, 0.95):
            th = {k: speak_threshold(p, labels, classes, k, target) for k in classes if k not in ("none", "other")}
            a = speak_report(p, labels, classes, th)[c]
            q = speak_report(p[is_qu], labels[is_qu], classes, th)[c]
            out[f"{head}/{c}/{target}"] = {"threshold": th[c], "all": a, "qu": q}
            print(f"| {c} | {target} | {th[c]} | {a['real']} / {a['spoken_right']} / {a['real'] - a['spoken_right']} / "
                  f"{a['spoken'] - a['spoken_right']} / {a['precision']} | {q['real']} / {q['spoken_right']} / "
                  f"{q['real'] - q['spoken_right']} / {q['spoken'] - q['spoken_right']} |")
(BENCH / f"thresholds_{name}.json").write_text(json.dumps(out, indent=1))
