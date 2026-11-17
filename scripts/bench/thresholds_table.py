"""Investigation (2026-11-16), item 7: the speak threshold of every class at precision targets 0.85 / 0.90 / 0.95,
from the held-out probabilities of the 5-fold cross-validation (data/processed/<head>_cv_probs.npz, the kept
version of results/<head>_choice.json; never the test set), and what the voice then does:
  - real cases missed = real photos of the class NOT said as that class (silent or said as another class)
  - false alarms = photos of another class said as this class
  - messages per minute on the test video: the app's own decide() replayed on the cached frame results
    (cache_video_results.py) with these thresholds (config/app.yaml itself is not changed)
usage: .venv_bench\\Scripts\\python scripts/bench/thresholds_table.py"""
import sys
import json
import pickle
import collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.app.config import load_config                      # noqa: E402
from src.app.decide import decide, new_state                # noqa: E402
from src.dataset import HEAD_CLASSES, PROCESSED, read_csv   # noqa: E402
from src.models.train import speak_report, speak_threshold  # noqa: E402

TARGETS = (0.85, 0.90, 0.95)
NEVER_SAID = ("none", "other")
CACHE = ROOT / ".venv_bench" / "data" / "video_results.pkl"
PLACE_EVERY = 2          # replay: the place head result is used on every 2nd frame (about every 0.2 s, as plugged in)


def key(name):
    import re
    return re.sub(r"[^A-Za-z0-9+]+", "_", name)


def held_out(head):
    """labels, is_qu and the held-out probabilities of the kept version, checked against the manifest"""
    manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
    rows = [r for r in manifest if r["split"] in ("train", "val")]
    saved = np.load(PROCESSED / f"{head}_cv_probs.npz")
    assert list(saved["paths"]) == [r["path"] for r in rows], "the saved cross-validation is on other photos"
    choice = json.loads((ROOT / "results" / f"{head}_choice.json").read_text())
    return (np.array([r["label"] for r in rows]), np.array([r["source"] == "qu" for r in rows]),
            saved[key(choice["kept_version"])], choice["kept_version"])


def replay(cache, cfg, limits):
    """The messages the app would say on the test video with these speak_min_prob (frame times from the video FPS)"""
    cfg = dict(cfg, speak_min_prob=limits)
    state, said = new_state(), []
    for n, r in enumerate(cache["results"]):
        r = dict(r, place=r["place"] if n % PLACE_EVERY == 0 else None)
        m, _ = decide(state, r, n / cache["fps"], cfg)
        if m:
            said.append((n + 1, m))
    return said


if __name__ == "__main__":
    cfg = load_config("app")
    cache = pickle.load(open(CACHE, "rb"))
    minutes = len(cache["results"]) / cache["fps"] / 60
    tables, limits_at = {}, {}
    for head in ("stairs", "place"):
        classes = HEAD_CLASSES[head]
        labels, is_qu, p, version = held_out(head)
        print(f"\n## {head} head ({version}): {len(labels)} held-out photos, {is_qu.sum()} of them QU")
        for target in TARGETS:
            th = {c: speak_threshold(p, labels, classes, c, target) for c in classes if c not in NEVER_SAID}
            limits_at.setdefault(target, {}).update(th)
            for part, mask in (("all", np.ones(len(labels), bool)), ("QU", is_qu)):
                rep = speak_report(p[mask], labels[mask], classes, th)
                for c, r in rep.items():
                    tables.setdefault((head, c), []).append({
                        "target": target, "part": part, "threshold": th[c], "real": r["real"],
                        "said_right": r["spoken_right"], "missed": r["real"] - r["spoken_right"],
                        "silent": r["silent"], "as_other": r["spoken_as_other_class"],
                        "false_alarms": r["spoken"] - r["spoken_right"], "precision": r["precision"]})
    print("\n| class | target | threshold | all held-out: real / said right / missed (silent + as other) / false alarms "
          "/ precision | QU held-out: real / said right / missed / false alarms / precision |")
    print("|---|---|---|---|---|")
    for (head, c), rows in tables.items():
        for target in TARGETS:
            a = next(r for r in rows if r["target"] == target and r["part"] == "all")
            q = next(r for r in rows if r["target"] == target and r["part"] == "QU")
            fmt = lambda r: (f"{r['real']} / {r['said_right']} / {r['missed']} ({r['silent']} + {r['as_other']}) / "
                             f"{r['false_alarms']} / {r['precision']}")
            print(f"| {c} | {target} | {a['threshold']} | {fmt(a)} | {fmt(q)} |")

    # the test video: messages per minute at each target (all classes at the same target), and the config now
    print(f"\n## test video {cache['video']}: {len(cache['results'])} frames, {minutes * 60:.0f} s")
    runs = {f"target {t}": limits_at[t] for t in TARGETS}
    runs["config/app.yaml now"] = cfg["speak_min_prob"]
    for t in (0.85, 0.90):                             # only "down" lower (missing it is the dangerous mistake)
        runs[f"down at {t}, the rest at 0.95"] = dict(limits_at[0.95], down=limits_at[t]["down"])
    out = {}
    for name, limits in runs.items():
        said = replay(cache, cfg, limits)
        kinds = collections.Counter(m if m.startswith("stairs") else "obstacle" if m.endswith("ahead") else
                                    "too dark" if m == "too dark" else "place" for _, m in said)
        out[name] = {"limits": limits, "said": said, "per_minute": len(said) / minutes, "kinds": dict(kinds)}
        print(f"{name}: {len(said)} messages = {len(said) / minutes:.1f} per minute {dict(kinds)}")
        print("   " + "; ".join(f"{f}:{m}" for f, m in said))
    json.dump({"tables": {f"{h}/{c}": r for (h, c), r in tables.items()}, "video": out},
              open(ROOT / ".venv_bench" / "data" / "thresholds_table.json", "w"), indent=1)
