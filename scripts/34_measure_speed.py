"""
Step 5: measure the app's speed and reaction time, the way results/FINAL_RESULTS.md reports them.
Runs the real app (app.py) on the demo video (33_demo_video.py: test photos played like a 30 FPS camera) for the
whole video, with the voice at volume 0 (it still decides and logs every message), and reports:
  - camera FPS, screen FPS and stairs answers per second (the app's own end line of its --log file)
  - the reaction time to every staircase of the video: seconds from the staircase appearing to "stairs going
    up / down" (data/demo/demo_walk.csv says when each photo starts)
  - charger or battery, and where the networks ran (CPU / GPU)
-> results/speed_<device>_<charger or battery>.json (the log: results/speed_<...>.txt)

Run: python scripts/34_measure_speed.py --device cpu        (or --device gpu)
"""
import sys
import csv
import json
import time
import runpy
import argparse
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
VIDEO, EVENTS = ROOT / "data" / "demo" / "demo_walk.mp4", ROOT / "data" / "demo" / "demo_walk.csv"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    device = parser.parse_args().device
    if not VIDEO.exists():
        sys.exit("data/demo/demo_walk.mp4 is missing: run python scripts/33_demo_video.py first")
    battery = psutil.sensors_battery()
    power = "charger" if battery is None or battery.power_plugged else "battery"
    name = f"speed_{device}_{power}"

    # the voice at volume 0: the app still decides and logs every message, the room stays quiet
    import pyttsx3
    real_init = pyttsx3.init

    def quiet_init(*args, **kwargs):
        engine = real_init(*args, **kwargs)
        engine.setProperty("volume", 0.0)
        return engine
    pyttsx3.init = quiet_init
    # the moment the video's first frame is given = video time 0 (for the reaction times)
    import src.app.source as source
    real_frames, first = source.frames, {}

    def timed_frames(kind, value, cfg):
        for item in real_frames(kind, value, cfg):
            first.setdefault("t", time.time())
            yield item
    source.frames = timed_frames

    # run the app itself on the whole video (+ 5 s for the start)
    seconds = sum(1 for _ in open(EVENTS)) * 4 + 5
    sys.argv = [str(ROOT / "app.py"), "--video", str(VIDEO), "--device", device, "--seconds", str(seconds),
                "--log", str(ROOT / "results" / f"{name}.txt")]
    app = runpy.run_path(str(ROOT / "app.py"), run_name="__main__")["app"]

    # reaction: the first "stairs going <class>" after each staircase appears (within its 4 s)
    said = [(t - first["t"], message) for _, message, _, t in app["log"]]
    reactions = []
    for e in csv.DictReader(open(EVENTS, encoding="utf-8")):
        if e["head"] == "stairs":
            start, end = float(e["start_s"]), float(e["end_s"])
            hits = [t - start for t, m in said if m == f"stairs going {e['label']}" and start <= t < end + 1]
            reactions.append({"at_s": start, "stairs": e["label"], "source": e["source"],
                              "reaction_s": round(hits[0], 2) if hits else None})
    end_line = [line for line in open(ROOT / "results" / f"{name}.txt", encoding="utf-8") if line.startswith("end:")]
    out = {"date": time.strftime("%Y-%m-%d %H:%M"), "device": app["models"]["device"], "power": power,
           "battery_percent": battery.percent if battery else None, "end": end_line[0].strip() if end_line else None,
           "reactions": reactions, "said": [(round(t, 1), m) for t, m in said]}
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("device", "power", "end", "reactions")}, indent=1))
