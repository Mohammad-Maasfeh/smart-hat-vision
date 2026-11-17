"""Investigation (2026-11-16), item 8: how long the voice takes. Like src/app/speech.py speak_once (a NEW pyttsx3
engine for every message): engine start (init) time, time until the speech starts ('started-utterance' event),
and the whole message. It speaks the messages aloud.
usage: .venv_bench\\Scripts\\python scripts/bench/voice_latency.py --label charger"""
import argparse
import time

from bench_lib import environment, save_run, stats

MESSAGES = ["stairs going down", "stairs going up", "chair ahead", "corridor", "stairs going down"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--silent", action="store_true", help="volume 0: the same timing, nothing is heard")
    args = parser.parse_args()
    import pyttsx3
    env = environment(args.label)
    rows = []
    for text in MESSAGES:
        t0 = time.perf_counter()
        engine = pyttsx3.init()                         # as speak_once: a fresh engine per message
        t_init = time.perf_counter()
        started = {}
        engine.connect("started-utterance", lambda name: started.setdefault("t", time.perf_counter()))
        if args.silent:
            engine.setProperty("volume", 0.0)
        engine.say(text)
        engine.runAndWait()
        t_end = time.perf_counter()
        engine.stop()
        del engine
        rows.append({"text": text, "init_ms": round((t_init - t0) * 1000, 1),
                     "to_start_ms": round((started.get("t", t_end) - t0) * 1000, 1),
                     "total_ms": round((t_end - t0) * 1000, 1)})
        print(rows[-1])
        time.sleep(0.5)
    out = {"env": env, "rows": rows, "to_start_ms": stats([r["to_start_ms"] for r in rows[1:]]),
           "first_message_to_start_ms": rows[0]["to_start_ms"]}
    print("saved", save_run(f"voice_{args.label}", out))
