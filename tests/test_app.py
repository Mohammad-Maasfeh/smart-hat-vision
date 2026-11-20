"""
Checks of the live app's own code (the from-scratch lecture functions have tests/test_scratch.py).
Each check prints PASS or FAIL and what it measured; every row must say PASS.
  yolo     our YOLO11n runner (src/app/yolo.py) against Ultralytics with the same ONNX file, on 60 test photos
           (public + QU test splits of the place head: rooms with chairs, tables, people): the same objects
  speed    one frame through the app's pipeline (src/app/pipeline.py), ms per frame on 60 test photos
  voice    the speech thread (src/app/speech.py), at volume 0: an error is logged and the message tried again with
           a fresh engine; a dead thread is started again; "stairs going down" (urgent) stops a long message
  slow     "hat slow" (hat_speed in src/app/decide.py) on made-up answer times: fast, slow, said once a minute
  startup  the start-up checks (src/app/checks.py): libraries, voice, a missing model file gives a clear message,
           the Smart App Control hint
  camera   check_camera on camera_index: prints whether it is the hat camera (reads the picture size, saves nothing)
  heads    the live app's heads (DINOv2 + SVM) give the same probabilities as the training / evaluation path
  device   the GPU (DirectML) gives the same answers as the CPU, its speed, and the fallback to the CPU
  ignored  "show ignored objects": the used classes stay the same, the other COCO objects are never spoken
Uses the test photos only to run the models, never to choose anything.

Run: python tests/test_app.py [yolo speed ...]     (no names = every check)
"""
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

os.environ["YOLO_AUTOINSTALL"] = "False"            # Ultralytics must never pip-install anything by itself
ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.app.config import load_config              # noqa: E402
from src.dataset import PROCESSED, read_csv         # noqa: E402

CFG = load_config("app")
RESULTS = []                                         # (check, PASS / FAIL, details)


def report(name, ok, details):
    RESULTS.append((name, "PASS" if ok else "FAIL", details))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {details}", flush=True)


def test_photos(n=60):
    """n photos of the place head's test splits (public and QU), spread evenly, as BGR arrays."""
    rows = [r for r in read_csv(PROCESSED / "place_manifest.csv") if r["split"] == "test"]
    rows = rows[::max(1, len(rows) // n)][:n]
    return [cv2.imread(str(ROOT / r["path"])) for r in rows]


def check_yolo():
    """The same objects as Ultralytics: same class, confidence within 0.01, box corners within 2 pixels."""
    from ultralytics import YOLO
    from src.app.yolo import detect, load_yolo
    # the same ONNX file twice: our runner (src/app/yolo.py) and Ultralytics' own
    path = ROOT / CFG["yolo_onnx"]
    ours = load_yolo(path)
    # the class numbers of the objects the app uses (keep_classes in config/app.yaml)
    keep = [i for i, name in ours["names"].items() if name in CFG["keep_classes"]]
    theirs = YOLO(str(path), task="detect")
    width, height = ours["size"]                     # input size of the network (Ultralytics wants [height, width])
    # objects counted, the largest differences so far, photos where the objects are not the same
    total, worst_box, worst_conf, different = 0, 0.0, 0.0, 0
    for frame in test_photos():
        # both, highest confidence first: ours as (x1, y1, x2, y2, conf, name), Ultralytics' as (box, conf, name)
        a = sorted(detect(ours, frame, CFG["yolo_conf"], keep, CFG["yolo_iou"]), key=lambda o: -o[4])
        r = theirs(frame, imgsz=[height, width], conf=CFG["yolo_conf"], iou=CFG["yolo_iou"], classes=keep,
                   device="cpu", verbose=False)[0]
        b = sorted(zip(r.boxes.xyxy.numpy().tolist(), r.boxes.conf.numpy().tolist(),
                       [r.names[int(k)] for k in r.boxes.cls.numpy()]), key=lambda o: -o[1])
        total += len(b)
        # another number of objects or another class: the photo counts as different (its boxes are not compared)
        if len(a) != len(b) or any(x[5] != y[2] for x, y in zip(a, b)):
            different += 1
            continue
        # the same objects: the largest box corner difference (pixels) and confidence difference so far
        for x, y in zip(a, b):
            worst_box = max(worst_box, float(np.abs(np.array(x[:4]) - np.array(y[0])).max()))
            worst_conf = max(worst_conf, abs(x[4] - y[1]))
    report("yolo", different == 0 and worst_box <= 2 and worst_conf <= 0.01,
           f"{total} objects in 60 photos; photos with other objects than Ultralytics: {different}; largest box "
           f"difference {worst_box:.2f} px, largest confidence difference {worst_conf:.4f}")


def check_speed():
    """ms per frame for the app's pipeline (light, YOLO, both heads), one frame at a time, after 5 warm-up frames."""
    from src.app.pipeline import load_models, process
    models, _ = load_models(CFG)
    on = {"obstacles": True, "stairs": True, "place": True}
    frames = [cv2.resize(f, (CFG["width"], CFG["height"])) for f in test_photos()]   # like camera frames
    for f in frames[:5]:
        process(f, models, CFG, on)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        process(f, models, CFG, on)
        times.append((time.perf_counter() - t0) * 1000)
    report("speed", True, f"{np.median(times):.1f} ms per frame (median; 90 % below {np.percentile(times, 90):.1f})")


def quiet_voice():
    """pyttsx3 at volume 0 (the tests must not talk), with the real engine and timing."""
    import pyttsx3
    if getattr(pyttsx3.init, "quiet", False):
        return
    real_init = pyttsx3.init

    def init(*args, **kwargs):
        engine = real_init(*args, **kwargs)
        engine.setProperty("volume", 0.0)
        return engine
    init.quiet = True
    pyttsx3.init = init


def check_voice():
    """Errors are logged and retried, a dead thread restarts, an urgent message stops a long one."""
    import threading
    from src.app import speech
    quiet_voice()                                    # volume 0: the test must not talk
    # the real speak_once (put back at the end), the error lines the thread logs, the messages really spoken
    real_speak, lines, spoken = speech.speak_once, [], []

    def wait_until(condition, seconds):
        """Wait until condition() is true, at most `seconds` (checked every 20 ms); returns whether it is true."""
        t0 = time.time()
        while not condition() and time.time() - t0 < seconds:
            time.sleep(0.02)
        return condition()

    # 1. the first try fails (like a DLL blocked by Windows), the second works
    fails = {"left": 1}                              # a dict, so flaky() can change it

    def flaky(text, stop_now=None):
        """A fake speak_once: fails while fails["left"] > 0 (like a file blocked by Windows), then speaks for real."""
        if fails["left"]:
            fails["left"] -= 1
            raise OSError("[WinError 4551] An Application Control policy has blocked this file")
        spoken.append(text)
        real_speak(text, stop_now)
    speech.speak_once = flaky                        # from now on the speech thread calls flaky
    say, voice = speech.start_speaker(log=lines.append)
    say("corridor")
    # passed: "corridor" spoken on the second try, the error cleared again, exactly one error line logged
    retried = wait_until(lambda: spoken == ["corridor"] and voice["error"] is None and len(lines) == 1, 10)
    # 2. both tries fail: the error stays visible (voice["error"]) until a message works again
    fails["left"] = 2
    say("classroom")
    # both tries logged (error lines 2 and 3), and the error stays in voice["error"]
    failed = wait_until(lambda: voice["error"] is not None and len(lines) == 3, 10)
    say("office")                                    # flaky works again: fails["left"] is 0 now
    recovered = wait_until(lambda: spoken[-1:] == ["office"] and voice["error"] is None, 10)
    # 3. the thread dies (an error that is not an Exception): the next say() starts a new thread
    def dies(text, stop_now=None):
        raise SystemExit("thread killed")
    speech.speak_once = dies
    say("bathroom")                                  # the worker does not catch SystemExit: the thread ends
    dead = wait_until(lambda: not voice["thread"].is_alive(), 5)
    speech.speak_once = flaky                        # speaking works again, for the new thread
    say("elevator")                                  # this say() must find the dead thread and start a new one
    restarted = wait_until(lambda: spoken[-1:] == ["elevator"], 10) and any("started again" in x for x in lines)
    # 4. urgent: a long message is stopped by "stairs going down" (real engine, volume 0)
    starts = {}                                      # message -> start time, message + " end" -> end time

    def timed(text, stop_now=None):
        starts[text] = time.perf_counter()
        real_speak(text, stop_now)
        starts[text + " end"] = time.perf_counter()
    speech.speak_once = timed
    long_text = "person ahead, this is a long message that takes about four seconds to say"
    say(long_text)
    wait_until(lambda: long_text in starts, 5)       # the long message has started
    time.sleep(0.6)                                  # let it speak for a moment, then the urgent message
    t_urgent = time.perf_counter()
    say("stairs going down", urgent=True)
    wait_until(lambda: "stairs going down end" in starts, 10)
    speech.speak_once = real_speak                   # put the real function back
    # how long the urgent message waited, and how long the long message played (1e9 = it never happened)
    delay = starts.get("stairs going down", 1e9) - t_urgent
    long_took = starts.get(long_text + " end", 1e9) - starts.get(long_text, 0)
    report("voice", retried and failed and recovered and dead and restarted and delay < 1.0,
           f"error retried with a fresh engine: {retried}; error shown while both tries fail: {failed}; cleared "
           f"when a message works again: {recovered}; dead thread started again: {dead and restarted}; "
           f"'stairs going down' started {delay:.2f} s after it was asked for (the long message stopped after "
           f"{long_took:.2f} s, alone it takes about 4 s)")
    threading.Event().wait(0.2)


def check_slow():
    """hat_speed() on made-up answer times (config/app.yaml: needs min_checks / stairs_window_s per second)."""
    from src.app.decide import hat_speed, new_state
    state, said, slow_at = new_state(), [], []
    t = 0.0
    # 10 answers per second for 5 s, then 2 per second for 10 s, then 10 again for 5 s, then 2 for 70 s
    for rate, seconds in ((10, 5), (2, 10), (10, 5), (2, 70)):
        for _ in range(int(rate * seconds)):
            t += 1 / rate
            _, slow, message = hat_speed(state, True, t, CFG)
            if message:
                said.append(round(t, 1))
            if slow and (not slow_at or slow_at[-1][1] is not None):
                slow_at.append([round(t, 1), None])
            if not slow and slow_at and slow_at[-1][1] is None:
                slow_at[-1][1] = round(t, 1)
    # slow from about 6 s, fast again at about 15.5 s, slow again at about 21 s: "hat slow" at 6 s and at 66 s
    ok = len(said) == 2 and 5 < said[0] < 7.5 and 65 < said[1] < 68
    report("slow", ok, f"slow (start, end): {slow_at}; 'hat slow' said at {said} s "
                       f"(needs {CFG['min_checks'] / CFG['stairs_window_s']:.1f} answers per second)")


def check_startup():
    """The start-up checks: everything loads here; a missing model gives a clear message; the Windows hint."""
    from src.app.checks import check_libraries, check_voice as voice_starts, why
    from src.app.pipeline import load_models
    libraries, voice = check_libraries(), voice_starts()
    try:
        load_models({**CFG, "yolo_onnx": "models/missing.onnx"})
        missing = "no error"
    except RuntimeError as e:
        missing = str(e)
    hint = why(OSError("[WinError 4551] An Application Control policy has blocked this file"))
    ok = not libraries and voice is None and "13_export_models.py" in missing and "start the app again" in hint
    report("startup", ok, f"libraries: {libraries or 'all load'}; voice: {voice or 'starts'}; missing model -> "
                          f"'{missing[:110]}...'; blocked file -> '...{hint[-75:]}'")


def check_camera_size():
    """Which camera is camera_index? (no FAIL: it depends on what is plugged in)."""
    from src.app.checks import check_camera
    t0 = time.time()
    problem, warning, text = check_camera(CFG["camera_index"], CFG)
    report("camera", True, f"{problem or warning or text} ({time.time() - t0:.1f} s)")


def check_heads():
    """The live app's heads (src/models/heads.py: one DINOv2 pass, then each SVM) give the same probabilities as
    the training / evaluation path (cached DINOv2 features + svm_probs, as 14 / 17) on 40 test photos per head."""
    import joblib
    from src.dataset import HEAD_CLASSES
    from src.models import backbone
    from src.models.heads import load_heads, svm_file
    from src.models.train import svm_probs
    session, heads, _ = load_heads()                 # the live app's way (on the CPU)
    worst, same, total = 0.0, 0, 0                   # largest difference, same answer, photos checked
    for head in ("stairs", "place"):
        manifest = read_csv(PROCESSED / f"{head}_manifest.csv")
        # every 5th test photo of the head, at most 40
        rows = [r for r in manifest if r["split"] == "test"][::5][:40]
        # the training way: the cached DINOv2 features of ALL the head's photos, the row of each photo, the saved SVM
        all_feats = backbone.cached_features(head, [r["path"] for r in manifest])
        index = {r["path"]: i for i, r in enumerate(manifest)}
        svm = joblib.load(svm_file(head, "DINOv2 SVM"))["model"]
        for r in rows:
            # live: read the photo and run DINOv2 + the SVM now; train: the cached features + svm_probs
            live = heads[head](backbone.features(session, cv2.imread(str(ROOT / r["path"]))))
            train = svm_probs(svm, all_feats[index[r["path"]]][None], HEAD_CLASSES[head])[0]
            # compare: the largest probability difference, and the same top class or not
            worst = max(worst, float(np.abs(live - train).max()))
            same += int(live.argmax() == train.argmax())
            total += 1
    report("heads", worst < 1e-4 and same == total,
           f"{same} of {total} test photos the same answer; largest probability difference {worst:.1e}")


def check_device():
    """The GPU (DirectML, if there is one) gives the same answers as the CPU on 60 test photos, and is timed; a GPU
    that does not work (a GPU number that does not exist) falls back to the CPU with a "GPU FAILED" warning."""
    from src.app.onnx_models import gpu_available
    from src.app.pipeline import load_models, process
    if not gpu_available():
        report("device", True, "no GPU in this onnxruntime (Linux / no DirectML): the CPU is used, nothing to compare")
        return
    on = {"obstacles": True, "stairs": True, "place": True}
    frames = [cv2.resize(f, (CFG["width"], CFG["height"])) for f in test_photos()]
    results, speed = {}, {}
    for device in ("cpu", "gpu"):
        models, _ = load_models(CFG, device)
        for f in frames[:5]:
            process(f, models, CFG, on)
        times, results[device] = [], []
        for f in frames:
            t0 = time.perf_counter()
            results[device].append(process(f, models, CFG, on))
            times.append((time.perf_counter() - t0) * 1000)
        speed[device] = np.median(times)
    worst, same, objects = 0.0, 0, 0
    for a, b in zip(results["cpu"], results["gpu"]):
        heads = ["stairs"] + (["place"] if a["place"] is not None else [])     # no place head on dark photos
        worst = max([worst] + [float(np.abs(a[h] - b[h]).max()) for h in heads])
        same += int(all(a[h].argmax() == b[h].argmax() for h in heads))
        objects += int([o["name"] for o in a["objects"]] == [o["name"] for o in b["objects"]])
    # a GPU that fails: app.load_on_device falls back to the CPU and warns
    import importlib.util
    spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)                     # only the functions: the app's main part is not run
    warnings = {}
    models, _ = app.load_on_device({**CFG, "gpu_index": 9}, "gpu", warnings)
    fell_back = models["device"] == "cpu" and "GPU FAILED" in warnings
    report("device", same == len(frames) and objects == len(frames) and worst < 1e-3 and fell_back,
           f"GPU vs CPU: the same stairs and place answers on {same} of {len(frames)} photos, the same objects on "
           f"{objects}; largest probability difference {worst:.1e}; ms per frame (light + YOLO + DINOv2 + SVMs): "
           f"CPU {speed['cpu']:.1f}, GPU {speed['gpu']:.1f}; a GPU that fails -> the CPU and a warning: {fell_back}")


def check_ignored():
    """The demo switch "show ignored objects": with it on, the 15 classes we use come out exactly the same, the
    other COCO classes come out separately (for the screen), and the decision never speaks them (here an ignored
    laptop straight ahead and close at 99 % for 2 s: no message)."""
    from src.app.decide import decide, new_state
    from src.app.pipeline import load_models, process
    models, _ = load_models(CFG, "cpu")
    off = {"obstacles": True, "stairs": False, "place": False, "ignored": False}
    same, extra, names = 0, 0, set()
    photos = test_photos()
    for f in photos:
        a, b = process(f, models, CFG, off), process(f, models, CFG, {**off, "ignored": True})
        same += int(a["objects"] == b["objects"] and a["ignored"] == [])
        extra += int(len(b["ignored"]) > 0)
        names |= {o["name"] for o in b["ignored"]}
    state, said = new_state(), []
    laptop = {"name": "laptop", "conf": 0.99, "box": (500, 400, 800, 719)}
    for k in range(60):                              # 2 s at 30 frames per second
        result = {"light": ("bright", 0.6), "objects": [], "ignored": [laptop], "stairs": None, "place": None}
        message, _ = decide(state, result, k / 30, CFG)
        said += [message] if message else []
    report("ignored", same == len(photos) and extra > 0 and not said,
           f"the 15 used classes the same on {same} of {len(photos)} photos; other objects shown on {extra} photos "
           f"({', '.join(sorted(names)[:8])}, ...); spoken for an ignored laptop straight ahead: {said or 'nothing'}")


CHECKS = {"yolo": check_yolo, "speed": check_speed, "voice": check_voice, "slow": check_slow,
          "startup": check_startup, "camera": check_camera_size, "heads": check_heads, "device": check_device,
          "ignored": check_ignored}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        CHECKS[name]()
    print("\n| check | result | details |\n|---|---|---|")
    for row in RESULTS:
        print("| " + " | ".join(row) + " |")
    sys.exit(0 if all(r[1] == "PASS" for r in RESULTS) else 1)
