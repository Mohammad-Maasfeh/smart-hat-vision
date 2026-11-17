"""Investigation (2026-11-16), items 1, 3 and 6: the app's loop (sequential: read -> models -> decide -> draw, one
after the other) against a THREADED prototype: a capture thread keeps only the newest frame, a model thread works
on the newest frame, the window shows every camera frame with the newest boxes / answers. Both use the app's own
decide() and draw(). Model variants: YOLO (format, size, device, every Nth frame, or none), heads (separate as
today or shared trunk; device), place head interval, pre-processing.
Sources: the hat camera, or a "virtual camera" that plays the test video IN REAL TIME (frames that pass while the
models work are skipped, like a camera) at --virtual-fps (the video has 10 different frames per second). With the
virtual camera the reaction time is measured: seconds from a staircase appearing in the video (up at 36.0 s,
down at 63.0 s) to the spoken message.
usage: .venv_bench\\Scripts\\python scripts/bench/threaded_pipeline.py --label x --mode threaded|sequential
         --source virtual|camera [--yolo ultralytics-pt:640:cpu | raw-onnx:320:dml1 | ultralytics-openvino:320:cpu
         | none] [--yolo-every 1] [--heads separate|shared] [--heads-device cpu|openvino|dml1]
         [--place-every-s 1.0] [--pre app|fast] [--start 30] [--seconds 40]"""
import argparse
import importlib.util
import threading
import time
import numpy as np
import cv2
import psutil
import tkinter as tk
from PIL import Image, ImageTk

from bench_lib import BENCH, BMODELS, ROOT, environment, onnx_runner, save_run, stats, yolo_runner
from src.app.camera import open_camera
from src.app.config import load_config
from src.app.decide import decide, new_state
from src.models.heads import softmax, to_input
from src.scratch.color import light_level
from src.scratch.geometry import angle_to_zone, pixel_to_angle

spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)                         # only draw(); the app's main part is not run
EVENTS = [(36.0, "stairs going up"), (63.0, "stairs going down")]   # test video: when each staircase appears
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Source:
    """Keeps the newest frame (and when it was taken) from the camera or the virtual camera, in a thread."""
    def __init__(self, kind, cfg, start, virtual_fps):
        self.kind, self.cfg, self.start, self.vfps = kind, cfg, start, virtual_fps
        self.frame, self.t, self.id, self.count = None, 0.0, 0, 0
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.t0 = None

    def video_time(self, t):
        """the test-video time shown at clock time t (virtual camera)"""
        return self.start + (t - self.t0)

    def run(self):
        if self.kind == "camera":
            cap = open_camera(self.cfg["camera_index"], self.cfg["width"], self.cfg["height"])
            for _ in range(30):
                cap.read()
            self.t0 = time.perf_counter()
            while not self.stop.is_set():
                ok, f = cap.read()
                if ok:
                    with self.lock:
                        self.frame, self.t, self.id, self.count = f, time.perf_counter(), self.id + 1, self.count + 1
            cap.release()
            return
        cap = cv2.VideoCapture(str(BENCH / "walk_test_fill.mp4"))
        vfps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(self.start * vfps))
        pos, current = int(self.start * vfps), None
        self.t0 = time.perf_counter()
        next_t = self.t0
        while not self.stop.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(max(0.0, next_t - now - 0.0005))
                continue
            want = int(self.video_time(now) * vfps)       # the video frame that is "in front of the camera" now
            while pos <= want:
                ok, f = cap.read()
                if not ok:
                    self.stop.set()
                    break
                current, pos = f, pos + 1
            with self.lock:
                self.frame, self.t, self.id, self.count = current, now, self.id + 1, self.count + 1
            next_t += 1.0 / self.vfps
        cap.release()

    def latest(self):
        with self.lock:
            return self.frame, self.t, self.id


def make_pipeline(args, cfg):
    """f(frame, step) -> the app's result dict (light, objects, stairs, place); + counts of what ran."""
    names = None
    yolo = None
    if args.yolo != "none":
        fmt, size, device = args.yolo.split(":")
        from ultralytics import YOLO
        names = YOLO(str(ROOT / "models" / "yolo11n.pt")).names
        keep = [i for i, n in names.items() if n in cfg["keep_classes"]]
        yolo = yolo_runner(fmt, int(size), device, conf=cfg["yolo_conf"], classes=keep)
    if args.heads.startswith("svm:"):                 # a candidate: one frozen backbone + two SVMs (make_svm_heads.py)
        import joblib
        name = args.heads[4:]
        trunk = onnx_runner(BMODELS / f"bb_{name}.onnx", args.heads_device)
        svms = joblib.load(BMODELS / f"svm_{name}.joblib")
        if name == "clip_vitb32":
            raise SystemExit("CLIP needs its own normalisation: not supported here")

        def svm_head(head):
            svm, order = svms[head]["svm"], svms[head]["order"]
            # logits for softmax(): the SVM's decision scores, as src/models/heads.py does for the SVM heads
            return lambda f: svm.decision_function(f.reshape(1, -1))[:, order]
        stairs_net, place_net = svm_head("stairs"), svm_head("place")
    elif args.heads == "separate":
        stairs_net = onnx_runner(ROOT / "models" / "stairs_resnet18.onnx", args.heads_device)
        place_net = onnx_runner(ROOT / "models" / "place_resnet18.onnx", args.heads_device)
        trunk = None
    else:
        trunk = onnx_runner(BMODELS / "trunk_layer3.onnx", args.heads_device)
        stairs_net = onnx_runner(BMODELS / "stairs_branch.onnx", args.heads_device)
        place_net = onnx_runner(BMODELS / "place_branch.onnx", args.heads_device)
    memory = {"objects": [], "t_place": -1e9}
    counts = {"yolo": 0, "stairs": 0, "place": 0}

    def pre(frame):
        if args.pre == "fast":
            small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
            return np.ascontiguousarray(((small - MEAN) / STD).transpose(2, 0, 1)[None])
        return to_input(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    def run(frame, step):
        out = {"light": light_level(frame[::8, ::8, ::-1], cfg["light_dark_below"], cfg["light_dim_below"]),
               "objects": memory["objects"], "stairs": None, "place": None}
        if yolo is not None and step % args.yolo_every == 0:
            objects = []
            for x1, y1, x2, y2, conf, k in yolo(frame):
                angle = float(pixel_to_angle((x1 + x2) / 2, frame.shape[1], cfg["camera_hfov_deg"]))
                objects.append({"name": names[int(k)], "conf": float(conf), "box": (int(x1), int(y1), int(x2), int(y2)),
                                "bottom": y2 / frame.shape[0], "angle": angle,
                                "zone": angle_to_zone(angle, cfg["ahead_half_angle_deg"])})
            objects.sort(key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
            memory["objects"] = out["objects"] = objects
            counts["yolo"] += 1
        x = pre(frame)
        t = trunk(x) if trunk is not None else x
        out["stairs"] = softmax(stairs_net(t)[0])
        counts["stairs"] += 1
        now = time.perf_counter()
        if now - memory["t_place"] >= args.place_every_s and out["light"][0] != "dark":
            out["place"] = softmax(place_net(t)[0])
            memory["t_place"] = now
            counts["place"] += 1
        return out
    return run, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--mode", choices=["threaded", "sequential"], default="threaded")
    p.add_argument("--source", choices=["virtual", "camera"], default="virtual")
    p.add_argument("--virtual-fps", type=float, default=30)
    p.add_argument("--yolo", default="ultralytics-pt:640:cpu")
    p.add_argument("--yolo-every", type=int, default=1)
    p.add_argument("--heads", default="separate", help="separate | shared | svm:<backbone> (make_svm_heads.py)")
    p.add_argument("--heads-device", default="cpu")
    p.add_argument("--place-every-s", type=float, default=1.0)
    p.add_argument("--pre", choices=["app", "fast"], default="app")
    p.add_argument("--start", type=float, default=30.0)
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--no-spin", action="store_true", help="ONNX Runtime threads do not spin (spin_test.py)")
    args = p.parse_args()
    if args.no_spin:
        import os
        os.environ["BENCH_ORT_NO_SPIN"] = "1"
    cfg = load_config("app")
    if args.heads.startswith("svm:"):                 # the candidate's own speak thresholds (its 5-fold CV, 0.95 rule)
        import json
        cv = json.loads((BENCH / "backbones_cv.json").read_text())
        name = args.heads[4:]
        cfg = dict(cfg, speak_min_prob={**cv["stairs"][name]["thresholds"], **cv["place"][name]["thresholds"]})
        print("speak thresholds of the candidate:", cfg["speak_min_prob"])
    env = environment(args.label)
    print(env)
    pipeline, counts = make_pipeline(args, cfg)
    src = Source(args.source, cfg, args.start, args.virtual_fps)
    threading.Thread(target=src.run, daemon=True).start()
    while src.latest()[0] is None:
        time.sleep(0.01)
    root = tk.Tk()
    label = tk.Label(root, bg="black")
    label.pack()
    state = new_state()
    shared = {"result": None, "view": None, "message": None}
    messages, latencies, model_ms, shown = [], [], [], [0]
    stop = threading.Event()
    psutil.cpu_percent(None)
    t_begin = time.perf_counter()

    def model_step(step, last_id):
        """one model pass on the newest frame (returns the id of the frame used)"""
        frame, t_frame, fid = src.latest()
        if fid == last_id:
            return last_id
        t = time.perf_counter()
        result = pipeline(frame, step)
        now = time.perf_counter()
        model_ms.append((now - t) * 1000)
        latencies.append((now - t_frame) * 1000)
        message, view = decide(state, result, now, cfg)
        if message:
            messages.append((now, message))
        shared.update(result=result, view=view, message=message or shared["message"])
        return fid

    def show(frame):
        if shared["result"] is None:
            return
        img = app.draw(frame, shared["result"], shared["view"], shared["message"], cfg)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        label.configure(image=photo)
        label.image = photo
        shown[0] += 1

    if args.mode == "threaded":
        def worker():
            step, last = 0, 0
            while not stop.is_set():
                new = model_step(step, last)
                if new == last:
                    time.sleep(0.001)
                else:
                    step, last = step + 1, new
        threading.Thread(target=worker, daemon=True).start()
        last_shown = [0]

        def ui_loop():                                 # the window: every new camera frame, newest answers on it
            if time.perf_counter() - t_begin >= args.seconds or src.stop.is_set():
                stop.set()
                root.quit()
                return
            frame, _, fid = src.latest()
            if fid != last_shown[0]:
                last_shown[0] = fid
                show(frame)
            root.after(1, ui_loop)
        root.after(1, ui_loop)
        root.mainloop()
    else:
        step, last = 0, 0
        while time.perf_counter() - t_begin < args.seconds and not src.stop.is_set():
            new = model_step(step, last)
            if new != last:
                step, last = step + 1, new
                show(src.latest()[0])
            root.update()
    src.stop.set()
    cpu = psutil.cpu_percent(None)
    dt = time.perf_counter() - t_begin
    root.destroy()
    res = {"env": env, "args": vars(args), "seconds": round(dt, 1), "cpu_load_percent": cpu,
           "camera_fps": round(src.count / dt, 2), "display_fps": round(shown[0] / dt, 2),
           "model_answers_per_s": {k: round(v / dt, 2) for k, v in counts.items()},
           "model_pass_ms": stats(model_ms), "frame_age_at_answer_ms": stats(latencies),
           "messages": [(round(src.video_time(t), 2) if args.source == "virtual" else round(t - t_begin, 2), m)
                        for t, m in messages]}
    if args.source == "virtual":                       # reaction: from the staircase appearing to the message
        for t_event, text in EVENTS:
            if t_event < args.start:
                continue
            hit = next((vt for vt, m in res["messages"] if m == text and vt >= t_event), None)
            res[f"reaction_s_{text.split()[-1]}"] = round(hit - t_event, 2) if hit is not None else None
    res["env_end"] = environment(args.label + " (end)")
    print({k: v for k, v in res.items() if k not in ("env", "env_end")})
    print("saved", save_run(f"pipeline_{args.label}", res))
