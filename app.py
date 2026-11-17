"""
Step 5: the live app (the demo). Frames from the hat webcam (or a video / a folder of photos for testing)
-> our light check, YOLO11n obstacles, the stairs and place heads (src/app/pipeline.py)
-> at most one message at a time (src/app/decide.py) -> voice (src/app/speech.py) and the screen.
Window: the video with boxes; a side panel with stairs / place / nearest obstacle / light / FPS; switches
for voice, obstacles, stairs and place; the log of spoken messages; "Save frame" and "Record"
(results/snapshots/). Settings: config/app.yaml. Tkinter is part of Python: runs on Windows and Linux.
Once before the first run: python scripts/19_export_models.py (YOLO11n as ONNX, see there).
No silent failures (2026-11-17): at the start every library, model and the voice must load (else a clear message
and "hat not ready"), and the camera must be the hat camera (else "wrong camera"); "hat ready" when all is fine.
While running: "HAT SLOW" on the screen and "hat slow" said when the stairs answers come too rarely, "VOICE FAILED"
and a beep when the voice has an error (it keeps trying), "stairs going down" stops a message being spoken.

Run: python app.py                     the hat webcam (camera_index in config/app.yaml); same as --camera
     python app.py --video walk.mp4    a video file, every frame once
     python app.py --images <folder>   photos, each one held image_hold_frames frames
     --log results/walk.txt            also write the spoken messages (with time), a status line every 2 s
                                       and the FPS to a text file (text only, no pictures)
     --seconds 120                     close by itself after 120 s (walking tests)
     --frames-dir <folder>             walking tests: also save one camera frame every frames_every_s (1 s) to this
                                       folder, OUTSIDE the project (never in git), skipping every frame in which
                                       YOLO sees a person; the file name is the time, like the --log lines
     --device cpu                      where the networks run for this run: auto / cpu / gpu (default: device in
                                       config/app.yaml; the GPU needs Windows and onnxruntime-directml)
     q or closing the window quits
"""
import sys
import time
import datetime
import argparse
import threading
from pathlib import Path
import tkinter as tk

ROOT = Path(__file__).resolve().parent              # project folder
sys.path.insert(0, str(ROOT))
from src.app.checks import check_camera, check_libraries, check_voice, stop_with  # noqa: E402 (standard library)

# start-up check 1: every library loads (Windows Smart App Control can block a file: then say so clearly)
LIBRARY_PROBLEMS = check_libraries()
if LIBRARY_PROBLEMS:
    stop_with(LIBRARY_PROBLEMS)
import cv2                                          # noqa: E402
import numpy as np                                  # noqa: E402
from PIL import Image, ImageTk                      # noqa: E402
from src.app.config import load_config              # noqa: E402
from src.app.decide import decide, hat_speed, new_state  # noqa: E402
from src.app.onnx_models import choose_device       # noqa: E402
from src.app.pipeline import load_models, process   # noqa: E402
from src.app.source import frames                   # noqa: E402
from src.app.speech import start_speaker            # noqa: E402
from src.dataset import HEAD_CLASSES                # noqa: E402

SNAPSHOTS = ROOT / "results" / "snapshots"
PRIVACY = "PRIVACY: check that no face is recognisable in {} before committing it (blur or delete it)."
FONT, BOLD = ("Arial", 11), ("Arial", 11, "bold")


def letterbox(frame, width, height):
    """The frame scaled to fit width x height with black bars. Returns (image, scale, x offset, y offset)."""
    scale = min(width / frame.shape[1], height / frame.shape[0])
    small = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    out = np.zeros((height, width, 3), np.uint8)
    ox, oy = (width - small.shape[1]) // 2, (height - small.shape[0]) // 2
    out[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    return out, scale, ox, oy


def text(img, words, x, y, size=0.6, colour=(255, 255, 255)):
    """White (or `colour`) text on a black box: readable on any background (x, y = bottom-left of the text)."""
    (w, h), base = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def percents(probs, head, n=3):
    """'down 80%, up 12%, none 8%': the n most likely classes with their probability ('-' = no checks yet)"""
    if probs is None:
        return "-"
    classes = HEAD_CLASSES[head]
    return ", ".join(f"{classes[i]} {probs[i]:.0%}" for i in np.argsort(probs)[::-1][:n])


def draw(frame, result, view, message, cfg, warnings=()):
    """The picture for the screen and the recordings: boxes with name, confidence and zone (grey = too weak for
    the voice, red = ahead and close); the averaged stairs / place answers at the top (* = certain, the voice
    may say it); the warnings in red (WRONG CAMERA, VOICE FAILED, HAT SLOW); the message just spoken at the
    bottom."""
    img, scale, ox, oy = letterbox(frame, cfg["display_width"], cfg["display_height"])
    for o in result["objects"]:
        x1, y1, x2, y2 = (int(v * scale) for v in o["box"])
        close = o["zone"] == "ahead" and o["bottom"] >= cfg["obstacle_close_bottom"]
        colour = (128, 128, 128) if o["conf"] < cfg["obstacle_min_conf"] else (0, 0, 255) if close else (0, 200, 255)
        cv2.rectangle(img, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), colour, 2)
        text(img, f"{o['name']} {o['conf']:.0%} {o['zone']}{' close' if close else ''}", x1 + ox,
             max(15, y1 + oy - 6), 0.5)
    text(img, f"stairs: {percents(view['stairs'], 'stairs', 2)}{' *' if view['stairs_certain'] else ''}", 10, 25)
    text(img, f"place: {percents(view['place'], 'place', 2)}{' *' if view['place_certain'] else ''}   "
              f"light: {view['light'] or '-'}", 10, 50)
    for i, warning in enumerate(warnings):
        text(img, warning, 10, 80 + 30 * i, 0.8, (0, 0, 255))
    if message:
        text(img, f"said: {message}", 10, cfg["display_height"] - 15, 0.8)
    return img


def build_app(args, cfg):
    """Load the models, open the frame source and build the window. Returns the ui dict that step() uses.
    Start-up checks 2 to 4 (no silent failures): every model loads and runs once (else the app stops with a clear
    message); the camera is the hat camera (else "wrong camera" on the screen and by voice); the voice starts
    (else "VOICE FAILED" on the screen and a beep). When all is fine the voice says "hat ready"."""
    warnings = {}                                    # short name on the video -> the whole text in the side panel
    models, loaded = load_on_device(cfg, args.device or cfg["device"], warnings)
    if args.video:
        kind, value = "video", args.video
    elif args.images:
        kind, value = "images", args.images
    else:
        kind, value = "camera", cfg["camera_index"]
    if kind == "camera":
        problem, warning, camera_text = check_camera(value, cfg)
        if problem:
            stop_with([problem])
        loaded.append(camera_text)
        if warning:
            warnings["WRONG CAMERA"] = warning
    voice_problem = check_voice()
    print("loaded:\n  " + "\n  ".join(loaded) + f"\nsource: {kind} {value}")
    for warning in warnings.values():
        print("WARNING: " + warning)
    ui = {"cfg": cfg, "models": models, "source": frames(kind, value, cfg), "state": new_state(),
          "warnings": warnings, "log_lock": threading.Lock(), "voice_failed": False,
          "n": 0, "fps": 0.0, "t_prev": time.time(), "t_start": time.time(),
          "writer": None, "image": None, "log": [], "ended": False,
          "log_file": open(args.log, "w", encoding="utf-8") if args.log else None, "t_status": 0.0,
          "lost_said": False,
          "frames_dir": frames_folder(args.frames_dir), "t_frame": 0.0, "frames_saved": 0, "frames_skipped": 0}
    # the voice: its errors go to the console and the --log file; a start-up problem counts as the first error
    ui["say"], ui["voice"] = start_speaker(log=lambda line: (print(line), write_log(ui, line)))
    if voice_problem:
        ui["voice"]["error"] = voice_problem
    write_log(ui, f"source: {kind} {value}")
    for line in loaded + [f"WARNING: {w}" for w in warnings.values()]:
        write_log(ui, line)

    root = tk.Tk()
    root.title("Smart Hat - live")
    ui["root"] = root
    ui["video"] = tk.Label(root, bg="black")
    ui["video"].grid(row=0, column=0, rowspan=2)
    panel = tk.Frame(root, padx=10)
    panel.grid(row=0, column=1, sticky="n")

    # what the app sees now
    ui["info"] = {}
    for name in ("Stairs", "Place", "Close ahead", "Nearest obstacle", "Light", "FPS"):
        row = tk.Frame(panel)
        row.pack(anchor="w")
        tk.Label(row, text=name + ":", width=15, anchor="w", font=BOLD).pack(side="left")
        ui["info"][name] = tk.Label(row, text="-", anchor="w", font=FONT)
        ui["info"][name].pack(side="left")
    ui["warning_label"] = tk.Label(panel, text="", fg="red", justify="left", anchor="w", font=BOLD, wraplength=380)
    ui["warning_label"].pack(anchor="w")

    # switches: voice, and each part of the pipeline
    ui["switch"] = {}
    for name in ("voice", "obstacles", "stairs", "place"):
        ui["switch"][name] = tk.BooleanVar(value=True)
        tk.Checkbutton(panel, text=f"{name} on", variable=ui["switch"][name], font=FONT,
                       command=lambda n=name: switched(ui, n)).pack(anchor="w")

    # buttons and the log of spoken messages
    buttons = tk.Frame(panel, pady=6)
    buttons.pack(anchor="w")
    tk.Button(buttons, text="Save frame", font=FONT, command=lambda: save_frame(ui)).pack(side="left")
    ui["record_button"] = tk.Button(buttons, text="Record", font=FONT, command=lambda: record(ui))
    ui["record_button"].pack(side="left", padx=6)
    tk.Label(panel, text="Spoken messages:", font=BOLD).pack(anchor="w")
    ui["log_box"] = tk.Listbox(panel, width=42, height=14, font=FONT)
    ui["log_box"].pack(anchor="w")
    tk.Label(root, text=f"source: {kind} {value}\n" + "\n".join(loaded), justify="left", anchor="w",
             font=("Arial", 8), wraplength=cfg["display_width"]).grid(row=2, column=0, columnspan=2, sticky="w")

    root.protocol("WM_DELETE_WINDOW", lambda: close(ui))
    root.bind("q", lambda event: close(ui))
    # the start-up result for the user: "wrong camera", or "hat ready" (also warms the voice up: the first message
    # of a run takes 0.9 s to start, the next ones 0.06 s)
    say_and_log(ui, "wrong camera" if "WRONG CAMERA" in warnings else "hat ready", "start")
    return ui


def load_on_device(cfg, setting, warnings):
    """The models on the GPU or the CPU (device auto / cpu / gpu, src/app/onnx_models.py). A GPU that fails at the
    start: the CPU is used and "GPU FAILED" is shown (not said: the hat still works, only slower). A model that
    fails on the CPU too: the app stops with a clear message."""
    device, warning = choose_device(setting)
    if warning:
        warnings["NO GPU"] = f"NO GPU: {warning}"
    try:
        return load_models(cfg, device)
    except RuntimeError as e:
        if device == "cpu":
            stop_with([str(e)])
        warnings["GPU FAILED"] = f"GPU FAILED, the CPU is used (slower): {e}"
        print("WARNING: " + warnings["GPU FAILED"])
    try:
        return load_models(cfg, "cpu")
    except RuntimeError as e:
        stop_with([str(e)])


def gpu_failed(ui, error):
    """The GPU failed while running (for example a driver reset): go on with the models on the CPU, shown and logged."""
    ui["warnings"]["GPU FAILED"] = f"GPU FAILED while running, now on the CPU (slower): {error}"
    write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  {ui['warnings']['GPU FAILED']}")
    ui["models"], _ = load_on_device(ui["cfg"], "cpu", ui["warnings"])


def frames_folder(folder):
    """The --frames-dir folder, made if needed; it must be outside the project, so frames never get into git."""
    if not folder:
        return None
    path = Path(folder).resolve()
    if path == ROOT or ROOT in path.parents:
        raise SystemExit("--frames-dir must be OUTSIDE the project folder (frames never go into git)")
    path.mkdir(parents=True, exist_ok=True)
    print(f"saving one camera frame per frames_every_s (config/app.yaml) to {path}, never one with a person.\n"
          + PRIVACY.format("every saved frame").replace("before committing it", "before showing it to anyone"))
    return path


def save_test_frame(ui, frame, result):
    """--frames-dir: one camera frame every frames_every_s, unless YOLO sees a person in it (or YOLO is off,
    then nobody checked). The name is the time, so it matches the --log lines."""
    now = time.time()
    if ui["frames_dir"] is None or now - ui["t_frame"] < ui["cfg"]["frames_every_s"]:
        return
    ui["t_frame"] = now
    if not ui["switch"]["obstacles"].get() or any(o["name"] == "person" for o in result["objects"]):
        ui["frames_skipped"] += 1
        return
    cv2.imwrite(str(ui["frames_dir"] / f"{datetime.datetime.now():%H-%M-%S}.jpg"), frame)
    ui["frames_saved"] += 1


def write_log(ui, line):
    """One line in the --log file (if there is one), written at once. The lock: the speech thread writes too."""
    with ui["log_lock"]:
        if ui["log_file"]:
            print(line, file=ui["log_file"], flush=True)


def switched(ui, name):
    """A switch was turned off: forget that part's old checks, so nothing stale is spoken later."""
    if not ui["switch"][name].get() and name != "voice":
        ui["state"]["obstacle" if name == "obstacles" else name].clear()
    if name == "stairs":                             # the stairs speed check starts again (hat_speed)
        ui["state"]["stairs_times"].clear()
        ui["state"]["first_t"] = None
        ui["warnings"].pop("HAT SLOW", None)


def save_frame(ui):
    """Save the picture on the screen to results/snapshots/."""
    if ui["image"] is None:
        return
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOTS / f"frame_{datetime.datetime.now():%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(str(path), ui["image"])
    print(f"saved {path.relative_to(ROOT).as_posix()}\n" + PRIVACY.format("this frame"))


def record(ui):
    """Start / stop writing the screen pictures to an mp4 in results/snapshots/ (for the report)."""
    cfg = ui["cfg"]
    if ui["writer"] is None:
        SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        ui["record_path"] = SNAPSHOTS / f"record_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4"
        ui["writer"] = cv2.VideoWriter(str(ui["record_path"]), cv2.VideoWriter_fourcc(*"mp4v"), cfg["record_fps"],
                                       (cfg["display_width"], cfg["display_height"]))
        ui["record_button"].configure(text="Stop recording")
        print(f"recording to {ui['record_path'].relative_to(ROOT).as_posix()} ...")
    else:
        ui["writer"].release()
        ui["writer"] = None
        ui["record_button"].configure(text="Record")
        print(f"saved {ui['record_path'].relative_to(ROOT).as_posix()}\n" + PRIVACY.format("this video"))


def say_and_log(ui, message, name):
    """A message: into the list on screen, the voice (if on) and the --log file. "stairs going down" is urgent: it
    stops the message being spoken (safety first)."""
    stamp = f"{datetime.datetime.now():%H:%M:%S}"
    ui["log"].append((stamp, message, name, time.time()))
    ui["log_box"].insert(0, f"{stamp}  {message}")
    ui["log_box"].delete(200, "end")                 # keep the newest 200 lines
    if ui["switch"]["voice"].get():
        ui["say"](message, urgent=message == "stairs going down")
    write_log(ui, f"{stamp}  SAID  {message}")


def voice_check(ui):
    """No silent failures: while the voice has an error, "VOICE FAILED" on the screen; a beep when it starts (the
    laptop's beep does not need the voice engine); logged. The speech thread keeps trying with a fresh engine."""
    error = ui["voice"]["error"]
    if error and not ui["voice_failed"]:
        ui["root"].bell()
        write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  VOICE FAILED: {error}")
    if error:
        ui["warnings"]["VOICE FAILED"] = f"VOICE FAILED: {error}"
    else:
        ui["warnings"].pop("VOICE FAILED", None)
    ui["voice_failed"] = bool(error)


def show(ui, image):
    """Put a picture in the window (and in the recording, if one is running)."""
    ui["image"] = image
    if ui["writer"] is not None:
        ui["writer"].write(image)
    ui["photo"] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    ui["video"].configure(image=ui["photo"])


def camera_problem(ui, status):
    """No frame from the camera: show the status on the screen; say "camera lost" once per loss."""
    cfg = ui["cfg"]
    image = np.zeros((cfg["display_height"], cfg["display_width"], 3), np.uint8)
    text(image, status, 20, cfg["display_height"] // 2, 1.0)
    show(ui, image)
    if status == "camera lost" and not ui["lost_said"]:
        ui["lost_said"] = True
        say_and_log(ui, "camera lost", status)


def step(ui):
    """Process ONE frame: pipeline, decision, voice, screen. Returns False when the source has run out."""
    item = next(ui["source"], None)
    if item is None:
        return False
    frame, name = item
    if frame is None:                                # the camera is not giving frames right now
        camera_problem(ui, name)
        return True
    ui["lost_said"] = False
    cfg = ui["cfg"]
    switches = {k: v.get() for k, v in ui["switch"].items()}

    now = time.time()
    try:
        result = process(frame, ui["models"], cfg, switches)
    except Exception as e:
        if ui["models"]["device"] != "gpu":
            raise
        gpu_failed(ui, e)                            # automatic fallback: the next frame runs on the CPU
        return True
    ui["n"] += 1
    save_test_frame(ui, frame, result)
    message, view = decide(ui["state"], result, now, cfg)
    if switches["stairs"]:                           # no silent failures: too few stairs answers -> "hat slow"
        rate, slow, slow_message = hat_speed(ui["state"], result["stairs"] is not None, now, cfg)
        need = cfg["min_checks"] / cfg["stairs_window_s"]
        if slow:
            ui["warnings"]["HAT SLOW"] = (f"HAT SLOW: {rate:.1f} stairs answers per second, needs {need:.1f}: stairs "
                                          f"may be missed (close other programs, plug in the charger)")
        else:
            ui["warnings"].pop("HAT SLOW", None)
        if slow_message:
            say_and_log(ui, slow_message, name)
    if message:
        say_and_log(ui, message, name)
    voice_check(ui)
    show(ui, draw(frame, result, view, message, cfg, list(ui["warnings"])))
    ui["warning_label"].configure(text="\n".join(ui["warnings"].values()))

    # the side panel: every answer with its % (averaged over its time window), also when the voice is quiet;
    # "-> certain" = sure enough for the voice (it still speaks only on a change, see src/app/decide.py)
    for head in ("stairs", "place"):
        sure = view[f"{head}_certain"]
        ui["info"][head.capitalize()].configure(text=f"{percents(view[head], head)}"
                                                     f"{'  -> certain: ' + sure if sure else ''}")
    close = view["obstacle"]
    ui["info"]["Close ahead"].configure(text=f"{close[0]} {close[1]:.0%}{'  -> certain' if view['obstacle_certain'] else ''}"
                                        if close else "-")
    o = result["objects"][0] if result["objects"] else None
    ui["info"]["Nearest obstacle"].configure(text=f"{o['name']} {o['conf']:.0%}, {o['zone']} ({o['angle']:+.0f} deg)"
                                             if o else "-")
    ui["info"]["Light"].configure(text=f"{result['light'][0]} (mean V {result['light'][1]:.2f})")
    t = time.time()
    ui["fps"] = 0.9 * ui["fps"] + 0.1 / max(t - ui["t_prev"], 1e-6)   # smoothed, so the number is readable
    ui["t_prev"] = t
    ui["info"]["FPS"].configure(text=f"{ui['fps']:.1f}")
    if t - ui["t_status"] >= 2:                      # status line in the log every 2 s: the averaged answers
        ui["t_status"] = t
        close = f"{view['obstacle'][0]} {view['obstacle'][1]:.0%}" if view["obstacle"] else "-"
        write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  status  stairs {percents(view['stairs'], 'stairs', 2)} "
                      f"[{view['stairs_certain'] or '-'}] | place {percents(view['place'], 'place', 2)} "
                      f"[{view['place_certain'] or '-'}] | close ahead {close} | light {result['light'][0]} | "
                      f"FPS {ui['fps']:.1f}")
    return True


def loop(ui):
    """Tkinter calls this again and again; it stops when the video or the photos run out."""
    if step(ui):
        ui["root"].after(1, loop, ui)
    else:
        ui["ended"] = time.time()                    # when the source ran out (for the FPS in the log)
        ui["info"]["FPS"].configure(text=ui["info"]["FPS"].cget("text") + " (end of source)")
        print(f"end of source: {ui['n']} frames, {ui['n'] / (time.time() - ui['t_start']):.1f} FPS on average")


def close(ui):
    """Stop a running recording, finish the log and close the window."""
    if ui["writer"] is not None:
        record(ui)
    seconds = (ui["ended"] or time.time()) - ui["t_start"]
    write_log(ui, f"end: {ui['n']} frames in {seconds:.0f} s = {ui['n'] / seconds:.1f} FPS on average")
    if ui["frames_dir"]:
        write_log(ui, f"frames: {ui['frames_saved']} saved to {ui['frames_dir']}, {ui['frames_skipped']} skipped "
                      f"(a person in view)")
    if ui["log_file"]:
        ui["log_file"].close()
    ui["root"].destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Hat live app")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", action="store_true",
                        help="the hat webcam, camera_index in config/app.yaml (the default)")
    source.add_argument("--video", help="a video file")
    source.add_argument("--images", help="a folder of photos")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"],
                        help="where the networks run, for this run only (default: device in config/app.yaml)")
    parser.add_argument("--log", help="text file for the spoken messages, status lines and FPS")
    parser.add_argument("--seconds", type=float, help="close by itself after this many seconds")
    parser.add_argument("--frames-dir", help="walking tests: save 1 frame per second (no persons) to this folder, "
                                             "outside the project")
    args = parser.parse_args()
    app = build_app(args, load_config("app"))
    app["root"].after(1, loop, app)
    if args.seconds:
        app["root"].after(int(args.seconds * 1000), lambda: close(app))
    app["root"].mainloop()
