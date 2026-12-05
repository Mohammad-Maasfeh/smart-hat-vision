# app.py: the Smart Hat live app with the hat's own model (DINOv2 + SVM). Open it in VS Code and press Run.
USE_VIDEO = False   # True = the demo video data/demo/demo_walk.mp4

"""
The live app (the demo). Frames from the hat webcam (or a video / a folder of photos for testing)
-> our light check, YOLO11n obstacles, the stairs and place heads (src/app/pipeline.py)
-> at most one message at a time (src/app/decide.py) -> voice (src/app/speech.py) and the screen.
Three loops work at the same time (2026-11-17), so the window stays smooth and the models always look at what is in
front of the hat NOW:
  1. camera loop (a thread): reads the camera all the time and keeps only the NEWEST frame
  2. model loop (a thread): takes the newest frame, runs the models and the decision, keeps the newest answers;
     frames that came while it was busy are simply skipped (never a queue of old frames)
  3. window loop (Tkinter, the main thread): shows every new camera frame with the newest boxes and answers
  The loops share one dictionary, ui["latest"], and take turns with one lock (threading.Lock): a loop holds the lock
  only to copy in or out, so no loop ever reads half-written data. Tkinter widgets are touched by loop 3 only.
Window: the video with boxes; a side panel with stairs / place / nearest obstacle / light / speed; switches
for voice, obstacles, stairs and place; the log of spoken messages; "Save frame" and "Record"
(results/snapshots/). Settings: config/app.yaml. Tkinter is part of Python: runs on Windows and Linux.
Once before the first run: python scripts/2_training/13_export_models.py (YOLO11n and DINOv2 as ONNX, see there).
No silent failures (2026-11-17): at the start every library, model and the voice must load (else a clear message
and "hat not ready"), the hat camera must be plugged in (Windows is asked by name before any camera is opened; else
"hat not ready") and the camera must be the hat camera (else "wrong camera"); "hat ready" when all is fine.
While running: "HAT SLOW" on the screen and "hat slow" said when the stairs answers come too rarely, "VOICE FAILED"
and a beep when the voice has an error (it keeps trying), "stairs going down" stops a message being spoken, a GPU
that fails is replaced by the CPU, any other model error is shown and "hat error" said.

Run: open app.py in VS Code and press Run (no options needed): the hat with the hat camera (camera_index in
     config/app.yaml). USE_VIDEO = True at the top of this file plays the demo video data/demo/demo_walk.mp4 instead.
     Any Python VS Code picks works: app.py starts itself again with the project's own Python (.venv).
     The six approaches we compared: open approaches/app1.py ... app6.py and press Run.
From a terminal (an option given here always wins over USE_VIDEO):
     python app.py                     the hat webcam (camera_index in config/app.yaml); same as --camera
     python app.py --video walk.mp4   a video file, played in real time like a camera
     python app.py --images <folder>   photos, each one in front of the "camera" for image_hold_s seconds
     --log results/walk.txt            also write the spoken messages (with time), a status line every 2 s
                                       and the speeds to a text file (text only, no pictures)
     --seconds 120                     close by itself after 120 s (walking tests)
     --frames-dir <folder>             walking tests: also save one camera frame every frames_every_s (1 s) to this
                                       folder, OUTSIDE the project (never in git), skipping every frame in which
                                       YOLO sees a person; the file name is the time, like the --log lines
     --device cpu                      where the networks run for this run: auto / cpu / gpu (default: device in
                                       config/app.yaml; the GPU needs Windows and onnxruntime-directml)
     --method app2                     run one of the six approaches we compared (app1 ... app6, approaches/app1.py
                                       ... app6.py, src/models/approaches.py); without it: the hat's own model
     q or closing the window quits
"""
# ---------- imports ----------
# What: the standard Python libraries first; they come with Python, so they are always there.
# Why first: the start-up check below needs only these, so it can run before the big libraries are loaded.
import os
import sys
import time
import datetime
import argparse
import threading
import subprocess
from pathlib import Path
import tkinter as tk

# ROOT = the project folder, found from where this file is, so the app works whatever folder it is started from.
ROOT = Path(__file__).resolve().parent              # project folder

# VS Code can start app.py with any Python. If it is not the project's own (.venv), start app.py again with .venv's
# Python and the same options, so the libraries and models of the project are used. (Only when app.py is started,
# not when it is imported.)
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if __name__ == "__main__" and VENV_PYTHON.exists() and not os.path.samefile(sys.prefix, VENV):
    # -E: the other Python's own settings (PYTHONHOME, PYTHONPATH) must not leak into ours
    sys.exit(subprocess.call([str(VENV_PYTHON), "-E", str(Path(__file__).resolve())] + sys.argv[1:]))

# Putting ROOT on sys.path lets Python find our own code in src/.
sys.path.insert(0, str(ROOT))
from src.app.checks import (check_camera, check_libraries, check_voice, hat_camera_plugged_in,  # noqa: E402
                            stop_with, why)         # (standard library only)

# start-up check 1: every library loads (Windows Smart App Control can block a file: then say so clearly)
LIBRARY_PROBLEMS = check_libraries()
if LIBRARY_PROBLEMS:
    stop_with(LIBRARY_PROBLEMS)
# the check passed: now the big libraries (OpenCV, NumPy, Pillow) and our own parts of the app (src/app/,
# src/models/) can be loaded safely
import cv2                                          # noqa: E402
import numpy as np                                  # noqa: E402
from PIL import Image, ImageTk                      # noqa: E402
from src.app.config import load_config              # noqa: E402
from src.app.decide import decide, hat_speed, new_state  # noqa: E402
from src.app.onnx_models import choose_device       # noqa: E402
from src.app.pipeline import load_models, process   # noqa: E402
from src.app.screen import draw, percents, text     # noqa: E402
from src.app.source import frames                   # noqa: E402
from src.app.speech import start_speaker            # noqa: E402
from src.models.approaches import METHODS, app_settings, title  # noqa: E402

# ---------- fixed values ----------
# Values that never change while the app runs: where "Save frame" and "Record" put their files, the privacy
# reminder, the window's fonts, and what the side panel shows before the models give their first answer.
SNAPSHOTS =ROOT / "results" / "snapshots"
PRIVACY = "PRIVACY: check that no face is recognisable in {} before committing it (blur or delete it)."
FONT, BOLD = ("Arial", 11), ("Arial", 11, "bold")
NO_ANSWER = {"stairs": None, "stairs_certain": None, "place": None, "place_certain": None, "obstacle": None,
             "obstacle_certain": None, "light": None}     # what the screen shows before the first model answer


# ---------- start ----------
# What: everything that happens once, before the loops start: load the models, check the camera and the voice,
# and build the window (the video, the side panel, the switches and the buttons).
# Why: a problem found here stops the app with a clear message (or shows a warning), so the hat never runs
# half-broken without a word.
def build_app(args, cfg):
    """Load the models, check the camera and the voice, and build the window. Returns the ui dict of the loops.
    Start-up checks 2 to 4 (no silent failures): every model loads and runs once (else the app stops with a clear
    message); the camera is the hat camera (else "wrong camera" on the screen and by voice); the voice starts
    (else "VOICE FAILED" on the screen and a beep). When all is fine the voice says "hat ready"."""
    warnings = {}                                    # short name on the video -> the whole text in the side panel
    models, loaded = load_on_device(cfg, args.device or cfg["device"], warnings, args.method)
    # where the frames come from: a video, a folder of photos, or (the default) the hat camera from config/app.yaml
    if args.video:
        kind, value = "video", args.video
    elif args.images:
        kind, value = "images", args.images
    else:
        kind, value = "camera", cfg["camera_index"]
    # the camera must be the hat camera (src/app/checks.py checks the picture size): a camera that does not open
    # stops the app; another camera (e.g. the laptop's) gives the "WRONG CAMERA" warning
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
    # ui: ONE dictionary that holds everything the app needs (settings, models, the newest frame and answers,
    # the switches, the counters). Every function below gets it, so nothing is hidden in global variables.
    ui = {"cfg": cfg, "models": models, "source": (kind, value), "state": new_state(), "warnings": warnings,
          "method": args.method, "ms": None,         # the approach (--method) and its time per picture
          # shared by the three loops (always with ui["lock"]): the newest frame and the newest model answers
          "latest": {"frame": None, "name": "", "frame_id": 0, "camera_frames": 0, "ended": False,
                     "objects": [], "ignored": [], "result": None, "view": NO_ANSWER, "answers": 0,
                     "message": None, "message_t": 0.0},
          # why a lock: three loops use the same dictionary; without it one loop could
          # read data that is only half written
          "lock": threading.Lock(), "log_lock": threading.Lock(), "running": True, "models_done": False,
          "switches": {"voice": True, "obstacles": True, "stairs": True, "place": True, "ignored": False},
          "cleared": set(),
          "new_lines": [], "log": [], "n": 0, "shown": 0, "shown_id": 0, "t_start": time.time(), "ended": False,
          "speeds": {"camera": 0.0, "screen": 0.0, "answers": 0.0}, "t_speeds": time.time(), "counts": (0, 0, 0),
          "writer": None, "image": None, "t_record": 0.0, "t_status": 0.0, "t_panel": 0.0,
          "lost_said": False, "voice_failed": False, "error_logged": ("", 0.0), "error_said_t": -1e9,
          "log_file": open(args.log, "w", encoding="utf-8") if args.log else None,
          "frames_dir": frames_folder(args.frames_dir), "t_frame": 0.0, "frames_saved": 0, "frames_skipped": 0}
    # the voice: its errors go to the console and the --log file; a start-up problem counts as the first error
    ui["say"], ui["voice"] = start_speaker(log=lambda line: (print(line), write_log(ui, line)))
    if voice_problem:
        ui["voice"]["error"] = voice_problem
    write_log(ui, f"source: {kind} {value}")
    if args.method:
        write_log(ui, f"approach: {title(args.method)}")
    for line in loaded + [f"WARNING: {w}" for w in warnings.values()]:
        write_log(ui, line)

    # the window (Tkinter): the banner (only with --method), the video on the left, the side panel on the right
    root = tk.Tk()
    root.title("Smart Hat - live")
    ui["root"] = root
    top = 0                                          # the first row of the window
    if args.method:                                  # --method: a banner above the video says which approach runs
        ui["banner"] = tk.Label(root, font=("Arial", 13, "bold"), fg="white",
                                bg="#1f5fa8" if args.method == "app5" else "#a83232")
        ui["banner"].grid(row=0, column=0, columnspan=2, sticky="we")
        top = 1
        show_method(ui)
    ui["video"] = tk.Label(root, bg="black")
    ui["video"].grid(row=top, column=0, rowspan=2)
    panel = tk.Frame(root, padx=10)
    panel.grid(row=top, column=1, sticky="n")

    # what the app sees now
    ui["info"] = {}
    for name in ("Stairs", "Place", "Close ahead", "Nearest obstacle", "Light", "Speed"):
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
    # demo switch, off at the start: YOLO's other COCO objects as thin grey boxes (shown, never spoken)
    ui["switch"]["ignored"] = tk.BooleanVar(value=False)
    tk.Checkbutton(panel, text="show ignored objects", variable=ui["switch"]["ignored"], font=FONT).pack(anchor="w")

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
             font=("Arial", 8), wraplength=cfg["display_width"]).grid(row=top + 2, column=0, columnspan=2, sticky="w")

    root.protocol("WM_DELETE_WINDOW", lambda: close(ui))
    root.bind("q", lambda event: close(ui))
    # the start-up result for the user: "wrong camera", or "hat ready" (also warms the voice up: the first message
    # of a run takes 0.9 s to start, the next ones 0.06 s)
    say_and_log(ui, "wrong camera" if "WRONG CAMERA" in warnings else "hat ready", "start")
    return ui


# the models on the GPU if it works, else on the CPU (used by build_app above). Why: the GPU is faster, but the
# hat must still work (only slower) on a laptop where the GPU fails
def load_on_device(cfg, setting, warnings, method=None):
    """The models on the GPU or the CPU (device auto / cpu / gpu, src/app/onnx_models.py). A GPU that fails at the
    start: the CPU is used and "GPU FAILED" is shown (not said: the hat still works, only slower). A model that
    fails on the CPU too: the app stops with a clear message."""
    device, warning = choose_device(setting)
    if warning:
        warnings["NO GPU"] = f"NO GPU: {warning}"
    try:
        return load_models(cfg, device, method)
    except RuntimeError as e:
        if device == "cpu":
            stop_with([str(e)])
        gpu_error = e
    try:
        models = load_models(cfg, "cpu", method)     # the GPU did not work: try the CPU
    except RuntimeError as e:
        stop_with([str(e)])                          # the CPU fails too: the model is the problem, not the GPU
    warnings["GPU FAILED"] = f"GPU FAILED, the CPU is used (slower): {gpu_error}"
    print("WARNING: " + warnings["GPU FAILED"])
    return models


# --frames-dir (walking tests only): the folder for the saved camera frames, checked once at the start. Why outside
# the project: frames of real corridors must never end up in git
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


# ---------- loop 1: the camera ----------
# What: a thread that reads the frames of the camera (or of the video / photos) as fast as they come.
# Why a thread of its own: reading the camera means waiting for the next frame; in its own thread that wait never
# slows the models or the window. It keeps only the NEWEST frame, so the models always see what is in front now.
def camera_loop(ui):
    """Loop 1 (thread): read the frames of the source (the camera; a video or photos in real time) and keep only
    the NEWEST one in ui["latest"]. A camera problem is kept the same way: frame None + what is wrong
    (src/app/source.py tries again and reopens the camera by itself)."""
    kind, value = ui["source"]
    try:
        for frame, name in frames(kind, value, ui["cfg"]):
            with ui["lock"]:
                latest = ui["latest"]
                # why overwrite and not queue: a blind user needs what is in front
                # NOW, not what was there a second ago
                latest["frame"], latest["name"], latest["frame_id"] = frame, name, latest["frame_id"] + 1
                if frame is not None:
                    latest["camera_frames"] += 1     # for the camera FPS
            if not ui["running"]:
                break
    except (Exception, SystemExit) as e:             # e.g. the camera does not open again: shown and said, not silent
        with ui["lock"]:
            ui["latest"].update(frame=None, name=f"camera lost ({why(e)})", frame_id=ui["latest"]["frame_id"] + 1)
    with ui["lock"]:
        ui["latest"]["ended"] = True


# ---------- loop 2: the models ----------
# What: a thread that takes the newest frame, runs the models on it (light check, YOLO obstacles, stairs, place),
# decides what to say (src/app/decide.py) and leaves the answers for the window.
# Why a thread of its own: the models need some milliseconds per frame; meanwhile the window keeps showing new
# frames, so the picture on the screen stays smooth.
def model_loop(ui):
    """Loop 2 (thread): the models and the decision on the newest frame, again and again. While the models work,
    the camera loop keeps replacing the newest frame; the frames in between are skipped."""
    done = 0                                         # the number of the last frame worked on
    while ui["running"]:
        with ui["lock"]:
            frame, name, frame_id, ended = (ui["latest"][k] for k in ("frame", "name", "frame_id", "ended"))
        if frame is None or frame_id == done:        # no new frame yet (or the camera gives none): wait a moment
            if ended:
                break
            # a very short pause: without it this waiting loop would keep one CPU core busy for nothing
            time.sleep(0.002)
            continue
        done = frame_id
        try:
            analyse(ui, frame, name)
        except Exception as e:                       # never stop without a word (see model_error)
            model_error(ui, e)
    ui["models_done"] = True


# one frame through the models and the decision (called by the model loop above): the models give numbers,
# decide() turns them into at most one message, then the voice, the log and the window get it
def analyse(ui, frame, name):
    """One frame: the models, the decision, "hat slow", the voice; the answers go to ui["latest"] for the window."""
    cfg, state = ui["cfg"], ui["state"]
    switches = dict(ui["switches"])                  # the window loop copies the switches here
    with ui["lock"]:
        cleared, ui["cleared"] = ui["cleared"], set()
    for part in cleared:                             # a switch was turned off: forget that part's old checks, so
        state["obstacle" if part == "obstacles" else part].clear()          # nothing stale is said later
        if part == "stairs":                         # the stairs speed check starts again (hat_speed)
            state["stairs_times"].clear()
            state["first_t"] = None
    now = time.time()
    # YOLO on every yolo_every-th frame only (config/app.yaml); the heads on every frame
    result = process(frame, ui["models"], cfg, switches, run_yolo=ui["n"] % cfg["yolo_every"] == 0)
    ui["n"] += 1
    if result["ms"] is not None:                     # the time per picture, smoothed so it can be read (--method)
        ui["ms"] = result["ms"] if ui["ms"] is None else 0.9 * ui["ms"] + 0.1 * result["ms"]
    save_test_frame(ui, frame, result)
    # the models only give numbers; decide() turns them into at most ONE message (averages, rules, priorities)
    message, view = decide(state, result, now, cfg)
    if switches["stairs"]:                           # no silent failures: too few stairs answers -> "hat slow"
        rate, slow, slow_message = hat_speed(state, result["stairs"] is not None, now, cfg)
        if slow:
            warn(ui, "HAT SLOW", f"HAT SLOW: {rate:.1f} stairs answers per second, needs "
                                 f"{cfg['min_checks'] / cfg['stairs_window_s']:.1f}: stairs may be missed (close "
                                 f"other programs, plug in the charger)")
        else:
            warn(ui, "HAT SLOW", None)
        if slow_message:
            say_and_log(ui, slow_message, name)
    else:
        warn(ui, "HAT SLOW", None)
    if message:
        say_and_log(ui, message, name)
    with ui["lock"]:                                 # the newest answers, for the window loop
        latest = ui["latest"]
        latest.update(result=result, view=view, answers=ui["n"])
        if result["objects"] is not None:            # YOLO ran: the newest boxes (kept until it runs again)
            latest["objects"], latest["ignored"] = result["objects"], result["ignored"]
        if message:
            latest["message"], latest["message_t"] = message, now
    if now - ui["t_status"] >= 2:                    # status line in the log every 2 s: the averaged answers
        ui["t_status"] = now
        close = f"{view['obstacle'][0]} {view['obstacle'][1]:.0%}" if view["obstacle"] else "-"
        speeds = ui["speeds"]
        write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  status  stairs {percents(view['stairs'], 'stairs', 2)} "
                      f"[{view['stairs_certain'] or '-'}] | place {percents(view['place'], 'place', 2)} "
                      f"[{view['place_certain'] or '-'}] | close ahead {close} | light {result['light'][0]} | "
                      f"camera {speeds['camera']:.1f} FPS, screen {speeds['screen']:.1f} FPS, "
                      f"answers {speeds['answers']:.1f} per s ({ui['models']['device']})")


# what to do when a model fails on a frame. Why: a hat that stops without a word is dangerous for a blind user,
# so it moves to the CPU, or shows the error and says "hat error", and keeps trying
def model_error(ui, error):
    """The models failed on a frame. On the GPU: go on with the CPU (automatic fallback). On the CPU: "MODEL ERROR"
    on the screen, the error in the log (again only when it changes or after a minute) and "hat error" said (at most
    every hat_slow_repeat_s); the next frame is tried again."""
    now = time.time()
    # why go on with the CPU and not stop: a slower hat still helps, a hat that stops without a word is dangerous
    if ui["models"]["device"] == "gpu":
        warn(ui, "GPU FAILED", f"GPU FAILED while running, now on the CPU (slower): {why(error)}")
        write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  GPU FAILED while running: {why(error)}")
        try:
            ui["models"], _ = load_models(ui["cfg"], "cpu", ui["method"])
            return
        except RuntimeError as e:
            error = e
    warn(ui, "MODEL ERROR", f"MODEL ERROR: {why(error)}")
    if why(error) != ui["error_logged"][0] or now - ui["error_logged"][1] >= 60:
        ui["error_logged"] = (why(error), now)
        write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  MODEL ERROR: {why(error)}")
    if now - ui["error_said_t"] >= ui["cfg"]["hat_slow_repeat_s"]:
        ui["error_said_t"] = now
        say_and_log(ui, "hat error", "models")


# --frames-dir (walking tests): keep one camera frame now and then, to check the answers later; never a frame
# with a person in it (privacy)
def save_test_frame(ui, frame, result):
    """--frames-dir: one camera frame every frames_every_s, unless YOLO sees a person in it, or did not check
    (obstacles off, or YOLO did not run on this frame: then the next frame is tried). The name is the time, so it
    matches the --log lines."""
    now = time.time()
    if ui["frames_dir"] is None or now - ui["t_frame"] < ui["cfg"]["frames_every_s"] or result["objects"] is None:
        return
    ui["t_frame"] = now
    if not ui["switches"]["obstacles"] or any(o["name"] == "person" for o in result["objects"]):
        ui["frames_skipped"] += 1
        return
    cv2.imwrite(str(ui["frames_dir"] / f"{datetime.datetime.now():%H-%M-%S}.jpg"), frame)
    ui["frames_saved"] += 1


# ---------- shared by the loops ----------
# Small helpers that more than one loop uses: write a line to the --log file, show or remove a warning, and say a
# message. Why in one place: every message goes the same way (voice + log file + screen), so none is lost.
def write_log(ui, line):
    """One line in the --log file (if there is one), written at once. The lock: several loops write."""
    with ui["log_lock"]:
        if ui["log_file"]:
            print(line, file=ui["log_file"], flush=True)


def warn(ui, name, words):
    """Show a warning (name in red on the video, words in the side panel); words None = the warning is over."""
    with ui["lock"]:
        if words:
            ui["warnings"][name] = words
        else:
            ui["warnings"].pop(name, None)


def say_and_log(ui, message, name):
    """A message: the voice (if on), the --log file, and the list on screen (added by the window loop).
    "stairs going down" is urgent: it stops the message being spoken (safety first)."""
    stamp = f"{datetime.datetime.now():%H:%M:%S}"
    ui["log"].append((stamp, message, name, time.time()))
    with ui["lock"]:
        ui["new_lines"].append(f"{stamp}  {message}")
    if ui["switches"]["voice"]:
        # why only this message is urgent: falling down a staircase is the worst thing that can happen to the wearer
        ui["say"](message, urgent=message == "stairs going down")
    write_log(ui, f"{stamp}  SAID  {message}")


# ---------- loop 3: the window (Tkinter, main thread) ----------
# What: every 5 ms, show the newest frame with its boxes and answers, and update the side panel.
# Why in the main thread: Tkinter lets only the main thread change the window, so loops 1 and 2 never touch it;
# they only leave their newest results in ui["latest"].
def window_loop(ui):
    """Loop 3: every few ms, show the newest camera frame with the newest answers, and update the side panel."""
    if not ui["running"]:
        return
    cfg, now = ui["cfg"], time.time()
    ui["switches"] = {k: v.get() for k, v in ui["switch"].items()}   # a copy the other loops can read
    with ui["lock"]:
        latest = dict(ui["latest"])
        new_lines, ui["new_lines"] = ui["new_lines"], []
    for line in new_lines:                           # the spoken messages, newest on top
        ui["log_box"].insert(0, line)
    ui["log_box"].delete(200, "end")                 # keep the newest 200 lines
    voice_check(ui)
    with ui["lock"]:
        warnings = dict(ui["warnings"])

    # a new camera frame: show it with the newest boxes and answers ("said: ..." for 2 s)
    if latest["frame_id"] != ui["shown_id"]:
        ui["shown_id"] = latest["frame_id"]
        if latest["frame"] is None:
            camera_problem(ui, latest["name"])
        else:
            ui["lost_said"] = False
            message = latest["message"] if now - latest["message_t"] < 2 else None
            show(ui, draw(latest["frame"], latest["objects"], latest["view"], message, cfg, list(warnings),
                          latest["ignored"] if ui["switches"]["ignored"] else [],
                          latest["result"]["lines"] if latest["result"] else None))
            ui["shown"] += 1

    # every second: the speeds; every 0.25 s: the side panel
    if now - ui["t_speeds"] >= 1:
        counts = (latest["camera_frames"], ui["shown"], latest["answers"])
        seconds = now - ui["t_speeds"]
        ui["speeds"] = {k: (c - c0) / seconds for k, c, c0 in zip(("camera", "screen", "answers"), counts, ui["counts"])}
        ui["counts"], ui["t_speeds"] = counts, now
    if now - ui["t_panel"] >= 0.25:
        ui["t_panel"] = now
        update_panel(ui, latest, warnings)

    if latest["ended"] and ui["models_done"]:        # the video or the photos ran out
        if not ui["ended"]:
            ui["ended"] = now
            ui["info"]["Speed"].configure(text=ui["info"]["Speed"].cget("text") + " (end of source)")
            print(f"end of source: {ui['n']} frames analysed, {ui['n'] / (now - ui['t_start']):.1f} per second")
        return
    # why after() and not a while loop: Tkinter has one main loop; a loop here would freeze the window
    ui["root"].after(5, window_loop, ui)


# the window loop's helpers: the side panel, the banner (--method), the voice check, putting a picture on the
# screen, and what the screen shows when the camera gives no frame
def update_panel(ui, latest, warnings):
    """The side panel: every answer with its % (averaged over its time window), also when the voice is quiet;
    "-> certain" = sure enough for the voice (it still speaks only on a change, see src/app/decide.py)."""
    view, result = latest["view"], latest["result"]
    for head in ("stairs", "place"):
        sure = view[f"{head}_certain"]
        none = head == "place" and ui["cfg"].get("no_rooms_model")   # app1 has no rooms model
        ui["info"][head.capitalize()].configure(text=f"{'no rooms model' if none else percents(view[head], head)}"
                                                     f"{'  -> certain: ' + sure if sure else ''}")
    close = view["obstacle"]
    ui["info"]["Close ahead"].configure(text=f"{close[0]} {close[1]:.0%}{'  -> certain' if view['obstacle_certain'] else ''}"
                                        if close else "-")
    o = latest["objects"][0] if latest["objects"] else None
    ui["info"]["Nearest obstacle"].configure(text=f"{o['name']} {o['conf']:.0%}, {o['zone']} ({o['angle']:+.0f} deg)"
                                             if o else "-")
    if result:
        ui["info"]["Light"].configure(text=f"{result['light'][0]} (mean V {result['light'][1]:.2f})")
    s = ui["speeds"]
    ui["info"]["Speed"].configure(text=f"camera {s['camera']:.0f} FPS, screen {s['screen']:.0f} FPS, "
                                       f"answers {s['answers']:.1f} per s ({ui['models']['device']})")
    ui["warning_label"].configure(text="\n".join(warnings.values()))
    if ui["method"]:
        show_method(ui)


def show_method(ui):
    """--method: the window title and the banner say which approach runs, and its time per picture."""
    words = title(ui["method"])
    if ui["ms"] is not None:
        words += f"  |  {ui['ms']:.0f} ms per picture"
    ui["root"].title(f"Smart Hat - {words}")
    ui["banner"].configure(text=words)


def voice_check(ui):
    """No silent failures: while the voice has an error, "VOICE FAILED" on the screen; a beep when it starts (the
    laptop's beep does not need the voice engine); logged. The speech thread keeps trying with a fresh engine."""
    error = ui["voice"]["error"]
    if error and not ui["voice_failed"]:
        ui["root"].bell()
        write_log(ui, f"{datetime.datetime.now():%H:%M:%S}  VOICE FAILED: {error}")
    warn(ui, "VOICE FAILED", f"VOICE FAILED: {error}" if error else None)
    ui["voice_failed"] = bool(error)


def show(ui, image):
    """Put a picture in the window (and in the recording, if one is running: record_fps pictures per second)."""
    ui["image"] = image
    now = time.time()
    if ui["writer"] is not None and now - ui["t_record"] >= 1 / ui["cfg"]["record_fps"]:
        ui["t_record"] = now
        ui["writer"].write(image)
    ui["photo"] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    ui["video"].configure(image=ui["photo"])


def camera_problem(ui, status):
    """No frame from the camera: show the status on the screen; say "camera lost" once per loss."""
    cfg = ui["cfg"]
    image = np.zeros((cfg["display_height"], cfg["display_width"], 3), np.uint8)
    text(image, status, 20, cfg["display_height"] // 2, 1.0)
    show(ui, image)
    if status.startswith("camera lost") and not ui["lost_said"]:
        ui["lost_said"] = True
        say_and_log(ui, "camera lost", status)


# ---------- the switches and the buttons ----------
# What happens when the user turns a switch off, or presses "Save frame" or "Record" in the side panel.
def switched(ui, name):
    """A switch was turned off: the model loop forgets that part's old checks (in analyse), so nothing stale is
    said later."""
    if not ui["switch"][name].get() and name in ("obstacles", "stairs", "place"):
        with ui["lock"]:
            ui["cleared"].add(name)
    if name == "stairs":
        warn(ui, "HAT SLOW", None)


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


# ---------- the end ----------
# Stop everything in a safe order: the loops first, then a running recording, then the last lines of the log
# (the speeds of the whole run), then the window. Why this order: nothing may still write after it is closed.
def close(ui):
    """Stop the loops, stop a running recording, finish the log and close the window."""
    if not ui["running"]:
        return
    ui["running"] = False
    for thread in ui["threads"]:                     # wait until the camera and the models have stopped
        thread.join(timeout=3)
    if ui["writer"] is not None:
        record(ui)
    seconds = (ui["ended"] or time.time()) - ui["t_start"]
    write_log(ui, f"end: {ui['n']} frames analysed in {seconds:.0f} s = {ui['n'] / seconds:.1f} per second; camera "
                  f"{ui['latest']['camera_frames'] / seconds:.1f} FPS, screen {ui['shown'] / seconds:.1f} FPS "
                  f"(networks on the {ui['models']['device']})")
    if ui["method"] and ui["ms"] is not None:
        write_log(ui, f"approach: {title(ui['method'])}: {ui['ms']:.1f} ms per picture (stairs + rooms model)")
    if ui["frames_dir"]:
        write_log(ui, f"frames: {ui['frames_saved']} saved to {ui['frames_dir']}, {ui['frames_skipped']} skipped "
                      f"(a person in view)")
    if ui["log_file"]:
        ui["log_file"].close()
    ui["root"].destroy()


# ---------- the program starts here ----------
# Read the command-line options (and the USE_VIDEO switch at the top), check that the hat camera is plugged in
# when the camera is used, build the app (the start above), start loops 1 and 2 as threads, and run
# loop 3 in the window until it closes. (This part runs only when app.py is started, not when it is imported.)
if __name__ == "__main__":
    # the command-line options (see "Run:" at the top of this file)
    parser = argparse.ArgumentParser(description="Smart Hat live app")
    source = parser.add_mutually_exclusive_group()   # at most one of --camera / --video / --images
    source.add_argument("--camera", action="store_true",
                        help="the hat webcam, camera_index in config/app.yaml (the default)")
    source.add_argument("--video", help="a video file (played in real time)")
    source.add_argument("--images", help="a folder of photos")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"],
                        help="where the networks run, for this run only (default: device in config/app.yaml)")
    parser.add_argument("--method", choices=list(METHODS),
                        help="run one of the six approaches we compared (default: the hat's own model)")
    parser.add_argument("--log", help="text file for the spoken messages, status lines and speeds")
    parser.add_argument("--seconds", type=float, help="close by itself after this many seconds")
    parser.add_argument("--frames-dir", help="walking tests: save 1 frame per second (no persons) to this folder, "
                                             "outside the project")
    args = parser.parse_args()
    # USE_VIDEO (the switch at the top): with no --camera / --video / --images, the demo video instead of the camera.
    # An option given on the command line always wins over the switch.
    if USE_VIDEO and not (args.camera or args.video or args.images):
        demo = ROOT / "data" / "demo" / "demo_walk.mp4"
        if not demo.exists():
            stop_with(["the demo video data/demo/demo_walk.mp4 is missing: run "
                       "scripts/4_demo_and_tools/26_demo_video.py once"])
        try:
            args.video = os.path.relpath(demo)       # short, as shown in the window (data\demo\demo_walk.mp4)
        except ValueError:                           # Windows: started from another drive
            args.video = str(demo)
    # the camera: only the hat camera. Windows is asked by name whether it is plugged in BEFORE any camera is
    # opened, so the laptop's own camera is never used by mistake (None = cannot tell: check_camera still runs)
    if not (args.video or args.images) and hat_camera_plugged_in() is False:
        stop_with(["the hat camera is not plugged in: plug it in, or set USE_VIDEO = True at the top of app.py "
                   "(the demo video)"])
    # load the models, run the start-up checks, build the window (a failed check stops with a clear message)
    app = build_app(args, app_settings(load_config("app"), args.method))
    # start loop 1 (camera) and loop 2 (models) as threads; loop 3 (window) runs in Tkinter's main loop
    # daemon=True: if the program ends, these threads end with it (no hidden program keeps the camera)
    app["threads"] = [threading.Thread(target=camera_loop, args=(app,), daemon=True),
                      threading.Thread(target=model_loop, args=(app,), daemon=True)]
    for t in app["threads"]:
        t.start()
    app["root"].after(5, window_loop, app)           # loop 3: first run in 5 ms, then it plans its own next run
    if args.seconds:                                 # --seconds (walking tests): close the app by itself
        app["root"].after(int(args.seconds * 1000), lambda: close(app))
    app["root"].mainloop()                           # the window runs here until close()
