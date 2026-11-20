"""
Full setup check: is everything installed and working? Run it on every team laptop after the install.
Prints PASS / WARN / FAIL per line and saves results/setup_check.md.
  PASS = works   WARN = works, but watch it (e.g. CPU busy with another program)   FAIL = broken

Run: python scripts/4_demo_and_tools/00_setup_check.py
"""
import os
import sys
import json
import time
import shutil
import platform
import datetime
import importlib
import importlib.metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data" / "raw"
TEST_IMAGE = ROOT / "results" / "camera_test.jpg"
EXPECTED_STAIRS = {"stairs_mendeley": 502, "stairs_roboflow/katti": 516,   # image counts as downloaded (Mendeley:
                   "stairs_roboflow/staircaseclassify": 1523}                 # 3 without label deleted, see
                                                                              # results/removed_files.md)
EXPECTED_MIT = 15620
EXPECTED_PLACES365 = 36500                           # validation set, small 256 px
rows = []                                            # (result, check, details) for the report
cfg = {}                                             # filled by check_configs


def report(result, check, details=""):
    """Print one PASS / WARN / FAIL line and keep it for results/setup_check.md."""
    print(f"{result:4s}  {check}: {details}")
    rows.append((result, check, details))


def run(check, fn):
    """Run one check; if it crashes, that is a FAIL line instead of stopping the whole script."""
    try:
        fn()
    except Exception as e:
        report("FAIL", check, f"{type(e).__name__}: {e}")


def check_cpu_load():
    """CPU load from OTHER programs. Measured first, before this script loads any model."""
    import psutil
    procs = list(psutil.process_iter(["name", "pid"]))
    for p in procs:                                  # first call starts each process' measurement
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    total = psutil.cpu_percent(interval=3)           # whole CPU over 3 seconds
    busy = []
    for p in procs:
        try:
            if p.info["pid"] not in (0, os.getpid()):   # skip "System Idle Process" and ourselves
                busy.append((p.cpu_percent(None) / psutil.cpu_count(), p.info["name"]))
        except psutil.Error:
            pass
    top = ", ".join(f"{name} {c:.0f} %" for c, name in sorted(busy, reverse=True)[:3] if c >= 1)
    if total > 30:
        report("WARN", "CPU load", f"{total:.0f} % busy (top: {top}); close heavy programs before timing anything")
    else:
        report("PASS", "CPU load", f"{total:.0f} % busy" + (f" (top: {top})" if top else ""))


def check_python():
    v = platform.python_version()
    report("PASS" if sys.version_info >= (3, 10) else "FAIL", "Python", f"{v} ({sys.executable})")


def check_packages():
    """Every package in requirements.txt must import; show its version."""
    # pip name -> the name used after "import", where the two differ
    import_name = {"opencv-python": "cv2", "scikit-learn": "sklearn", "scikit-image": "skimage",
                   "pillow": "PIL", "ImageHash": "imagehash", "PyYAML": "yaml", "onnxruntime-directml": "onnxruntime"}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()           # drop a comment at the end of the line
        if "==" not in line:                        # only the pinned lines "name==version"
            continue
        line, _, system = line.partition(";")       # 'name==version ; sys_platform == "win32"' = for one system only
        if "win32" in system and ("!=" in system) == (sys.platform == "win32"):
            continue                                # a line for the other system (Windows or Linux): not checked here
        dist, pinned = line.strip().split("==")
        try:
            # it must really import (installed is not enough), then compare the version with requirements.txt
            importlib.import_module(import_name.get(dist, dist.replace("-", "_")))
            installed = importlib.metadata.version(dist)
            if installed == pinned:
                report("PASS", f"import {dist}", installed)
            else:                                   # another version: it may still work, so only a WARN
                report("WARN", f"import {dist}", f"{installed} installed, requirements.txt says {pinned}")
        except Exception as e:
            report("FAIL", f"import {dist}", f"{type(e).__name__}: {e}")

    # parts we use later: Smart App Control can block one compiled file deep inside a package
    # (it blocked sklearn's _sorting once, then allowed it), so import them all now
    parts = ["sklearn.svm", "sklearn.model_selection", "sklearn.metrics", "sklearn.preprocessing",
             "skimage.feature", "skimage.filters", "skimage.morphology", "skimage.transform",
             "scipy.ndimage", "torchvision.models", "torchvision.transforms"]
    failed = []
    for name in parts:
        try:
            importlib.import_module(name)
        except Exception as e:
            failed.append(f"{name} ({e})")
    if failed:
        report("FAIL", "import used submodules", "; ".join(failed) +
               " (if it says 'Application Control policy': run the check again, Windows sometimes allows it later)")
    else:
        report("PASS", "import used submodules", f"{len(parts)} OK ({', '.join(parts)})")


def check_torch_device():
    """Say whether PyTorch would train on the NVIDIA GPU (CUDA) or on the CPU; both are a PASS."""
    import torch
    if torch.cuda.is_available():
        report("PASS", "torch device", f"cuda ({torch.cuda.get_device_name(0)})")
    else:
        report("PASS", "torch device", "cpu (our decision: Smart App Control blocks CUDA, see docs/gpu_options.md)")


def check_configs():
    """All three config files (app, data, train) load and have the settings the scripts need."""
    from src.app.config import load_config
    # load each file once; the later checks (YOLO, camera, data, disk) read their settings from cfg
    cfg["app"] = load_config("app")
    cfg["data"] = load_config("data")
    cfg["train"] = load_config("train")
    # the setting names each file must have (the names the scripts and the app read)
    need = {"app": ["camera_index", "width", "height", "yolo_model", "yolo_conf", "keep_classes",
                    "stairs_window_s", "place_window_s", "obstacle_window_s",
                    "light_window_s", "min_checks", "speak_min_prob", "stairs_again_after_s",
                    "stairs_flip_hold_s", "stairs_flip_gap_s", "place_hold_s", "obstacle_min_conf",
                    "obstacle_close_bottom", "obstacle_repeat_s", "min_gap_s", "too_dark_repeat_s", "camera_retry_s",
                    "qu_save_every_s", "camera_hfov_deg", "ahead_half_angle_deg", "light_dark_below",
                    "light_dim_below", "stair_lines", "display_width", "display_height", "record_fps",
                    "image_hold_s", "images_fps", "frames_every_s"],
            "data": ["cap_stairs", "cap_place", "long_side_px", "jpeg_quality", "min_short_side_px",
                     "phash_max_distance", "near_copy_min_cosine", "near_pair_check_cosine", "qu_video_frames_per_s",
                     "count_claude_suggested",
                     "only_checked_photos",
                     "seed", "public_test_fraction",
                     "val_fraction_of_train", "mit_dir", "hf_home", "place_classes", "place_other_from",
                     "stairs_none_from", "places365_dir", "places365_to_place", "places365_stairs"],
            "train": ["svm_kernels", "svm_C", "train_layers", "batch_size", "epochs", "patience", "stop_on",
                      "augment", "extra_class_weight", "lr", "weight_decay", "max_minutes_per_head",
                      "finetune_options", "options_qu_weight", "cv_folds", "choose_by", "qu_weights",
                      "speak_min_precision"]}
    # a missing name is a FAIL: a typo in a .yaml file shows up here, not hours later in a long run
    for name, keys in need.items():
        missing = [k for k in keys if k not in cfg[name]]
        report("FAIL" if missing else "PASS", f"config/{name}.yaml",
               f"missing {missing}" if missing else f"loads, {len(cfg[name])} settings")


def check_yolo():
    """YOLO11n loads and runs on our camera frame. The people in that frame are blurred (privacy), so
    we also run it on Ultralytics' own sample photo (bus.jpg) to prove it really detects."""
    import cv2
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS
    model = YOLO(str(ROOT / cfg["app"]["yolo_model"]))
    found = {}
    for name, path in [("camera_test.jpg", TEST_IMAGE), ("bus.jpg", ASSETS / "bus.jpg")]:
        img = cv2.imread(str(path))
        t0 = time.perf_counter()
        r = model(img, conf=cfg["app"]["yolo_conf"], verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        labels = [model.names[int(c)] for c in r.boxes.cls]
        found[name] = f"{len(labels)} objects {sorted(set(labels))} in {ms:.0f} ms"
    ok = "person" in found["bus.jpg"]
    report("PASS" if ok else "FAIL", "YOLO11n detects",
           f"camera_test.jpg: {found['camera_test.jpg']} (people blurred); bus.jpg: {found['bus.jpg']}")


def check_resnet():
    """ResNet-18 (ImageNet) loads and gives 512 features for our camera frame."""
    import torch
    from PIL import Image
    from torchvision.models import resnet18, ResNet18_Weights
    torch.hub.set_dir(str(ROOT / "models"))         # weights live in models/ (downloaded once)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()                   # drop the 1000-class layer -> 512 pooled features
    model.eval()
    x = weights.transforms()(Image.open(TEST_IMAGE).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        feats = model(x)
    ok = tuple(feats.shape) == (1, 512)
    report("PASS" if ok else "FAIL", "ResNet-18 features", f"shape {tuple(feats.shape)}")


def check_camera():
    """Camera opens at 1280x720 in MJPG at about 30 FPS (no frame is saved: privacy)."""
    import cv2
    from src.app.camera import open_camera
    app = cfg["app"]
    cap = open_camera(app["camera_index"], app["width"], app["height"])
    ok, frame = cap.read()
    if not ok:                                      # no picture: wrong index, or the camera is not plugged in
        cap.release()
        report("FAIL", "camera", f"index {app['camera_index']} gives no frame (change camera_index in config/app.yaml)")
        return
    for _ in range(10):                              # let auto-exposure settle
        cap.read()
    # time 60 frames: the real frames per second
    t0 = time.time()
    for _ in range(60):
        cap.read()
    fps = 60 / (time.time() - t0)
    # the video format as 4 letters packed in one number, e.g. "MJPG" (needed for 30 FPS at 1280x720)
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    cap.release()
    h, w = frame.shape[:2]
    details = f"index {app['camera_index']}, {w}x{h}, {fourcc}, {fps:.1f} FPS"
    # wrong size: FAIL (training photos and the live app both use 1280x720); slow or not MJPG: only a WARN
    if (w, h) != (app["width"], app["height"]):
        report("FAIL", "camera", details + f" (asked for {app['width']}x{app['height']})")
    elif fourcc != "MJPG" or fps < 25:
        report("WARN", "camera", details + " (expected MJPG at about 30 FPS; a dark room also lowers FPS)")
    else:
        report("PASS", "camera", details)


def check_speech():
    """Text-to-speech says "setup check" out loud. A silent engine returns almost at once, so time it."""
    from src.app.speech import speak_once
    t0 = time.time()
    speak_once("setup check")
    took = time.time() - t0
    if took < 0.4:
        report("WARN", "text-to-speech", f"finished in {took:.1f} s, probably silent: did you hear 'setup check'?")
    else:
        report("PASS", "text-to-speech", f"said 'setup check' ({took:.1f} s)")


def check_data():
    """Stairs image counts as downloaded, and all MIT and Places365 images reachable (through the junctions)."""
    # stairs: count the images of every downloaded folder and compare with the count at download time
    folders = [RAW / "stairs_mendeley"] + sorted(p for p in (RAW / "stairs_roboflow").glob("*") if p.is_dir())
    for folder in folders:
        name = folder.relative_to(RAW).as_posix()   # e.g. "stairs_roboflow/katti", the key in EXPECTED_STAIRS
        n = sum(1 for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        expected = EXPECTED_STAIRS.get(name)
        if expected is None:                         # a set added later: just report it
            report("PASS" if n else "FAIL", f"data {name}", f"{n} images (new set)")
        else:
            report("PASS" if n == expected else "FAIL", f"data {name}", f"{n} images (expected {expected})")

    # MIT Indoor 67: the image files on disk and the list in samples.json must both hold all 15620 images;
    # `where` shows the real folder when mit_dir is a junction to D:
    mit = ROOT / cfg["data"]["mit_dir"]
    where = f"{cfg['data']['mit_dir']}" + (f" -> junction to {os.path.realpath(mit)}" if os.path.isjunction(mit) else "")
    samples = json.load(open(mit / "samples.json", encoding="utf-8"))["samples"]
    n = sum(1 for p in (mit / "data").rglob("*") if p.is_file())
    ok = n == len(samples) == EXPECTED_MIT
    report("PASS" if ok else "FAIL", "data MIT Indoor 67",
           f"{n} image files, {len(samples)} in samples.json (expected {EXPECTED_MIT}) via {where}")

    # Places365 validation set: count its photos the same way (also a junction to D: on our laptop)
    places = ROOT / cfg["data"]["places365_dir"]
    where = f"{cfg['data']['places365_dir']}" + (f" -> junction to {os.path.realpath(places)}"
                                                if os.path.isjunction(places) else "")
    n = len(list((places / "val_256").glob("*.jpg")))
    report("PASS" if n == EXPECTED_PLACES365 else "FAIL", "data Places365 val",
           f"{n} image files (expected {EXPECTED_PLACES365}) via {where}")


def check_disk():
    """Free space on the drive of the project (C:) and of MIT (D:)."""
    mit = Path(os.path.realpath(ROOT / cfg["data"]["mit_dir"]))
    for drive in sorted({Path(os.path.realpath(ROOT)).anchor, mit.anchor}):
        free_gb = shutil.disk_usage(drive).free / 1e9
        report("PASS" if free_gb >= 10 else "WARN", f"free disk {drive}",
               f"{free_gb:.0f} GB" + ("" if free_gb >= 10 else " (less than 10 GB)"))


if __name__ == "__main__":
    print("Setup check (you should hear 'setup check' in the middle)\n")
    # every check runs even when an earlier one fails (run() turns a crash into a FAIL line)
    run("CPU load", check_cpu_load)                  # first: before we load models ourselves
    run("Python", check_python)
    run("packages", check_packages)
    run("torch device", check_torch_device)
    run("configs", check_configs)                   # before YOLO, camera, data and disk: they read cfg
    run("YOLO11n", check_yolo)
    run("ResNet-18", check_resnet)
    run("camera", check_camera)
    run("text-to-speech", check_speech)
    run("data", check_data)
    run("disk", check_disk)

    # summary + results/setup_check.md
    counts = {r: sum(1 for row in rows if row[0] == r) for r in ("PASS", "WARN", "FAIL")}
    summary = f"{counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL"
    print("\n" + summary)
    # the report: one table row per check ("|" in the details would break the markdown table, so it becomes "/")
    lines = ["# Setup check", "",
             f"Date: {datetime.datetime.now():%Y-%m-%d %H:%M}, laptop: {platform.node()}, "
             f"run: `python scripts/4_demo_and_tools/00_setup_check.py`", "",
             "| result | check | details |", "|---|---|---|"]
    lines += [f"| {r} | {c} | {d.replace('|', '/')} |" for r, c, d in rows]
    lines += ["", f"**{summary}**"]
    (ROOT / "results" / "setup_check.md").write_text("\n".join(lines), encoding="utf-8")
    sys.exit(1 if counts["FAIL"] else 0)            # exit code 1 when anything failed, 0 when all is fine
