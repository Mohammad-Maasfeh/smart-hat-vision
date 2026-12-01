"""The work on one frame: our from-scratch light check, YOLO11n obstacles, and the two heads (one DINOv2
pass gives the features for both SVMs, so both heads run on every frame). Settings: config/app.yaml."""
import time
import numpy as np

from src.app.checks import why
from src.app.config import ROOT
from src.app.yolo import detect, load_yolo
from src.models import backbone
from src.models.approaches import load_approach
from src.scratch.color import light_level
from src.scratch.geometry import angle_to_zone, pixel_to_angle


def load_models(cfg, device="cpu", method=None):
    """YOLO11n and the two heads, the networks on device "cpu" or "gpu" (DirectML GPU number gpu_index in
    config/app.yaml). method = the approach (app.py --method, src/models/approaches.py; None = the hat's own model).
    Returns (models, lines saying what was loaded).
    Every model also runs once on a grey test frame, so a model that does not load or run (missing file, a file
    blocked by Windows, a GPU that fails) raises a RuntimeError with a clear message at the start, not later."""
    # a plain grey frame of the camera's size: only to see that every model runs (the answers are not used)
    test = np.full((cfg["height"], cfg["width"], 3), 128, np.uint8)
    gpu_index = cfg["gpu_index"]
    # YOLO: load it, turn the class names of keep_classes into COCO class numbers, run it once
    try:
        yolo = load_yolo(ROOT / cfg["yolo_onnx"], device, gpu_index)
        name_to_id = {name: i for i, name in yolo["names"].items()}
        keep_ids = [name_to_id[name] for name in cfg["keep_classes"]]   # KeyError = typo in config
        detect(yolo, test, cfg["yolo_conf"], keep_ids, cfg["yolo_iou"])
    except Exception as e:
        # one clear message for any error; when the file is missing, also the command that makes it
        missing = "" if (ROOT / cfg["yolo_onnx"]).exists() else " (missing: run python scripts/2_training/13_export_models.py)"
        raise RuntimeError(f"the obstacle model {cfg['yolo_onnx']} does not work{missing}: {why(e)}")
    # the heads: DINOv2 and both SVMs, run once (one DINOv2 pass gives the features for both SVMs)
    try:
        extract, heads, head_lines = load_approach(method, device, gpu_index)
        features = extract(test)
        for predict in heads.values():
            predict(features)
    except Exception as e:
        missing = "" if backbone.ONNX_PATH.exists() else " (missing: run python scripts/2_training/13_export_models.py)"
        raise RuntimeError(f"the stairs / place heads do not work{missing}: {why(e)}")
    # everything process() needs in one dict; **heads adds the "stairs" and "place" predict functions
    models = {"yolo": yolo, "keep_ids": keep_ids, "features": extract, "device": device, **heads}
    # the start-up lines: printed, written to the --log file and shown under the video (app.py)
    yolo_text = (f"obstacles: YOLO11n {cfg['yolo_onnx']} (COCO, input {yolo['size'][0]} x {yolo['size'][1]}, "
                 f"{len(keep_ids)} classes kept)")
    where = f"networks on: {'the GPU (DirectML device ' + str(gpu_index) + ')' if device == 'gpu' else 'the CPU'}"
    return models, [where, yolo_text] + head_lines


def process(frame, models, cfg, switches, run_yolo=True):
    """Everything we find in one frame (a BGR image). switches = which parts are on (GUI toggles);
    run_yolo = whether YOLO runs on this frame (app.py: every yolo_every-th frame).
    Returns a dict:
      light:   (level, mean V) from our from-scratch light_level, on every 8th pixel (fast)
      objects: [{name, conf, box (x1, y1, x2, y2), bottom, angle, zone}], the biggest box (= nearest) first;
               bottom = bottom of the box / frame height (near 1 = the object stands close: the camera looks
               a little down, so the nearer a thing on the floor is, the lower it is in the picture);
               None when YOLO did not run on this frame (not checked: nothing is counted for the voice)
      ignored: only with the switch "ignored" on (the demo's "show ignored objects"): YOLO's OTHER COCO objects,
               [{name, conf, box}], for the screen only; decide() never looks at them, so they are never spoken
      stairs, place: the probability of every class (HEAD_CLASSES order), or None when that head did not run
      ms:      the time of the stairs + rooms model on this frame (None when it did not run)
      lines:   only in app1 (the classic detector): the lines it found, for the screen
    The stairs head runs on every frame, also in the dark (stairwells are often dim); in the dark only the
    place head is skipped."""
    # why every 8th pixel: the mean brightness stays almost the same with 64 times less work (::-1 turns BGR into RGB)
    out = {"light": light_level(frame[::8, ::8, ::-1], cfg["light_dark_below"], cfg["light_dim_below"]),
           "objects": [], "ignored": [], "stairs": None, "place": None, "ms": None, "lines": None}

    # obstacles: YOLO; left / ahead / right from the box centre (our pinhole camera model)
    if switches["obstacles"] and not run_yolo:
        out["objects"] = None
    elif switches["obstacles"]:
        show_all = switches.get("ignored", False)    # the demo switch: YOLO keeps all 80 classes
        found = detect(models["yolo"], frame, cfg["yolo_conf"], None if show_all else models["keep_ids"],
                       cfg["yolo_iou"])
        for x1, y1, x2, y2, conf, name in found:
            if name not in cfg["keep_classes"]:      # an ignored class: only drawn, never spoken
                out["ignored"].append({"name": name, "conf": conf, "box": (int(x1), int(y1), int(x2), int(y2))})
                continue
            # why the centre of the box: it is the direction of the middle of the object
            angle = float(pixel_to_angle((x1 + x2) / 2, frame.shape[1], cfg["camera_hfov_deg"]))
            out["objects"].append({"name": name, "conf": conf,
                                   "box": (int(x1), int(y1), int(x2), int(y2)), "bottom": y2 / frame.shape[0],
                                   "angle": angle, "zone": angle_to_zone(angle, cfg["ahead_half_angle_deg"])})
        out["objects"].sort(key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))

    # the heads: one DINOv2 pass, then an SVM per head; place not in the dark (it would only guess)
    run_stairs = switches["stairs"]
    run_place = switches["place"] and "place" in models and out["light"][0] != "dark"   # app1 has no rooms model
    if run_stairs or run_place:
        t0 = time.perf_counter()
        # why only once per frame: both heads read the same features, so the second head costs almost nothing
        features = models["features"](frame)
        if run_stairs:
            out["stairs"] = models["stairs"](features)
            if "lines" in models:                    # app1: the lines it found
                out["lines"] = models["lines"](features)
        if run_place:
            out["place"] = models["place"](features)
        out["ms"] = (time.perf_counter() - t0) * 1000
    return out
