"""Step 5: the work on one frame: our from-scratch light check, YOLO11n obstacles every frame, and the two
heads on their schedule. Settings: config/app.yaml."""
import cv2
import numpy as np
from PIL import Image

from src.app.checks import why
from src.app.config import ROOT
from src.app.yolo import detect, load_yolo
from src.models.heads import load_head, to_input
from src.scratch.color import light_level
from src.scratch.geometry import angle_to_zone, pixel_to_angle


def load_models(cfg):
    """YOLO11n and the chosen model of each head. Returns (models, lines saying what was loaded).
    Every model also runs once on a grey test frame, so a model that does not load or run (missing file, or a file
    blocked by Windows) stops the app at the start with a clear message (RuntimeError) instead of failing later."""
    test = np.full((cfg["height"], cfg["width"], 3), 128, np.uint8)
    try:
        yolo = load_yolo(ROOT / cfg["yolo_onnx"])
        name_to_id = {name: i for i, name in yolo["names"].items()}
        keep_ids = [name_to_id[name] for name in cfg["keep_classes"]]   # KeyError = typo in config
        detect(yolo, test, cfg["yolo_conf"], keep_ids, cfg["yolo_iou"])
    except Exception as e:
        missing = "" if (ROOT / cfg["yolo_onnx"]).exists() else " (missing: run python scripts/19_export_models.py)"
        raise RuntimeError(f"the obstacle model {cfg['yolo_onnx']} does not work{missing}: {why(e)}")
    heads = {}
    for head in ("stairs", "place"):
        try:
            predict, text = load_head(head)
            predict(to_input(Image.fromarray(test)))
            heads[head] = (predict, text)
        except Exception as e:
            raise RuntimeError(f"the {head} head does not work: {why(e)}")
    (stairs, stairs_text), (place, place_text) = heads["stairs"], heads["place"]
    models = {"yolo": yolo, "keep_ids": keep_ids, "stairs": stairs, "place": place}
    yolo_text = (f"obstacles: YOLO11n {cfg['yolo_onnx']} (COCO, input {yolo['size'][0]} x {yolo['size'][1]}, "
                 f"{len(keep_ids)} classes kept)")
    return models, [yolo_text, stairs_text, place_text]


def process(frame, models, cfg, switches, run_place):
    """Everything we find in one frame (a BGR image). switches = which parts are on (GUI toggles);
    run_place = whether the place head runs on this frame (app.py decides, from the measured speed).
    Returns a dict:
      light:   (level, mean V) from our from-scratch light_level, on every 8th pixel (fast)
      objects: [{name, conf, box (x1, y1, x2, y2), bottom, angle, zone}], the biggest box (= nearest) first;
               bottom = bottom of the box / frame height (near 1 = the object stands close: the camera looks
               a little down, so the nearer a thing on the floor is, the lower it is in the picture)
      stairs, place: the probability of every class (HEAD_CLASSES order), or None when that head did not run
    The stairs head runs on every frame, also in the dark (stairwells are often dim); in the dark only the
    place head is skipped."""
    out = {"light": light_level(frame[::8, ::8, ::-1], cfg["light_dark_below"], cfg["light_dim_below"]),
           "objects": [], "stairs": None, "place": None}

    # obstacles: YOLO on every frame; left / ahead / right from the box centre (our pinhole camera model)
    if switches["obstacles"]:
        found = detect(models["yolo"], frame, cfg["yolo_conf"], models["keep_ids"], cfg["yolo_iou"])
        for x1, y1, x2, y2, conf, name in found:
            angle = float(pixel_to_angle((x1 + x2) / 2, frame.shape[1], cfg["camera_hfov_deg"]))
            out["objects"].append({"name": name, "conf": conf,
                                   "box": (int(x1), int(y1), int(x2), int(y2)), "bottom": y2 / frame.shape[0],
                                   "angle": angle, "zone": angle_to_zone(angle, cfg["ahead_half_angle_deg"])})
        out["objects"].sort(key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))

    # the heads: stairs on every frame, place only when asked and not in the dark (it would only guess)
    run_stairs = switches["stairs"]
    run_place = run_place and switches["place"] and out["light"][0] != "dark"
    if run_stairs or run_place:
        image = to_input(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if run_stairs:
            out["stairs"] = models["stairs"](image)
        if run_place:
            out["place"] = models["place"](image)
    return out
