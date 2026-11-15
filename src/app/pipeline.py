"""Step 5: the work on one frame: our from-scratch light check, YOLO11n obstacles every frame, and the two
heads on their schedule. Settings: config/app.yaml."""
import cv2
from PIL import Image
from ultralytics import YOLO

from src.app.config import ROOT
from src.models.heads import load_head, to_input
from src.scratch.color import light_level
from src.scratch.geometry import angle_to_zone, pixel_to_angle


def load_models(cfg):
    """YOLO11n and the chosen model of each head. Returns (models, lines saying what was loaded)."""
    yolo = YOLO(str(ROOT / cfg["yolo_model"]))
    name_to_id = {name: i for i, name in yolo.names.items()}
    keep_ids = [name_to_id[name] for name in cfg["keep_classes"]]       # KeyError = typo in config
    stairs, stairs_text = load_head("stairs")
    place, place_text = load_head("place")
    models = {"yolo": yolo, "keep_ids": keep_ids, "stairs": stairs, "place": place}
    yolo_text = f"obstacles: YOLO11n {cfg['yolo_model']} (COCO, {len(keep_ids)} classes kept)"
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
        r = models["yolo"](frame, conf=cfg["yolo_conf"], classes=models["keep_ids"], device="cpu", verbose=False)[0]
        for (x1, y1, x2, y2), conf, k in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy()):
            angle = float(pixel_to_angle((x1 + x2) / 2, frame.shape[1], cfg["camera_hfov_deg"]))
            out["objects"].append({"name": r.names[int(k)], "conf": float(conf),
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
