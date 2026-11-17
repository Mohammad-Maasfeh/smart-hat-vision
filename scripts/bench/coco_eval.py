"""Investigation (2026-11-16), item 3: what a smaller YOLO input costs in accuracy. YOLO11n (the app's model,
Ultralytics, PyTorch, CPU) at imgsz 640 / 416 / 320 on COCO val2017 (5000 photos), scored with the official COCO
tool (pycocotools) on the 15 classes the app keeps (config/app.yaml keep_classes): AP (mAP50-95), AP50, AP for
small / medium / large objects, AR100, and the recall of LARGE objects at the app's voice confidence (0.6) --
a close obstacle is large in the frame. ONNX / OpenVINO FP32 give the same boxes (checked in variants_speed.py),
so their accuracy is the PyTorch one.
usage: .venv_bench\\Scripts\\python scripts/bench/coco_eval.py [--sizes 640,416,320] [--limit N]"""
import argparse
import json
import time
import numpy as np

from bench_lib import BENCH, ROOT, save_run
from src.app.config import load_config

COCO = BENCH / "coco"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="640,416,320")
    parser.add_argument("--limit", type=int, default=0, help="only the first N photos (quick test)")
    args = parser.parse_args()
    from pycocotools.coco import COCO as CocoApi
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    from ultralytics.data.converter import coco80_to_coco91_class
    cfg = load_config("app")
    gt = CocoApi(str(COCO / "annotations" / "instances_val2017.json"))
    to91 = coco80_to_coco91_class()
    model = YOLO(str(ROOT / "models" / "yolo11n.pt"))
    keep80 = [i for i, n in model.names.items() if n in cfg["keep_classes"]]
    keep91 = [to91[i] for i in keep80]
    ids = sorted(gt.getImgIds())[: args.limit or None]
    out = {"photos": len(ids), "classes": [model.names[i] for i in keep80], "sizes": {}}
    for size in [int(s) for s in args.sizes.split(",")]:
        dets, t0 = [], time.time()
        for img_id in ids:
            info = gt.loadImgs(img_id)[0]
            r = model(str(COCO / "val2017" / info["file_name"]), imgsz=size, conf=0.001, iou=0.7, max_det=300,
                      classes=keep80, device="cpu", verbose=False)[0]
            for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy()):
                dets.append({"image_id": img_id, "category_id": to91[int(k)], "score": float(c),
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
        minutes = (time.time() - t0) / 60
        ev = COCOeval(gt, gt.loadRes(dets) if dets else None, "bbox")
        ev.params.imgIds, ev.params.catIds = ids, keep91
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        s = ev.stats
        # recall of large objects at the voice's confidence 0.6 (IoU >= 0.5)
        ev6 = COCOeval(gt, gt.loadRes([d for d in dets if d["score"] >= 0.6]), "bbox")
        ev6.params.imgIds, ev6.params.catIds = ids, keep91
        ev6.params.areaRng, ev6.params.areaRngLbl = [[96 ** 2, 1e10]], ["large"]
        ev6.params.iouThrs = np.array([0.5])
        ev6.evaluate()
        ev6.accumulate()
        recall = ev6.eval["recall"]                    # [iou, cat, area, maxdet]
        r_large = float(np.mean(recall[0, :, 0, -1][recall[0, :, 0, -1] > -1]))
        out["sizes"][size] = {"AP": round(s[0], 4), "AP50": round(s[1], 4), "AP_small": round(s[3], 4),
                              "AP_medium": round(s[4], 4), "AP_large": round(s[5], 4), "AR100": round(s[8], 4),
                              "recall_large_at_conf_0.6_iou_0.5": round(r_large, 4), "minutes": round(minutes, 1)}
        print(size, out["sizes"][size])
    print("saved", save_run("coco_eval", out))
