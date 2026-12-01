"""YOLO11n (COCO, ready model by Ultralytics, AGPL-3.0) on one frame, run with onnxruntime. This is our own short
version of what Ultralytics does around the network, so the live app needs neither PyTorch nor Ultralytics:
  frame -> letterbox (shrink, keep the shape, grey bars) -> network -> 2184 candidate boxes, each with a score for
  each of the 80 COCO classes -> keep the confident boxes of the classes we want -> non-maximum suppression
  (one box per object) -> boxes back in frame pixels.
Checked against Ultralytics (same ONNX file, same frames): tests/test_app.py."""
import ast
import cv2
import numpy as np

from src.app.onnx_models import open_model


def load_yolo(path, device="cpu", gpu_index=0):
    """The exported YOLO11n (scripts/2_training/13_export_models.py): the session (on the CPU or the GPU, see
    src/app/onnx_models.py), its class names and its input size."""
    session = open_model(path, device, gpu_index)
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])   # {0: 'person', 1: ...}
    height, width = session.get_inputs()[0].shape[2:]
    return {"session": session, "input": session.get_inputs()[0].name, "names": names, "size": (width, height)}


def letterbox(frame, width, height):
    """The frame shrunk to fit width x height, keeping its shape, with grey (114) bars, like Ultralytics.
    Returns (network input: 1 x 3 x height x width, RGB, 0..1), the scale, and the width of the left / top bar."""
    # why keep the shape (and not squeeze): YOLO learned from pictures with their real shape
    scale = min(width / frame.shape[1], height / frame.shape[0])
    w, h = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
    left, top = round((width - w) / 2 - 0.1), round((height - h) / 2 - 0.1)
    # grey 114 is the value of the bars in Ultralytics' own code, so our input looks the same
    canvas = np.full((height, width, 3), 114, np.uint8)
    canvas[top:top + h, left:left + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255     # BGR -> RGB, channels first
    return np.ascontiguousarray(x), scale, left, top


def nms(boxes, scores, iou_max):
    """Non-maximum suppression: keep the most confident box, drop every box that overlaps it by more than iou_max
    (the same object found again), repeat with the boxes left. boxes: N x 4 (x1, y1, x2, y2).
    Returns the row numbers of the kept boxes, most confident first."""
    # why the most confident first: it is the best box of its object, the others are compared with it
    order = np.argsort(-scores)
    keep = []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(int(best))
        # overlap = intersection / union of the best box with each box left
        w = np.clip(np.minimum(boxes[best, 2], boxes[rest, 2]) - np.maximum(boxes[best, 0], boxes[rest, 0]), 0, None)
        h = np.clip(np.minimum(boxes[best, 3], boxes[rest, 3]) - np.maximum(boxes[best, 1], boxes[rest, 1]), 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = w * h / (area[best] + area[rest] - w * h)
        # a box that overlaps the best one a lot is the same object found again: drop it
        order = rest[iou <= iou_max]
    return keep


def detect(yolo, frame, conf_min, keep_ids, iou_max):
    """The objects in one BGR frame: a list of (x1, y1, x2, y2, confidence, class name), in frame pixels.
    conf_min = smallest confidence kept, keep_ids = the COCO class numbers we want (None = all 80),
    iou_max = see nms()."""
    width, height = yolo["size"]
    x, scale, left, top = letterbox(frame, width, height)
    out = yolo["session"].run(None, {yolo["input"]: x})[0][0]   # 84 x 2184: centre x, y, width, height, 80 scores
    scores = out[4:]
    cls, conf = scores.argmax(0), scores.max(0)                 # each candidate: its best class and that score
    # why throw away early: of the 2184 candidates almost all are empty; then NMS has only a few boxes to compare
    ok = conf > conf_min
    if keep_ids is not None:                         # only the classes we want
        ok &= np.isin(cls, keep_ids)
    cx, cy, w, h = out[:4, ok]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    cls, conf = cls[ok], conf[ok]
    # back to frame pixels: remove the bars, undo the shrinking, stay inside the frame
    boxes = (boxes - [left, top, left, top]) / scale
    boxes = np.clip(boxes, 0, [frame.shape[1], frame.shape[0], frame.shape[1], frame.shape[0]])
    found = []
    for k in np.unique(cls):                                    # NMS per class: a person on a chair keeps both boxes
        mine = np.nonzero(cls == k)[0]
        for i in nms(boxes[mine], conf[mine], iou_max):
            j = mine[i]
            found.append((*boxes[j].tolist(), float(conf[j]), yolo["names"][int(k)]))
    return found
