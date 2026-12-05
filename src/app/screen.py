"""The picture on the screen: the camera frame with the boxes, the answers and the warnings drawn on it (used by
app.py for the window and the recordings)."""
import cv2
import numpy as np

from src.dataset import HEAD_CLASSES


def fit_to_screen(frame, width, height):
    """The frame scaled to fit width x height with black bars. Returns (image, scale, x offset, y offset)."""
    # why the smaller one: the WHOLE frame must fit into the window; what is left stays black
    scale = min(width / frame.shape[1], height / frame.shape[0])
    small = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    out = np.zeros((height, width, 3), np.uint8)
    ox, oy = (width - small.shape[1]) // 2, (height - small.shape[0]) // 2
    out[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    return out, scale, ox, oy


def text(img, words, x, y, size=0.6, colour=(255, 255, 255)):
    """White (or `colour`) text on a black box: readable on any background (x, y = bottom-left of the text)."""
    (w, h), base = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    # why a black box behind the text: white letters alone cannot be read on a bright wall
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def percents(probs, head, n=3):
    """'down 80%, up 12%, none 8%': the n most likely classes with their probability ('-' = no checks yet)"""
    if probs is None:
        return "-"
    classes = HEAD_CLASSES[head]
    if head == "stairs" and len(probs) == 2:         # app1 (the classic detector): no direction
        classes = ["stairs (no direction)", "no stairs"]
    return ", ".join(f"{classes[i]} {probs[i]:.0%}" for i in np.argsort(probs)[::-1][:n])


def draw(frame, objects, view, message, cfg, warnings=(), ignored=(), lines=None):
    """The picture for the screen and the recordings: boxes with name, confidence and zone (grey = too weak for
    the voice, red = ahead and close); the averaged stairs / place answers at the top (* = certain, the voice
    may say it); the warnings in red (WRONG CAMERA, VOICE FAILED, HAT SLOW, ...); the message just spoken at the
    bottom. The boxes and answers are the newest ones of the model loop (from a frame a moment older).
    ignored: with "show ignored objects" on, YOLO's other COCO objects as thin grey boxes with their name (never
    spoken: they only show that the model sees more than the hat says).
    lines: only in app1, the lines of the classic detector (src/scratch/stair_lines.py, which looks only for nearly
    horizontal lines): green = the stair lines it counted as steps, red = the other lines it found, not counted;
    a small key at the bottom right says so."""
    img, scale, ox, oy = fit_to_screen(frame, cfg["display_width"], cfg["display_height"])
    if lines:
        w, h = int(frame.shape[1] * scale), int(frame.shape[0] * scale)
        for k, colour, width in (("lines", (0, 0, 255), 1), ("stair_lines", (0, 255, 0), 2)):
            for left, right in lines[k]:             # heights at the left and right edge, as shares of the height
                cv2.line(img, (ox, oy + round(left * h)), (ox + w - 1, oy + round(right * h)), colour, width)
    for o in ignored:                                # thin grey boxes first, so the real ones are drawn on top
        x1, y1, x2, y2 = (int(v * scale) for v in o["box"])
        cv2.rectangle(img, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), (170, 170, 170), 1)
        text(img, f"{o['name']} (not said)", x1 + ox, max(15, y1 + oy - 6), 0.45, (190, 190, 190))
    for o in objects:                                # the 15 used kinds: grey = unsure, orange = seen, red = close
        x1, y1, x2, y2 = (int(v * scale) for v in o["box"])
        close = o["zone"] == "ahead" and o["bottom"] >= cfg["obstacle_close_bottom"]
        # the colour shows why a box is spoken or not: grey = too unsure, orange =
        # not close ahead, red = may be spoken
        colour = (128, 128, 128) if o["conf"] < cfg["obstacle_min_conf"] else (0, 0, 255) if close else (0, 200, 255)
        cv2.rectangle(img, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), colour, 2)
        text(img, f"{o['name']} {o['conf']:.0%} {o['zone']}{' close' if close else ''}", x1 + ox,
             max(15, y1 + oy - 6), 0.5)
    # the averaged answers at the top, the warnings below them, the last spoken message at the bottom
    text(img, f"stairs: {percents(view['stairs'], 'stairs', 2)}{' *' if view['stairs_certain'] else ''}", 10, 25)
    place = "no rooms model" if cfg.get("no_rooms_model") else percents(view["place"], "place", 2)   # app1 has none
    text(img, f"place: {place}{' *' if view['place_certain'] else ''}   "
              f"light: {view['light'] or '-'}", 10, 50)
    for i, warning in enumerate(warnings):
        text(img, warning, 10, 80 + 30 * i, 0.8, (0, 0, 255))
    if message:
        text(img, f"said: {message}", 10, cfg["display_height"] - 15, 0.8)
    if lines:                                        # app1: the key of the line colours, at the bottom right
        key = (("green = stair lines (counted as steps)", (0, 255, 0)),
               ("red = other lines found (not counted)", (0, 0, 255)))
        width = max(cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for words, _ in key)
        for i, (words, colour) in enumerate(key):
            text(img, words, img.shape[1] - width - 10, img.shape[0] - 32 + 20 * i, 0.45, colour)
    return img
