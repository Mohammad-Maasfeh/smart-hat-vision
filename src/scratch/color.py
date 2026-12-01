"""Lecture: image types and colour models. Plain NumPy (checked against OpenCV in tests/test_scratch.py)."""
import numpy as np


def to_gray(rgb):
    """RGB image (H x W x 3, 0-255) -> gray image (H x W, float 0-255).
    Weighted sum, because the eye is most sensitive to green: Y = 0.299 R + 0.587 G + 0.114 B."""
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def rgb_to_hsv(rgb):
    """RGB image (0-255) -> H (hue, degrees 0-360), S (saturation 0-1), V (value = brightness 0-1).
    V = largest of R, G, B; S = colourfulness = (max - min) / max; H = which colour, from the
    channel that is largest (red 0, green 120, blue 240 degrees)."""
    x = rgb.astype(np.float64) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    # V is the largest of the three colours, so a strongly coloured light also counts as light
    v = x.max(axis=2)
    c = v - x.min(axis=2)                            # chroma: max - min
    s = np.where(v > 0, c / np.maximum(v, 1e-12), 0.0)
    c_safe = np.maximum(c, 1e-12)                    # no division by zero for gray pixels
    # hue: blue first, then green, then red, so red wins when two channels are equal (same as OpenCV)
    h = np.where(v == b, (r - g) / c_safe + 4, 0.0)
    h = np.where(v == g, (b - r) / c_safe + 2, h)
    h = np.where(v == r, ((g - b) / c_safe) % 6, h)
    h = np.where(c == 0, 0.0, h) * 60                # gray pixels: hue 0
    return h, s, v


def light_level(rgb, dark_below, dim_below):
    """How much light there is, from the mean V channel (0-1): "dark", "dim" or "bright".
    The two limits come from config/app.yaml. Returns (level, mean V)."""
    # why the MEAN of V: one lamp in a dark room must not make the whole picture "bright"
    mean_v = float(rgb_to_hsv(rgb)[2].mean())
    if mean_v < dark_below:
        return "dark", mean_v
    if mean_v < dim_below:
        return "dim", mean_v
    return "bright", mean_v
