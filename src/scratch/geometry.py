"""Lecture: image formation (pinhole camera) and image arithmetic + rotation. Plain NumPy
(checked against OpenCV in tests/test_scratch.py)."""
import numpy as np


def pixel_to_angle(x, width, fov_deg):
    """Horizontal angle (degrees) of the ray through pixel column x, pinhole camera model:
    focal length f = (width / 2) / tan(fov / 2) in pixels, angle = atan((x - centre) / f).
    Negative = left of the camera's centre line, positive = right."""
    # why tan and arctan (and not a simple rule of three): a lens maps angles to a FLAT sensor, so
    # pixels far from the centre cover a smaller angle
    f = (width / 2) / np.tan(np.radians(fov_deg) / 2)
    return np.degrees(np.arctan((x - width / 2) / f))


def angle_to_zone(angle_deg, ahead_half_deg):
    """"left", "ahead" or "right": ahead = within +- ahead_half_deg of straight ahead."""
    # negative = left of the middle, positive = right (see pixel_to_angle)
    if angle_deg < -ahead_half_deg:
        return "left"
    if angle_deg > ahead_half_deg:
        return "right"
    return "ahead"


def normalize_brightness(gray, target_mean):
    """Image arithmetic: multiply every pixel so the mean brightness becomes target_mean (0-255), so dark and
    bright frames look alike. Results are rounded and kept in 0-255."""
    gain = target_mean / max(float(gray.mean()), 1e-6)
    return np.clip(np.round(gray.astype(np.float64) * gain), 0, 255).astype(np.uint8)


def rotate(img, angle_deg):
    """Rotate an image around its centre (positive = counter-clockwise, as on screen), same size, black
    corners. Backward mapping: for every OUTPUT pixel we compute where it comes from in the input
    (rotation by -angle) and take the nearest input pixel, so there are no holes."""
    h, w = img.shape[:2]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    a = np.radians(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w]                      # coordinates of every output pixel
    # inverse rotation (y axis points down in images, hence the signs)
    src_x = np.cos(a) * (xs - cx) - np.sin(a) * (ys - cy) + cx
    src_y = np.sin(a) * (xs - cx) + np.cos(a) * (ys - cy) + cy
    # why backward (from output to input): going forward would leave holes between the rounded pixels
    src_x, src_y = np.round(src_x).astype(int), np.round(src_y).astype(int)
    inside = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
    out = np.zeros_like(img)
    out[inside] = img[src_y[inside], src_x[inside]]
    return out
