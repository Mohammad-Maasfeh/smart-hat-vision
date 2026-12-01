"""Lecture: binary images and morphology. Plain NumPy (checked against OpenCV in tests/test_scratch.py)."""
import numpy as np


def otsu_threshold(gray):
    """Otsu: the threshold t (0-255) that best splits the histogram into two groups (largest variance
    BETWEEN the groups). Returns (t, binary image: True where gray > t)."""
    levels = np.clip(np.round(gray), 0, 255).astype(np.int64)
    p = np.bincount(levels.ravel(), minlength=256) / levels.size      # histogram as probabilities
    omega = np.cumsum(p)                             # share of pixels at or below t
    mu = np.cumsum(p * np.arange(256))               # their mean grey level x share
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        # why this formula: the best threshold makes the two groups as different as possible; the cumulative sums give
        # the answer for all 256 thresholds at once, without a loop
        between = (mu_total * omega - mu) ** 2 / (omega * (1 - omega))
    t = int(np.argmax(np.nan_to_num(between)))
    return t, levels > t


def erode(binary, se):
    """A pixel stays 1 only if ALL pixels under the structuring element (se, True/False, odd size) are 1.
    Shrinks shapes, removes thin bits. Outside the image counts as 1 (no shrinking at the border)."""
    h, w = binary.shape
    kh, kw = se.shape
    padded = np.pad(binary.astype(bool), ((kh // 2, kh // 2), (kw // 2, kw // 2)), constant_values=True)
    out = np.ones((h, w), dtype=bool)
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                # AND: one 0 under the structuring element is enough to make the pixel 0 (shapes shrink)
                out &= padded[i:i + h, j:j + w]
    return out


def dilate(binary, se):
    """A pixel becomes 1 if ANY pixel under the structuring element is 1. Grows shapes, fills small gaps."""
    h, w = binary.shape
    kh, kw = se.shape
    padded = np.pad(binary.astype(bool), ((kh // 2, kh // 2), (kw // 2, kw // 2)), constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                # OR: one 1 under the structuring element is enough to make the pixel 1 (shapes grow)
                out |= padded[i:i + h, j:j + w]
    return out


def opening(binary, se):
    """Erode, then dilate: removes everything smaller than the structuring element, keeps the rest.
    With a long horizontal line as se, only horizontal edges survive."""
    # why this order: erode removes the small things, dilate gives the things that survived their size back
    return dilate(erode(binary, se), se)


def closing(binary, se):
    """Dilate, then erode: fills small holes and gaps."""
    return erode(dilate(binary, se), se)
