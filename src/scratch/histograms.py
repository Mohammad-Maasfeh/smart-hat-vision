"""Lecture: colour models -> HSV colour histograms, a hand-made colour feature for Version C.
Plain NumPy (checked against OpenCV cv2.calcHist in tests/test_scratch.py)."""
import numpy as np

from src.scratch.color import rgb_to_hsv


def histogram(values, bins, top, mask=None):
    """Share of the pixels in each of `bins` equal bins from 0 to `top` (the value `top` itself goes into the
    last bin). mask: only these pixels are counted; the shares are still of ALL pixels."""
    # why minimum: the highest value itself would fall into a bin that does not exist
    index = np.minimum((values * bins / top).astype(int), bins - 1)   # bin number of each pixel
    if mask is not None:
        index = index[mask]
    return np.bincount(index.ravel(), minlength=bins) / values.size


def hsv_histograms(rgb, bins, s_min=0.1):
    """HSV colour histograms in one sentence: how much of the picture has each colour (hue), each colourfulness
    (saturation) and each brightness (value), e.g. white walls, a grey stone staircase, a blue lecture-room seat.
    rgb: H x W x 3 (0-255). The hue counts only coloured pixels (saturation >= s_min: the hue of a grey pixel means
    nothing), so the hue part also tells how colourful the picture is. Returns 3 * bins numbers."""
    # why HSV and not RGB: colour (hue) and light (value) are apart, so a darker photo keeps its colours
    h, s, v = rgb_to_hsv(rgb)
    return np.concatenate([histogram(h, bins, 360, s >= s_min), histogram(s, bins, 1.0), histogram(v, bins, 1.0)])
