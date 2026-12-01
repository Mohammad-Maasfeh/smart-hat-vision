"""Lecture: convolution filters -> HOG (Histogram of Oriented Gradients), a hand-made shape feature for Version C.
Plain NumPy (checked against scikit-image in tests/test_scratch.py)."""
import numpy as np


def l2_hys(v, clip=0.2, eps=1e-5):
    """Block normalisation "L2-Hys": divide by the length of the vector, cut every value at 0.2 (so one very
    strong edge cannot dominate), divide by the length again. Makes the feature independent of the contrast."""
    v = v / np.sqrt(np.sum(v ** 2) + eps ** 2)
    # why cut at 0.2: one very strong edge (a window frame) must not drown all the others in its block
    v = np.minimum(v, clip)
    return v / np.sqrt(np.sum(v ** 2) + eps ** 2)


def cell_histograms(magnitude, direction, cell, bins=9):
    """The first half of HOG: in every cell (cell x cell pixels; whole cells only) the histogram of the gradient
    directions (bins over 0-180 degrees: an edge from dark to bright and one from bright to dark count the same),
    each pixel counted with its edge strength, averaged per pixel. Returns (cell rows, cell columns, bins)."""
    # why 0-180 and not 0-360: an edge from dark to bright and one from bright to dark are the same shape
    angle = direction % 180                          # unsigned direction, 0 <= angle < 180
    rows, cols = magnitude.shape[0] // cell, magnitude.shape[1] // cell     # whole cells only
    m = magnitude[:rows * cell, :cols * cell]
    b = np.minimum((angle[:rows * cell, :cols * cell] / (180 / bins)).astype(int), bins - 1)   # bin of each pixel
    hist = np.zeros((rows, cols, bins))
    for k in range(bins):                            # per bin: the summed strength of its pixels, per cell
        hist[:, :, k] = np.where(b == k, m, 0).reshape(rows, cell, cols, cell).sum(axis=(1, 3)) / (cell * cell)
    return hist


def hog(magnitude, direction, cell, bins=9, block=2):
    """HOG in one sentence: in every small square (cell) of the picture, a histogram of the edge directions,
    weighted by the edge strength, normalised over groups of 2 x 2 cells (blocks).
    magnitude, direction: the gradient of a gray image, e.g. from our sobel() (direction in degrees);
    cell = cell size in pixels, bins = direction bins over 0-180 degrees, block = cells per block side.
    Returns an array (block rows, block columns, block * block * bins): the normalised histograms of each block,
    blocks overlapping by one cell (like skimage.feature.hog with feature_vector=False, flattened per block)."""
    hist = cell_histograms(magnitude, direction, cell, bins)
    rows, cols = hist.shape[:2]
    # blocks of block x block cells, each normalised on its own
    out = np.zeros((rows - block + 1, cols - block + 1, block * block * bins))
    for r in range(rows - block + 1):
        for c in range(cols - block + 1):
            # why blocks: each group of 2 x 2 cells is normalised on its own, so a shadow on one side matters less
            out[r, c] = l2_hys(hist[r:r + block, c:c + block].ravel())
    return out
