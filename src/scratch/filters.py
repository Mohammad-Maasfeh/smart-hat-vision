"""Lecture: convolution filters and noise. Plain NumPy (checked against OpenCV in tests/test_scratch.py)."""
import numpy as np


def conv2d(img, kernel):
    """2-D convolution of a gray image with a kernel (odd size), zero padding, same output size.
    The kernel is flipped (that is what makes it a convolution and not a correlation). Instead of a loop
    over all pixels we loop over the kernel cells: each cell adds a shifted copy of the whole image times
    its weight. Same maths, much faster in NumPy."""
    kernel = np.flip(kernel)                         # flip up-down AND left-right
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    # why padding: at the border the kernel would look outside the image; there we put zeros
    padded = np.pad(img.astype(np.float64), ((py, py), (px, px)))   # zeros around the image
    h, w = img.shape
    out = np.zeros((h, w))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def gaussian_kernel(size, sigma):
    """size x size Gaussian weights (sum 1): near pixels count more than far ones."""
    ax = np.arange(size) - size // 2
    g = np.exp(-ax ** 2 / (2 * sigma ** 2))
    kernel = np.outer(g, g)
    # why divide by the sum: the weights then add up to 1, so the picture keeps its brightness
    return kernel / kernel.sum()


def gaussian_blur(img, size, sigma):
    """Smooth the image (removes small noise before edge detection)."""
    return conv2d(img, gaussian_kernel(size, sigma))


def sobel(gray):
    """Sobel edges: horizontal and vertical change of brightness.
    Returns (magnitude = edge strength, direction of the change in degrees: 0 = to the right,
    90 = downwards). The kernels are written flipped because conv2d flips them back."""
    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)   # right minus left
    ky = kx.T                                                                # below minus above
    gx, gy = conv2d(gray, kx), conv2d(gray, ky)
    # strength = length of the arrow (gx, gy), direction = its angle
    return np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))


def median_filter(gray, k):
    """k x k median: every pixel becomes the middle value of its neighbourhood. Removes salt-and-pepper
    noise but keeps edges sharp (a mean would blur them). Border: the edge pixels are repeated."""
    p = k // 2
    padded = np.pad(gray, p, mode="edge")
    h, w = gray.shape
    windows = np.stack([padded[i:i + h, j:j + w] for i in range(k) for j in range(k)])   # k*k shifted copies
    # why the median: one wrong white or black pixel cannot change the MIDDLE value, but it would change a mean
    return np.median(windows, axis=0)
