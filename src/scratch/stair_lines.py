"""Classic (no deep learning) stair detector, built only from our from-scratch lecture functions:
gray -> Gaussian blur -> Sobel -> Otsu -> opening with a horizontal line -> Hough (near-horizontal only)
-> "stairs" if min_lines or more roughly parallel, roughly evenly spaced lines in the lower part of the image.
Up vs down is NOT attempted. Settings: stair_lines in config/app.yaml."""
import numpy as np

from src.scratch.binary import opening, otsu_threshold
from src.scratch.color import to_gray
from src.scratch.filters import gaussian_blur, sobel
from src.scratch.hough import hough_lines


def shrink(gray, factor):
    """Make the image `factor` times smaller by averaging factor x factor blocks (fast, keeps edges)."""
    h, w = (gray.shape[0] // factor) * factor, (gray.shape[1] // factor) * factor
    return gray[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def line_y(rho, theta_deg, x):
    """Height (row) of the line rho = x cos(theta) + y sin(theta) at column x."""
    t = np.radians(theta_deg)
    return (rho - x * np.cos(t)) / np.sin(t)


def stair_steps(lines, width, height, s):
    """From the Hough lines: keep those in the lower part, take the largest group of roughly parallel
    ones, sort them top to bottom and find the longest run with roughly even gaps (each gap at most
    spacing_ratio times its neighbour: steps further away look smaller, so not exactly even).
    Returns the lines of that run."""
    # why only the lower part: steps are on the floor; lines high in the picture are lamps, ceilings or shelves
    low = [ln for ln in lines if line_y(ln[0], ln[1], width / 2) > height * (1 - s["lower_part"])]
    best = []
    for ref in low:                                  # largest group of parallel lines
        # why parallel: the edges of one staircase all have the same direction
        group = [ln for ln in low if abs(ln[1] - ref[1]) <= s["parallel_deg"]]
        if len(group) > len(best):
            best = group
    best.sort(key=lambda ln: line_y(ln[0], ln[1], width / 2))
    ys = [line_y(ln[0], ln[1], width / 2) for ln in best]

    # longest run of neighbouring lines with roughly even gaps (two lines are always a run)
    run, longest = best[:1], best[:1]
    for i in range(1, len(best)):
        if len(run) >= 2:
            gap, before = ys[i] - ys[i - 1], ys[i - 1] - ys[i - 2]
            # why "roughly" even (a factor of 3): steps further away look smaller, so the gaps are never exactly equal
            even = gap > 0 and before > 0 and 1 / s["spacing_ratio"] <= gap / before <= s["spacing_ratio"]
            run = run + [best[i]] if even else [best[i - 1], best[i]]   # not even: a new run starts
        else:
            run = run + [best[i]]
        if len(run) > len(longest):
            longest = run
    return longest


def detect_stairs(rgb, s):
    """rgb photo (H x W x 3) -> ("stairs" or "none", steps). steps has every intermediate image for the
    demo (gray, blur, sobel, otsu, opened) and the lines (all Hough lines, the stair lines)."""
    gray = to_gray(rgb)
    # why shrink: the Hough transform gets much faster, and the edges of steps stay visible
    gray = shrink(gray, max(1, round(gray.shape[1] / s["work_width"])))   # about work_width pixels wide
    h, w = gray.shape
    blur = gaussian_blur(gray, s["blur_size"], s["blur_sigma"])           # remove fine noise
    magnitude, _ = sobel(blur)                                            # edge strength
    m = s["blur_size"] // 2 + 1          # the zero padding of blur + Sobel makes fake edges along the border
    magnitude[:m, :], magnitude[-m:, :], magnitude[:, :m], magnitude[:, -m:] = 0, 0, 0, 0
    _, edges = otsu_threshold(magnitude * 255 / max(magnitude.max(), 1e-6))   # strong edges only
    # why a 1 x 15 line: everything that is not 15 pixels wide in a row disappears, so vertical edges are gone
    opened = opening(edges, np.ones((1, s["open_length"]), dtype=bool))  # keep horizontal edges only
    # why only near-horizontal: steps seen from the front are horizontal, and fewer angles are faster
    thetas = np.arange(90 - s["max_tilt_deg"], 90 + s["max_tilt_deg"] + 1)   # near-horizontal lines
    _, _, lines = hough_lines(opened, thetas, n_lines=s["max_lines"], min_votes=s["min_votes"] * w,
                              min_gap=s["min_gap_px"], min_angle_gap=s["min_angle_gap_deg"])
    steps = stair_steps(lines, w, h, s)
    # why 4 lines: our fixed rule, fewer parallel lines are everywhere (doors, tables, shelves); the edge, Hough
    # and spacing settings were chosen on the val photos
    label = "stairs" if len(steps) >= s["min_lines"] else "none"
    return label, {"gray": gray, "blur": blur, "sobel": magnitude, "otsu": edges, "opened": opened,
                   "lines": lines, "stair_lines": steps}
