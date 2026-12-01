"""Lecture: Hough transform -> line features, a hand-made "steps" feature for Version C. Plain NumPy. The lines come
from our classic stair detector's chain (src/scratch/stair_lines.py: blur, Sobel, Otsu, opening, Hough); there is no
library function for these numbers, so tests/test_scratch.py checks them on drawn lines with known answers."""
import numpy as np

from src.scratch.stair_lines import line_y


def main_lines(lines, width, s, min_share):
    """The Hough lines that are real edges. One edge gives several Hough peaks at slightly different angles, and a
    slanted line that crosses several edges also collects votes; so a line is kept only when it (1) has about the
    angle of the strongest line (within parallel_deg), (2) has at least min_share of its votes, and (3) does not
    cross the middle of the picture within min_gap_px of a stronger kept line (then it is the same edge).
    lines: (rho, theta, votes) from hough_lines; s: stair_lines in config/app.yaml."""
    if not lines:
        return []
    strongest = max(lines, key=lambda ln: ln[2])
    kept = []
    for rho, theta, votes in sorted(lines, key=lambda ln: -ln[2]):        # strongest first
        # why these two tests: the edges of steps are parallel, and a weak line is usually only noise
        if abs(theta - strongest[1]) > s["parallel_deg"] or votes < min_share * strongest[2]:
            continue
        y = line_y(rho, theta, width / 2)
        if all(abs(y - line_y(r, t, width / 2)) >= s["min_gap_px"] for r, t, _ in kept):
            kept.append((rho, theta, votes))
    return kept


def line_features(lines, width, height, top=0.0, bottom=1.0):
    """Line features in one sentence: how many near-horizontal lines there are (a staircase has many), how far
    apart they are, and whether the gaps get smaller toward the top or toward the bottom of the picture (steps
    further away look smaller: a clue for up vs down).
    lines: (rho, theta in degrees, votes) from our hough_lines, found in an image of width x height pixels;
    top, bottom: the band of the picture to use, as a share of its height (0 = top edge, 1 = bottom edge).
    Returns [number of lines, mean gap, gap trend]: the gaps as a share of the picture height; the trend is the
    slope of gap size against height in the picture, divided by the mean gap: > 0 = the gaps grow toward the
    bottom (they shrink toward the top), < 0 = they grow toward the top, 0 = fewer than 3 lines."""
    ys = sorted(line_y(rho, theta, width / 2) / height for rho, theta, _ in lines)   # height of each line, 0-1
    ys = np.array([y for y in ys if top <= y < bottom])
    # why gaps: steps that are further away look smaller, so the gaps change from bottom to top
    gaps = np.diff(ys)
    mean_gap = float(gaps.mean()) if len(gaps) else 0.0
    trend = 0.0
    if len(gaps) >= 2 and mean_gap > 0:
        middles = (ys[:-1] + ys[1:]) / 2              # where each gap is in the picture
        trend = float(np.polyfit(middles, gaps, 1)[0] / mean_gap)   # straight line through (where, gap size)
    return np.array([len(ys), mean_gap, trend])
