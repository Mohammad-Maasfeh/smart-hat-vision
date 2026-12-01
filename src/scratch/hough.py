"""Lecture: Hough transform (line voting). Plain NumPy (checked against scikit-image in tests/test_scratch.py)."""
import numpy as np


def hough_lines(binary, thetas_deg, n_lines=10, min_votes=1, min_gap=5, min_angle_gap=5):
    """Every 1-pixel (x, y) votes for all lines rho = x cos(theta) + y sin(theta) that pass through it,
    for the angles in thetas_deg (theta = direction of the line's normal: 90 = horizontal line).
    Returns (accumulator [rho x theta], rhos, lines). lines = the n_lines strongest lines as
    (rho, theta in degrees, votes), with at least min_votes votes, and each at least min_gap rho-steps OR
    min_angle_gap angle-steps away from the stronger ones (one long edge also gets many votes at the
    angles next to it: those are the same line)."""
    ys, xs = np.nonzero(binary)
    diag = int(np.ceil(np.hypot(*binary.shape)))     # longest possible |rho|
    rhos = np.arange(-diag, diag + 1)
    thetas = np.radians(thetas_deg)
    acc = np.zeros((len(rhos), len(thetas)), dtype=np.int64)
    for t, theta in enumerate(thetas):              # one angle at a time: all pixels vote at once
        rho = np.round(xs * np.cos(theta) + ys * np.sin(theta)).astype(np.int64) + diag
        # all pixels vote at once: bincount counts how many of them chose each rho
        acc[:, t] = np.bincount(rho, minlength=len(rhos))

    # strongest lines: take the highest cell, then blank its neighbourhood so the same line is not found twice
    votes = acc.copy()
    lines = []
    while len(lines) < n_lines:
        r, t = np.unravel_index(np.argmax(votes), votes.shape)
        if votes[r, t] < min_votes:
            break
        lines.append((int(rhos[r]), float(thetas_deg[t]), int(votes[r, t])))
        # why set the neighbours to 0: one long edge gets many votes next to its
        # peak, we would find it again and again
        votes[max(0, r - min_gap):r + min_gap + 1, max(0, t - min_angle_gap):t + min_angle_gap + 1] = 0
    return acc, rhos, lines
