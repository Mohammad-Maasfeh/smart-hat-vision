"""
Step 4: check every from-scratch lecture function (src/scratch/) against OpenCV / scikit-image on 5 real
photos: an up and a down staircase (Mendeley), a corridor (MIT), a bathroom (Places365) and a frame from
our webcam (1280x720, results/camera_test.jpg). Every function gets the SAME input as the library.
Prints a markdown table (copied into results/from_scratch.md); every row must say PASS.

Run: python tests/test_scratch.py
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from skimage.transform import hough_line

ROOT = Path(__file__).resolve().parents[1]          # project folder
sys.path.insert(0, str(ROOT))
from src.scratch.binary import closing, dilate, erode, opening, otsu_threshold  # noqa: E402
from src.scratch.color import light_level, rgb_to_hsv, to_gray  # noqa: E402
from src.scratch.filters import conv2d, gaussian_blur, gaussian_kernel, median_filter, sobel  # noqa: E402
from src.scratch.geometry import angle_to_zone, normalize_brightness, pixel_to_angle, rotate  # noqa: E402
from src.scratch.hough import hough_lines  # noqa: E402

PHOTOS = ["data/raw/stairs_mendeley/Staircase Dataset/021e768d7d819b45_output.jpg",   # up
          "data/raw/stairs_mendeley/Staircase Dataset/058d115cc296b82c_output.jpg",   # down
          "data/raw/mit_indoor67/data/data_10/003.jpg",                                # corridor
          "data/raw/places365/val_256/Places365_val_00000463.jpg",                     # bathroom
          "results/camera_test.jpg"]                                                   # our webcam


def mad(a, b):
    """mean absolute difference"""
    return float(np.mean(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def share_different(a, b):
    """share of pixels where two binary / integer images differ"""
    return float(np.mean(np.asarray(a) != np.asarray(b)))


def check_photo(rgb):
    """All measures for one photo: {row name: value}. Lower is better everywhere."""
    out = {}
    gray8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)    # the library's gray: same input for every filter
    gray = gray8.astype(np.float64)

    # colour models
    out["to_gray"] = mad(to_gray(rgb), gray8)
    h, s, v = rgb_to_hsv(rgb)
    cv_hsv = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)   # float: H 0-360, S and V 0-1
    coloured = s > 0.05                              # hue means nothing for gray pixels
    dh = np.abs(h - cv_hsv[..., 0])[coloured]
    out["rgb_to_hsv H"] = float(np.minimum(dh, 360 - dh).mean())
    out["rgb_to_hsv S, V"] = max(mad(s, cv_hsv[..., 1]), mad(v, cv_hsv[..., 2]))
    out["light_level"] = abs(light_level(rgb, 0.2, 0.4)[1] - float(cv_hsv[..., 2].mean()))

    # convolution filters and noise
    kernel = np.random.default_rng(0).normal(size=(5, 5))       # not symmetric: checks the flip too
    out["conv2d"] = mad(conv2d(gray, kernel), cv2.filter2D(gray, -1, np.flip(kernel), borderType=cv2.BORDER_CONSTANT))
    out["gaussian_blur"] = mad(gaussian_blur(gray, 5, 1.0),
                               cv2.GaussianBlur(gray, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT))
    magnitude, direction = sobel(gray)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_CONSTANT)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_CONSTANT)
    out["sobel magnitude"] = mad(magnitude, np.hypot(gx, gy))
    edge = magnitude > 1
    out["sobel direction"] = mad(direction[edge], np.degrees(np.arctan2(gy, gx))[edge])
    out["median_filter"] = mad(median_filter(gray8, 5), cv2.medianBlur(gray8, 5))

    # binary images and morphology (on the Otsu image of the photo)
    t, binary = otsu_threshold(gray8)
    cv_t, cv_binary = cv2.threshold(gray8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out["otsu_threshold t"] = abs(t - cv_t)
    out["otsu_threshold image"] = share_different(binary, cv_binary > 0)
    b8 = binary.astype(np.uint8)
    square, line = np.ones((3, 3), bool), np.ones((1, 15), bool)
    out["erode"] = share_different(erode(binary, square), cv2.erode(b8, square.astype(np.uint8)) > 0)
    out["dilate"] = share_different(dilate(binary, square), cv2.dilate(b8, square.astype(np.uint8)) > 0)
    out["opening"] = share_different(opening(binary, line),
                                     cv2.morphologyEx(b8, cv2.MORPH_OPEN, line.astype(np.uint8)) > 0)
    out["closing"] = share_different(closing(binary, line),
                                     cv2.morphologyEx(b8, cv2.MORPH_CLOSE, line.astype(np.uint8)) > 0)

    # Hough transform: the same edge image, every angle -90 .. 89 degrees
    edges = cv2.Canny(gray8, 100, 200) > 0
    thetas = np.arange(-90, 90)
    acc, _, lines = hough_lines(edges, thetas, n_lines=1)
    sk_acc, _, _ = hough_line(edges, theta=np.radians(thetas))
    out["hough_lines votes"] = float(np.abs(acc - sk_acc).sum() / (2 * acc.sum()))
    out["hough_lines strongest"] = float(lines[0][2] != sk_acc.max())

    # image arithmetic + rotation
    gain = 110 / gray8.mean()
    out["normalize_brightness"] = mad(normalize_brightness(gray8, 110), cv2.convertScaleAbs(gray8, alpha=gain))
    hh, ww = gray8.shape
    matrix = cv2.getRotationMatrix2D(((ww - 1) / 2, (hh - 1) / 2), 15, 1)
    out["rotate"] = share_different(rotate(gray8, 15), cv2.warpAffine(gray8, matrix, (ww, hh), flags=cv2.INTER_NEAREST))
    return out


# row name -> (compared with, measure, limit)
ROWS = {
    "to_gray": ("cv2.cvtColor RGB2GRAY", "mean abs. difference (0-255)", 0.5),
    "rgb_to_hsv H": ("cv2.cvtColor RGB2HSV (float)", "mean hue difference, degrees", 0.01),
    "rgb_to_hsv S, V": ("cv2.cvtColor RGB2HSV (float)", "mean abs. difference (0-1)", 1e-5),   # cv2: 32-bit floats
    "light_level": ("mean V of cv2 HSV", "difference of mean V (0-1)", 1e-6),
    "conv2d": ("cv2.filter2D, zero border", "mean abs. difference", 1e-9),
    "gaussian_blur": ("cv2.GaussianBlur, zero border", "mean abs. difference", 1e-9),
    "sobel magnitude": ("cv2.Sobel dx, dy", "mean abs. difference", 1e-9),
    "sobel direction": ("cv2.Sobel dx, dy", "mean abs. difference, degrees", 1e-9),
    "median_filter": ("cv2.medianBlur 5x5", "mean abs. difference", 0),
    "otsu_threshold t": ("cv2.threshold OTSU", "threshold difference", 0),
    "otsu_threshold image": ("cv2.threshold OTSU", "share of pixels different", 0),
    "erode": ("cv2.erode 3x3", "share of pixels different", 0),
    "dilate": ("cv2.dilate 3x3", "share of pixels different", 0),
    "opening": ("cv2.morphologyEx 1x15 line", "share of pixels different", 0),
    "closing": ("cv2.morphologyEx 1x15 line", "share of pixels different", 0),
    "hough_lines votes": ("skimage hough_line", "share of votes in another cell", 0.001),
    "hough_lines strongest": ("skimage hough_line", "strongest line has other votes (0 / 1)", 0),
    "normalize_brightness": ("cv2.convertScaleAbs", "mean abs. difference (0-255)", 0.01),
    "rotate": ("cv2.warpAffine, nearest", "share of pixels different", 0.01),
}


def check_geometry():
    """pixel_to_angle / angle_to_zone: no library function, so known answers: the image edges are at
    -fov/2 and +fov/2, the centre at 0, and a pixel 1/4 from the left at -atan(tan(fov/2) / 2)."""
    fov, width = 65, 1280
    quarter = -np.degrees(np.arctan(np.tan(np.radians(fov / 2)) / 2))
    expected = {0: -fov / 2, width: fov / 2, width / 2: 0, width / 4: quarter}
    error = max(abs(pixel_to_angle(x, width, fov) - a) for x, a in expected.items())
    zones_ok = [angle_to_zone(a, 10) for a in (-30, 0, 9.9, 30)] == ["left", "ahead", "ahead", "right"]
    return error, zones_ok


def test_scratch():
    """All rows of the table must pass (for pytest; also run by the main block)."""
    results = [check_photo(np.array(Image.open(ROOT / p).convert("RGB"))) for p in PHOTOS]
    table = []
    for name, (other, measure, limit) in ROWS.items():
        worst = max(r[name] for r in results)
        table.append((name, other, measure, worst, limit, worst <= limit))
    error, zones_ok = check_geometry()
    table.append(("pixel_to_angle", "known angles (pinhole model)", "largest error, degrees",
                  error, 1e-9, error <= 1e-9))
    table.append(("angle_to_zone", "known zones", "all 4 right (0 / 1)", float(not zones_ok), 0, zones_ok))
    return table


if __name__ == "__main__":
    table = test_scratch()
    print("| function | compared with | measure | worst of the 5 photos | limit | result |")
    print("|---|---|---|---|---|---|")
    for name, other, measure, worst, limit, ok in table:
        print(f"| `{name}` | {other} | {measure} | {worst:.3g} | {limit:g} | {'PASS' if ok else 'FAIL'} |")
    failed = [row[0] for row in table if not row[5]]
    print(f"\n{len(table) - len(failed)} PASS, {len(failed)} FAIL" + (f": {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)
