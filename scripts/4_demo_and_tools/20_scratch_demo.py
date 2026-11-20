"""
From scratch: one photo through our from-scratch lecture functions, shown as a 2 x 4 grid (for the report and the
oral exam): original, gray, Gaussian blur, Sobel edges, Otsu, opening (morphology), Hough lines with the
stair-line detector's answer, and the HSV V channel with the light level. -> results/scratch_demo.jpg
The pictures are the real intermediate images of src/scratch/stair_lines.py (settings: config/app.yaml).

Run: python scripts/4_demo_and_tools/20_scratch_demo.py --image data/processed/stairs/up/<photo>.jpg
     python scripts/4_demo_and_tools/20_scratch_demo.py --camera      one frame of the hat webcam (camera_index in config/app.yaml)
"""
import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
sys.path.insert(0, str(ROOT))
from src.app.camera import open_camera              # noqa: E402
from src.app.config import load_config              # noqa: E402
from src.scratch.color import light_level, rgb_to_hsv  # noqa: E402
from src.scratch.stair_lines import detect_stairs, line_y  # noqa: E402

TILE_W, TILE_H = 320, 240


def camera_frame(cfg):
    """One RGB frame of the webcam; the first frames are skipped (the camera adjusts its exposure)."""
    cap = open_camera(cfg["camera_index"], cfg["width"], cfg["height"])
    if not cap.isOpened():
        sys.exit(f"camera {cfg['camera_index']} does not open (camera_index in config/app.yaml)")
    for _ in range(15):
        ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("the camera gave no frame")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def tile(img, title):
    """Any image (gray 0-255, True/False or BGR colour) -> TILE_W x TILE_H colour tile with its title on top."""
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    scale = min(TILE_W / img.shape[1], (TILE_H - 22) / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_NEAREST)
    x, y = (TILE_W - img.shape[1]) // 2, 22 + (TILE_H - 22 - img.shape[0]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.putText(out, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return out


if __name__ == "__main__":
    # exactly one of --image or --camera must be given
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="a photo file")
    source.add_argument("--camera", action="store_true", help="one frame of the webcam")
    args = parser.parse_args()
    cfg = load_config("app")

    # the picture as RGB, then the stair-line detector (it returns every in-between image in `steps`)
    # and the light level from the HSV V channel
    rgb = camera_frame(cfg) if args.camera else np.array(Image.open(args.image).convert("RGB"))
    label, steps = detect_stairs(rgb, cfg["stair_lines"])
    level, mean_v = light_level(rgb, cfg["light_dark_below"], cfg["light_dim_below"])

    # Hough lines on the working image: all lines red, the evenly spaced stair lines green
    lines_img = cv2.cvtColor(np.clip(steps["gray"], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    w = lines_img.shape[1]
    for found, colour in ((steps["lines"], (0, 0, 255)), (steps["stair_lines"], (0, 255, 0))):
        for rho, theta, _ in found:
            # a line (rho, theta) drawn from the left edge (x = 0) to the right edge (x = w)
            cv2.line(lines_img, (0, round(line_y(rho, theta, 0))), (w, round(line_y(rho, theta, w))), colour, 1)

    # the 8 tiles in the order of the pipeline; Sobel is scaled to 0-255 and V (0-1) times 255 so they show
    tiles = [tile(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), f"original {rgb.shape[1]}x{rgb.shape[0]}"),
             tile(steps["gray"], f"gray (to_gray), shrunk to {steps['gray'].shape[1]}x{steps['gray'].shape[0]}"),
             tile(steps["blur"], "Gaussian blur (conv2d)"),
             tile(steps["sobel"] * 255 / max(steps["sobel"].max(), 1e-6), "Sobel edge strength"),
             tile(steps["otsu"], "Otsu threshold of the edges"),
             tile(steps["opened"], "opening, 1 x 15 horizontal line"),
             tile(lines_img, f"Hough: {len(steps['stair_lines'])} stair lines -> {label.upper()}"),
             tile(rgb_to_hsv(rgb)[2] * 255, f"HSV V channel: {level} (mean V {mean_v:.2f})")]
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])   # 2 rows of 4 tiles
    cv2.imwrite(str(ROOT / "results" / "scratch_demo.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"detector: {label} ({len(steps['stair_lines'])} stair lines of {len(steps['lines'])} Hough lines); "
          f"light: {level} (mean V {mean_v:.2f}); wrote results/scratch_demo.jpg")
    if args.camera:                                 # privacy reminder: a camera frame may show a face
        print("camera frame: check that no face is recognisable before committing results/scratch_demo.jpg")
