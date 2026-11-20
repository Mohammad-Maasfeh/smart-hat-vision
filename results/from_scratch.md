# Step 4: from-scratch lecture functions and a classic stair detector

Date: 2026-11-08. Our own code in plain NumPy, no OpenCV inside: `src/scratch/`. Settings: `config/app.yaml`.
Scripts: `tests/test_scratch.py` (check against the libraries), `scripts/3_evaluation/19_eval_stair_lines.py` (detector
against the trained models, re-runnable), `scripts/4_demo_and_tools/20_scratch_demo.py` (demo picture).

## 1. Lecture topics and where they live

| lecture topic | from-scratch function (`src/scratch/`) | used for |
|---|---|---|
| image types, image formation | `to_gray` (color.py); `pixel_to_angle`, `angle_to_zone` (geometry.py) | gray image; pixel column -> angle (pinhole camera, `camera_hfov_deg`) -> left / ahead / right |
| colour models | `rgb_to_hsv`, `light_level` (color.py) | RGB -> HSV by hand; "dark" / "dim" / "bright" from the mean V channel |
| image arithmetic + rotation | `normalize_brightness`, `rotate` (geometry.py) | the same mean brightness for every frame; rotated copies |
| convolution filters | `conv2d`, `gaussian_kernel`, `gaussian_blur`, `sobel` (filters.py) | 2-D convolution with zero padding; blur; edge strength and direction |
| noise | `median_filter` (filters.py) | removes salt-and-pepper noise, keeps edges sharp |
| binary images | `otsu_threshold` (binary.py) | automatic threshold: only the strong edges |
| morphology | `erode`, `dilate`, `opening`, `closing` (binary.py) | opening with a 1 x 15 line keeps only horizontal edges |
| Hough transform | `hough_lines` (hough.py) | line voting -> the stair-line detector |
| convolution filters (2026-11-19) | `hog`, `l2_hys` (hog.py) | Version C: HOG from our Sobel gradients (edge directions per cell, normalised per block) |
| colour models (2026-11-19) | `histogram`, `hsv_histograms` (histograms.py) | Version C: hue / saturation / value histograms from our `rgb_to_hsv` |
| Hough transform (2026-11-19) | `main_lines`, `line_features` (line_features.py) | Version C: the real edges among the Hough lines; how many, their spacing, shrinking upward or downward |

**Version C (2026-11-19)** is the instructor's "no deep learning" version: these hand-made features (each for
the whole picture and its top / middle / bottom thirds, `src/models/version_c.py`) + an SVM per head. Results and
the comparison with the networks: `results/accuracy.md`, "Version C".

Image arithmetic + rotation was not in the first list of from-scratch functions, but it is in the course's
lecture table, so it is here too (two short functions).

"From scratch" means our own maths in NumPy. To be fast enough for 1280x720 frames, the filters loop over the
kernel cells instead of over the pixels: each cell adds a shifted copy of the whole image times its weight. It
is the same sum, but 25 array operations for a 5 x 5 kernel instead of 25 x 921 600 Python steps.

### Checked against OpenCV / scikit-image (`python tests/test_scratch.py`)

5 real photos: an up and a down staircase (Mendeley), a corridor (MIT), a bathroom (Places365) and a 1280x720
frame of our webcam (`camera_test.jpg`). Every function gets the same input as the library function; the table
shows the worst of the 5 photos.

| function | compared with | measure | worst of the 5 photos | limit | result |
|---|---|---|---|---|---|
| `to_gray` | cv2.cvtColor RGB2GRAY | mean abs. difference (0-255) | 0.17 | 0.5 | PASS |
| `rgb_to_hsv H` | cv2.cvtColor RGB2HSV (float) | mean hue difference, degrees | 4.58e-05 | 0.01 | PASS |
| `rgb_to_hsv S, V` | cv2.cvtColor RGB2HSV (float) | mean abs. difference (0-1) | 5.04e-07 | 1e-05 | PASS |
| `light_level` | mean V of cv2 HSV | difference of mean V (0-1) | 2.71e-08 | 1e-06 | PASS |
| `conv2d` | cv2.filter2D, zero border | mean abs. difference | 0 | 1e-09 | PASS |
| `gaussian_blur` | cv2.GaussianBlur, zero border | mean abs. difference | 2.17e-14 | 1e-09 | PASS |
| `sobel magnitude` | cv2.Sobel dx, dy | mean abs. difference | 0 | 1e-09 | PASS |
| `sobel direction` | cv2.Sobel dx, dy | mean abs. difference, degrees | 0 | 1e-09 | PASS |
| `median_filter` | cv2.medianBlur 5x5 | mean abs. difference | 0 | 0 | PASS |
| `otsu_threshold t` | cv2.threshold OTSU | threshold difference | 0 | 0 | PASS |
| `otsu_threshold image` | cv2.threshold OTSU | share of pixels different | 0 | 0 | PASS |
| `erode` | cv2.erode 3x3 | share of pixels different | 0 | 0 | PASS |
| `dilate` | cv2.dilate 3x3 | share of pixels different | 0 | 0 | PASS |
| `opening` | cv2.morphologyEx 1x15 line | share of pixels different | 0 | 0 | PASS |
| `closing` | cv2.morphologyEx 1x15 line | share of pixels different | 0 | 0 | PASS |
| `hough_lines votes` | skimage hough_line | share of votes in another cell | 7.81e-07 | 0.001 | PASS |
| `hough_lines strongest` | skimage hough_line | strongest line has other votes (0 / 1) | 0 | 0 | PASS |
| `normalize_brightness` | cv2.convertScaleAbs | mean abs. difference (0-255) | 0 | 0.01 | PASS |
| `rotate` | cv2.warpAffine, nearest | share of pixels different | 1.83e-05 | 0.01 | PASS |
| `hog` | skimage.feature.hog, same gradients | largest abs. difference | 4.96e-07 | 0.0001 | PASS |
| `hsv_histograms` | cv2.calcHist, same H, S, V | share of pixels in another bin | 1e-08 | 0.0001 | PASS |
| `pixel_to_angle` | known angles (pinhole model) | largest error, degrees | 0 | 1e-09 | PASS |
| `angle_to_zone` | known zones | all 4 right (0 / 1) | 0 | 0 | PASS |
| `line_features` | known lines (exact heights) | largest error | 2.66e-15 | 1e-09 | PASS |
| `line_features (drawn steps)` | known staircase through detect_stairs | wrong: count, gap, trend sign | 0 | 0 | PASS |

All 25 checks pass (21 until 2026-11-19, then the 4 checks of Version C's features), most of them exactly (0).
Version C's checks: **`hog`** gets the same gradients as scikit-image (central differences; in Version C the
gradients come from our Sobel, which has no exact library twin) and differs by under 1e-6 (scikit-image sums in
32-bit floats). **`hsv_histograms`**: the histogram binning against `cv2.calcHist` on the same H, S, V values (our
`rgb_to_hsv` is checked above; given OpenCV's own HSV image instead, 1 to 1.5 % of the pixels land in the next bin,
because many saturation values lie exactly on a bin border and OpenCV rounds them in 32 bits). **`line_features`**
has no library twin: exact lines with hand-worked answers, and a drawn staircase of 6 edges (gaps 12, 16, 22, 30,
40 px from the top) through our whole chain: our Hough gives 35 lines (one edge gives several peaks at slightly
different angles, and slanted lines through several edges collect votes), `main_lines` keeps exactly the 6 real
edges, mean gap 24.0 px as drawn, trend > 0 (gaps growing toward the bottom). The few non-zero differences are rounding: `to_gray` (OpenCV
rounds to whole numbers), HSV (OpenCV computes in 32-bit floats), Hough (a vote exactly halfway between two rho
cells is rounded the other way: under 1 vote in a million) and `rotate` (the same, 2 pixels in 100 000).

## 2. The classic stair-line detector (`src/scratch/stair_lines.py`)

gray (`to_gray`, shrunk to about 320 px wide) -> Gaussian blur 5 x 5 -> Sobel edge strength -> Otsu threshold
-> opening with a 1 x 15 horizontal line (only horizontal edges survive) -> Hough for near-horizontal lines only
(+-20 degrees) -> "stairs" if 4 or more lines in the lower 2/3 of the image are roughly parallel (within 5
degrees) and roughly evenly spaced (neighbouring gaps differ by at most a factor 3, because steps further away
look smaller). Up vs down is not attempted.

- **Settings**: `stair_lines` in config/app.yaml, chosen on the **val** split only. 972 combinations of the edge,
  Hough and spacing settings were tried, with the prompt's own rules kept fixed (4 lines, lower 2/3). Best val
  accuracy 0.624, three settings tied; we took the one with the highest stairs recall (0.65), because a missed
  staircase is the dangerous mistake. With 972 tries on 93 photos this val number is optimistic; the test number
  below is the honest one.
- **A bug found on the way** (good to know for the oral exam): the zero padding of the blur and of Sobel makes a
  strong fake edge along the whole image border, and Hough found exactly these borders as the "strongest stair
  lines". The detector now ignores the 3-pixel frame that the padding touches.
- **Tried and dropped** (no gain on val): a minimum distance between two stair lines.
- **Speed**: about 15 ms per photo on the CPU, half of one ResNet-18 pass (26 to 29 ms).

## 3. Detector against the trained stairs models

<!-- stair_lines: start (written by scripts/3_evaluation/19_eval_stair_lines.py, do not edit by hand) -->
Run: 2026-11-17 11:43, `python scripts/3_evaluation/19_eval_stair_lines.py`.

- **Photos**: the public test split of data/processed/stairs_manifest.csv, 102 photos (up 43, down 15, none 44); train + val fingerprint 8baf27ab2776. The same photos for all.
- **Models**: ResNet-18 SVM `models/stairs_svm.joblib` (trained 2026-11-17 11:40); DINOv2 SVM `models/stairs_svm_dinov2.joblib` (trained 2026-11-17 11:40); fine-tuned `models/stairs_resnet18.pt` (trained 2026-11-15 19:42). Kept stairs model (14_choose_model.py): DINOv2 SVM. The models predict up / down / none; up and down are merged to "stairs".
- **Detector**: settings `stair_lines` in config/app.yaml (chosen on the val split); 18 ms per photo on the CPU.

| model, public test (102 photos) | accuracy | stairs recall | stairs precision | none recall | up found | down found |
|---|---|---|---|---|---|---|
| stair-line detector (from scratch) | 0.578 | 0.552 | 0.653 | 0.614 | 30 / 43 | 2 / 15 |
| ResNet-18 SVM, up + down merged | 0.980 | 0.966 | 1.000 | 1.000 | 41 / 43 | 15 / 15 |
| fine-tuned ResNet-18, up + down merged | 0.980 | 0.983 | 0.983 | 0.977 | 42 / 43 | 15 / 15 |
| DINOv2 SVM, up + down merged | 0.990 | 1.000 | 0.983 | 0.977 | 43 / 43 | 15 / 15 |
| DINOv2 SVM, as the voice speaks (silent = none), up + down merged | 0.990 | 1.000 | 0.983 | 0.977 | 43 / 43 | 15 / 15 |

| model, QU test (119 photos) | accuracy | stairs recall | stairs precision | none recall | up found | down found |
|---|---|---|---|---|---|---|
| stair-line detector (from scratch) | 0.529 | 0.378 | 0.378 | 0.622 | 7 / 22 | 10 / 23 |
| ResNet-18 SVM, up + down merged | 0.975 | 0.933 | 1.000 | 1.000 | 22 / 22 | 20 / 23 |
| fine-tuned ResNet-18, up + down merged | 0.975 | 0.933 | 1.000 | 1.000 | 22 / 22 | 20 / 23 |
| DINOv2 SVM, up + down merged | 0.983 | 0.956 | 1.000 | 1.000 | 22 / 22 | 21 / 23 |
| DINOv2 SVM, as the voice speaks (silent = none), up + down merged | 0.983 | 0.956 | 1.000 | 1.000 | 22 / 22 | 21 / 23 |

Confusion matrices (rows = true, columns = predicted):

![stair-line detector vs trained models](stair_lines_confusion.png)
<!-- stair_lines: end -->

## 4. What the comparison shows (run of 2026-11-11, with the QU photos)

- **The detector is no better than guessing**: public test 0.578 (always answering "stairs" would give 58 of
  102 = 0.569), QU test 0.529 (always "none" would give 74 of 119 = 0.622); val 0.624 (2026-11-08). The trained
  models on the same 2-class question: SVM 0.990 / 0.975, fine-tuned 0.941 / 0.924 (public / QU).
- **Misses**: on the public test "down" is the worst (2 of 15 found, against 30 of 43 "up"); on the QU photos
  it finds even fewer "up" (7 of 22) than "down" (10 of 23). From the top, the step edges are thin,
  low-contrast lines far below the camera and tilted by perspective; curved stairs and stairs seen from the
  side give lines tilted more than 20 degrees.
- **False alarms** (none recall 0.61 public, 0.62 QU): in the 2026-11-08 run we looked at 12 of them: 5
  elevators (horizontal panel lines in the cabin), 6 offices (desk edges, keyboards, shelves) and 1 bathroom
  counter. One thick horizontal edge gives several almost parallel Hough lines a few pixels apart, and those
  look like "evenly spaced steps". Parallel horizontal lines are simply not unique to stairs indoors.
- **Why the trained models win**: they use the whole scene (handrails, the shape of a stairwell, where the floor
  goes), not only straight lines.
- **What we keep**: the trained stairs head makes the decision in the live app. The detector stays as the
  lecture baseline and as the demo that shows, step by step, what classic image processing sees.
- The trained models of this run: see `results/accuracy.md` (QU photos + retrain, fine-tuned kept for stairs).
  Running `19_eval_stair_lines.py` again rewrites section 3; this section 4 is written by hand.

## 5. Demo picture (`scripts/4_demo_and_tools/20_scratch_demo.py`)

One "up" photo: `data/processed/stairs/up/roboflow_katti__train__156_jpg_..._9e82e0.jpg` (Roboflow "Stairs"; a test
photo in data round 2, a train photo since the QU retrain of 2026-11-11 changed the stairs split). The detector
finds 10 evenly spaced stair lines -> STAIRS; light level "dim" (mean V 0.28). Red = all Hough lines, green =
the stair lines.

![scratch demo](scratch_demo.jpg)

With the hat camera (tomorrow): `python scripts/4_demo_and_tools/20_scratch_demo.py --camera` (camera_index in config/app.yaml).
Check that no face is recognisable before committing the picture.
