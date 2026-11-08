# Step 4: from-scratch lecture functions and a classic stair detector

Date: 2026-11-08. Our own code in plain NumPy, no OpenCV inside: `src/scratch/`. Settings: `config/app.yaml`.
Scripts: `tests/test_scratch.py` (check against the libraries), `scripts/30_eval_stair_lines.py` (detector
against the trained models, re-runnable), `scripts/31_scratch_demo.py` (demo picture).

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

Image arithmetic + rotation is not in the list of prompt 04, but it is in the lecture table of CLAUDE.md, so it
is here too (two short functions).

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
| `pixel_to_angle` | known angles (pinhole model) | largest error, degrees | 0 | 1e-09 | PASS |
| `angle_to_zone` | known zones | all 4 right (0 / 1) | 0 | 0 | PASS |

All 21 checks pass, most of them exactly (0). The few non-zero differences are rounding: `to_gray` (OpenCV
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

<!-- stair_lines: start (written by scripts/30_eval_stair_lines.py, do not edit by hand) -->
Run: 2026-11-08 06:57, `python scripts/30_eval_stair_lines.py`.

- **Photos**: the public test split of data/processed/stairs_manifest.csv, 103 photos (up 44, down 15, none 44); train + val fingerprint 7c9ad6c0d014. The same photos for all three.
- **Models**: SVM `models/stairs_svm.joblib` (trained 2026-11-07 19:39); fine-tuned ResNet-18 `models/stairs_resnet18.pt` (trained 2026-11-07 19:49). Kept stairs model (23_evaluate.py): SVM. Both models predict up / down / none; up and down are merged to "stairs".
- **Detector**: settings `stair_lines` in config/app.yaml (chosen on the val split); 16 ms per photo on the CPU.

| model, public test (103 photos) | accuracy | stairs recall | stairs precision | none recall | up found | down found |
|---|---|---|---|---|---|---|
| stair-line detector (from scratch) | 0.544 | 0.559 | 0.611 | 0.523 | 28 / 44 | 5 / 15 |
| SVM, up + down merged | 0.961 | 0.966 | 0.966 | 0.955 | 43 / 44 | 14 / 15 |
| fine-tuned ResNet-18, up + down merged | 1.000 | 1.000 | 1.000 | 1.000 | 44 / 44 | 15 / 15 |

Confusion matrices (rows = true, columns = predicted):

![stair-line detector vs trained models](stair_lines_confusion.png)
<!-- stair_lines: end -->

## 4. What the comparison shows (run of 2026-11-08)

- **The detector is no better than guessing**: 0.544 on the test set, below always answering "stairs" (59 of 103
  = 0.573), and 0.624 on val. Both trained models are almost perfect on this 2-class question (SVM 0.961,
  fine-tuned 1.000).
- **Misses (26 of 59 stairs photos: 16 up, 10 down)**: "down" is the worst (only 5 of 15 found, against 28 of
  44 "up"). From the top, the step edges are thin, low-contrast lines far below the camera and tilted by
  perspective; from the bottom, the risers give strong horizontal bands. Curved stairs and stairs seen from the
  side give lines tilted more than 20 degrees.
- **False alarms (21 of 44 "none" photos)**: of the 12 we looked at, 5 elevators (horizontal panel lines in the
  cabin), 6 offices (desk edges, keyboards, shelves) and 1 bathroom counter. One thick horizontal edge gives
  several almost parallel Hough lines a few pixels apart, and those look like "evenly spaced steps". Parallel
  horizontal lines are simply not unique to stairs indoors.
- **Why the trained models win**: they use the whole scene (handrails, the shape of a stairwell, where the floor
  goes), not only straight lines.
- **What we keep**: the trained stairs head makes the decision in the live app. The detector stays as the
  lecture baseline and as the demo that shows, step by step, what classic image processing sees.
- The test set of this run is the current one (data round 2). It still contains the 6 "down" photos the team
  rejected on 2026-11-08 (N28 is one of the 15 down test photos) and changes with tomorrow's rebuild; running
  `30_eval_stair_lines.py` again rewrites section 3 with the new models and split. This section 4 then needs a
  new look.

## 5. Demo picture (`scripts/31_scratch_demo.py`)

One "up" photo of the stairs **test** split: `data/processed/stairs/up/roboflow_katti__train__156_jpg_..._9e82e0.jpg`
(Roboflow "Stairs"; "train" in the name is Roboflow's own folder, in our split it is a test photo). The detector
finds 10 evenly spaced stair lines -> STAIRS; light level "dim" (mean V 0.28). Red = all Hough lines, green =
the stair lines.

![scratch demo](scratch_demo.jpg)

With the hat camera (tomorrow): `python scripts/31_scratch_demo.py --camera` (camera_index in config/app.yaml).
Check that no face is recognisable before committing the picture.
