# Smart Hat, computer vision part: final results (v1.0, 2026-11-20)

Every number the report needs, in one place, with the file or script it comes from (section 10). The details
behind them: `results/accuracy.md` (the models), `results/live_test.md` (speed, walks, camera),
`results/from_scratch.md` (our lecture functions). How the system works: `HOW_IT_WORKS.md`.

The hat camera (USB webcam on the forehead) streams to a laptop. The app tells a blind user, by voice and on the
screen, (1) **stairs** in front: going up / going down, (2) **where they are**: corridor, elevator, classroom,
office, bathroom (other places are not said), (3) **obstacles** straight ahead and close (YOLO11n). The kept model
for (1) and (2) is **DINOv2 + SVM**: the frozen DINOv2 ViT-S/14 network turns a picture into 384 numbers, and our
own SVM per head (trained on our dataset) decides.

## 1. Accuracy of the kept model (DINOv2 + SVM): % of test photos answered right

Test photos are never used for training or for choosing settings. "QU" = our own hat-camera photos of Qatar
University, from places that are not in the training data at all (split by place).

| class | public test | QU test (new places) | combined test |
|---|---|---|---|
| **stairs, all** | **98.0 %** (102 photos) | **97.5 %** (119) | **97.7 %** (221) |
| stairs going up | 98 % (43) | 95 % (22) | 97 % (65) |
| stairs going down | 100 % (15) | 91 % (23) | 95 % (38) |
| no stairs | 98 % (44) | 100 % (74) | 99 % (118) |
| **rooms, all** | **93.9 %** (148) | **91.5 %** (82) | **93.0 %** (230) |
| corridor | 90 % (31) | 100 % (26) | 95 % (57) |
| elevator | 100 % (9) | 0 of 2 (only 2 QU photos) | 82 % (11) |
| classroom | 100 % (26) | 100 % (38) | 100 % (64) |
| office | 88 % (24) | no QU photos | 88 % (24) |
| bathroom | 96 % (28) | 69 % (16, one restroom) | 86 % (44) |
| other (never said) | 93 % (30) | no QU photos | 93 % (30) |

What the voice says on the test photos (one photo = one check; the app also averages over 0.6 s for stairs and
2 s for rooms): a spoken **"stairs going up" was right 63 of 63 times**, a spoken **"stairs going down" 36 of 39**
(the 3 false ones: 2 up photos and 1 no-stairs photo); **no down staircase was said "going up"** (the earlier
fine-tuned ResNet-18 said "up" for 12 of the 23 QU down photos). Rooms: a spoken room was right 75 % (elevator: 9 of 12) to
100 % (office, bathroom) of the time; on the QU photos, the one restroom and the one elevator were partly called
"corridor" or "elevator" (section 9). Confusion matrices: `results/stairs_confusion.png`, `results/place_confusion.png`.

## 2. All versions compared (the same test photos)

% answered right, public / QU / combined test; CPU time for one 1280 x 720 frame (both heads), on our laptop.

| version | what it is | stairs: all | stairs: down | rooms: all | CPU per frame |
|---|---|---|---|---|---|
| classic stair-line detector | our from-scratch Hough chain, no learning; only "stairs" or "no stairs" | 57.8 / 52.9 / 55.2 % (2 classes) | finds 2 of 15 / 10 of 23 | - | 18 ms (stairs only) |
| **Version C** | our hand-made features (HOG, Hough line features, HSV histograms; whole picture + thirds) + SVM, no deep learning | 79.4 / 79.8 / 79.6 % | 60 / 48 / 53 % | 64.2 / 68.3 / 65.6 % | about 98 ms (54 + 44, two feature settings) |
| ResNet-18 + SVM | frozen ImageNet ResNet-18 features + SVM | 96.1 / 86.6 / 91.0 % | 93 / 35 / 58 % | 85.8 / 70.7 / 80.4 % | about 17 ms (one network) |
| fine-tuned ResNet-18 | ResNet-18, last layers trained on our photos (the app's model until 2026-11-16) | 98.0 / 85.7 / 91.4 % | 100 / 26 / 55 % | 86.5 / 69.5 / 80.4 % | about 34 ms (two networks) |
| **DINOv2 + SVM (kept)** | frozen DINOv2 ViT-S/14 features + SVM | **98.0 / 97.5 / 97.7 %** | **100 / 91 / 95 %** | **93.9 / 91.5 / 93.0 %** | about 70 ms on the CPU, **19 ms with the GPU** |

Stairs as two classes ("stairs" = up + down, against "no stairs"), to compare with the classic detector:
classic 57.8 / 52.9 / 55.2 %, Version C see above (3 classes), ResNet-18 + SVM 98.0 / 97.5 / 97.7 %, fine-tuned
98.0 / 97.5 / 97.7 %, DINOv2 + SVM 99.0 / 98.3 / 98.6 %.

Per class for every version: `results/accuracy.md` ("The four models on the test photos"). The model was chosen by
5-fold cross-validation on the training photos only (`results/stairs_choice.json`, `results/place_choice.json`):
stairs ranked by the real down photos the voice says "down", rooms by macro F1; DINOv2 + SVM won both (149 of 166
held-out down photos said "down", fine-tuned ResNet-18 127, ResNet-18 + SVM 82, Version C 34; rooms macro F1 0.947,
0.856, 0.834, 0.563).

## 3. Speed, reaction time and battery

The app (three loops: camera, models, window; `HOW_IT_WORKS.md`) on the test video played as a 30 FPS camera,
72 s, 2 runs per setting, other programs open (2026-11-17, `results/live_test.md`):

| | CPU, charger | GPU, charger | CPU, battery | GPU, battery |
|---|---|---|---|---|
| camera FPS | 29.9 | 29.9 | 29.8 to 29.9 | 29.9 |
| screen FPS | 29.9 | 29.9 | 29.5 to 29.8 | 29.8 to 29.9 |
| stairs answers per second | 13.2 to 13.3 | **29.9** (every frame) | 11.4 to 11.7 | **29.8 to 29.9** |
| reaction to a down staircase | 0.39 to 0.46 s | 0.32 s | 0.32 to 0.36 s | 0.30 to 0.31 s |
| the app before the improvements (2026-11-16) | 10.3 FPS screen, 10.3 answers, 0.66 s | - | 6.6 FPS, 6.6 answers, 1.01 s | - |

- **Measured again 2026-11-20 with the project's own speed test** (`scripts/4_demo_and_tools/27_measure_speed.py` on the demo video
  `data/demo/demo_walk.mp4`: 12 test photos played like a 30 FPS camera, charger): CPU 14.1 stairs answers per
  second, camera 29.8 FPS, screen 29.7 FPS, reaction to the 3 down staircases 0.33 to 0.49 s; GPU 29.9 answers per
  second, camera and screen 29.9 FPS, 0.29 to 0.35 s (`results/speed_cpu_charger.json`, `results/speed_gpu_charger.json`).
  All 5 staircases and 7 rooms of the video were said right. The second "stairs going up" took 1.2 to 1.3 s: "up"
  right after a "down" (within 5 s) must hold for 1.5 s first (a safety rule against a flickering "up" at the bottom
  of a staircase going down).
- **Reaction time** = seconds from a staircase appearing in front of the camera to "stairs going down" being
  decided (the voice starts 0.06 s later). It is set mostly by the 0.6 s averaging window, not by the speed.
- **The stairs answer needs at least 3.3 answers per second**; below that the app shows "HAT SLOW" and says it once.
- Time per network (2026-11-17): YOLO11n at 416 x 256 about 19 ms on the CPU, 2.4 ms on the GPU; DINOv2 about 65 ms
  on the CPU, 7.9 ms on the GPU; one whole frame (light, YOLO, DINOv2, both SVMs) 94 ms on the CPU, 19 ms on the GPU,
  with the same answers (largest difference 5e-7; `tests/test_app.py device`).
- **Battery life: about 1 hour** from a full battery with the GPU path: the app ran 10 minutes on battery with the
  hat camera and used 46 % -> 30 % (16 points, 1.6 % per minute; NVIDIA 16 to 20 W, other programs open;
  2026-11-20, `results/camera_check_battery.txt`, `results/camera_check_battery_samples.txt`). In that run:
  camera 29.8 FPS, screen 28.5 FPS, 28.6 stairs answers per second, networks on the GPU, no warnings.

## 4. Camera check (2026-11-20, `scripts/4_demo_and_tools/25_camera_fps.py`, `results/camera_fps_bright.json`)

- The hat camera (Thronmax, 1280 x 720 MJPG) gives **30 FPS** in room light, with auto exposure and with a fixed
  exposure (1/32 s and 1/64 s). Dim light was not tested.
- The start-up check **accepts the Thronmax** ("camera 0: the hat camera (1920 x 1080 possible)") and flags the
  laptop's own camera ("WRONG CAMERA?", said by voice): checked both ways.

## 5. No overfitting: the proof

Written for our instructor, in plain words. "Overfitting" = a model that learns its training photos by heart and
then fails on new ones. Four checks show that our kept model, DINOv2 + SVM, does not; they also show that Version C
(the hand-made features) does. All numbers: `results/overfitting.json` (`scripts/3_evaluation/23_overfitting.py`); the figure:
`results/overfitting_proof.png`.

**Every reported accuracy is on photos the model never saw.** The photos were split once, before any training:
90 % train, 10 % test (stratified, seed 42); 10 % of train is the validation part for choosing settings. Settings
and the model were chosen by 5-fold cross-validation on train + validation only; the test photos were used once, at
the end. Our QU photos are split **by place**: a staircase or room is either entirely in training or entirely in
the test, so the QU test measures **places the model has never seen**. A copy, a near-copy (same photo cropped,
recoloured or mirrored), a series of photos of the same staircase, or a QU place is never in two splits.

**a. Train, cross-validation and test accuracy side by side** (gap = train minus test; more than 10 points = flag):

| stairs head | train | cross-validation | public test | QU test (new places) | gap (public / QU) |
|---|---|---|---|---|---|
| **DINOv2 + SVM (kept)** | 99.5 % | 96.5 % | 98.0 % | 97.5 % | **1.4 / 2.0 points: no overfitting** |
| Version C | 100.0 % | 78.2 % | 79.4 % | 79.8 % | 20.6 / 20.2 points: overfits |

| rooms head | train | cross-validation | public test | QU test (new places) | gap (public / QU) |
|---|---|---|---|---|---|
| **DINOv2 + SVM (kept)** | 99.1 % | 94.8 % | 93.9 % | 91.5 % | **5.2 / 7.7 points: no overfitting** |
| Version C | 100.0 % | 59.4 % | 64.2 % | 68.3 % | 35.8 / 31.7 points: overfits |

For both models the cross-validation predicted the test result within 1 to 7 points, so the way we chose the
model was honest.

**b. Learning curves** (trained on 25, 50, 75 and 100 % of the training photos, tested on the same test photos):
DINOv2 + SVM is already at 94 to 98 % (stairs) and 91 to 95 % (rooms) with a quarter of the photos, close to its
training accuracy. Version C stays at 100 % on its training photos while its test accuracy is far below and still
climbing: the typical picture of overfitting.

**c. Shuffled labels** (the training labels mixed up at random, the model trained again, 100 times): if the test
photos leaked into training in any way, the model would still score well. It does not: the balanced accuracy falls
to **chance** for both models on both test sets (stairs 32 to 33 %, chance 33 %; rooms 16 to 17 %, chance 17 %).

**d. Leak check:** no near-copy group, no photo series (WhatsApp series of one staircase) and no QU place is in
both training and test, for both heads; no test photo has a training photo within the near-copy limits (perceptual
hash distance <= 4, also mirrored, or ResNet-18 feature similarity >= 0.95). Looked at by eye, 5 of the 102 public
stairs test photos have a second shot of the same scene in training, and QU classroom classD (test) may be the same
room as classA (training); left out, the results change by at most 2 points (section 9).

![no overfitting: train / cross-validation / test, learning curves, shuffled labels](overfitting_proof.png)

## 6. Obstacles: what YOLO detects and what the hat says

YOLO11n (Ultralytics, trained on the COCO photo set; ready-made, not trained by us) knows **80 kinds of objects**.
The app runs it as ONNX at 416 x 256 on every 2nd frame and keeps **15 kinds**, the ones a person walking can bump
into or needs to know about:

| YOLO class (COCO) | the hat says |
|---|---|
| person | "person ahead" |
| dog | "dog ahead" |
| chair | "chair ahead" |
| couch | "couch ahead" |
| bench | "bench ahead" |
| dining table (any table) | "dining table ahead" |
| potted plant | "potted plant ahead" |
| bicycle | "bicycle ahead" |
| motorcycle | "motorcycle ahead" |
| car | "car ahead" |
| bus | "bus ahead" |
| truck | "truck ahead" |
| traffic light | "traffic light ahead" |
| stop sign | "stop sign ahead" |
| fire hydrant | "fire hydrant ahead" |

**The 65 classes we ignore, and why:**
- not met on foot inside a building: airplane, train, boat, parking meter;
- animals other than dogs: bird, cat, horse, sheep, cow, elephant, bear, zebra, giraffe;
- small things that are carried or lie on tables (too small to walk into; they would make the hat talk all the
  time): backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat,
  baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana,
  apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, laptop, mouse, remote, keyboard, cell
  phone, book, clock, vase, scissors, teddy bear, hair drier, toothbrush;
- fixed room furniture that tells more about the room than about the way ahead (the room is named by the place
  head instead): bed, toilet, tv, microwave, oven, toaster, sink, refrigerator.

**When an obstacle is spoken** (`src/app/decide.py`, `config/app.yaml`):
- only **straight ahead** (the box centre within 10 degrees of the middle of the view) **and close** (the bottom of
  the box in the lowest 10 % of the picture: its foot on the floor within about 2.5 m, camera at head height
  tilted a little down); things to the side are left to the 8 vibration sensors of the hat;
- only when YOLO is at least **60 % sure**, averaged over the last 0.6 s;
- **once per object type every 10 s** ("chair ahead" once, not at every step);
- **priority**: at most one message every 2 s, stairs first, then obstacles, then "too dark", then the room;
  "stairs going down" never waits.
- On the screen every box YOLO finds (confidence >= 25 %) is drawn: grey = too unsure for the voice, red = ahead and
  close. Ignored classes are never spoken (the demo can show them as thin grey boxes, "show ignored objects").

## 7. Our dataset

| source | used for | photos used | licence |
|---|---|---|---|
| MIT Indoor 67 | rooms; stairs "no stairs"; hand-labelled stairs | 1 011 rooms, 435 no stairs, 68 stairs | research use |
| Places365 (validation, 256 px) | rooms; hand-labelled stairs | 464 rooms, 24 stairs | research and education |
| Staircase Dataset (Mendeley) | stairs up / down | 375 | see source page |
| Roboflow "Stairs" (katti) | stairs up / down (55 with labels, 64 hand-labelled) | 119 | CC BY 4.0 |
| **QU photos (ours)**, hat webcam, Qatar University | both heads, split by place | 248 photos of 11 staircases and 15 rooms: stairs head 233, rooms head 130 | ours, not public |

URLs, dates and every detail: `docs/datasets.md`. Ready models: YOLO11n (AGPL-3.0), ResNet-18 (BSD-3-Clause),
DINOv2 ViT-S/14 (Apache-2.0, code and weights).

**Photos per class and split** (`data/processed/<head>_manifest.csv`):

| stairs head | public train / val / test | QU train / test | all |
|---|---|---|---|
| up | 354 / 40 / 43 | 37 / 22 | 496 |
| down | 121 / 13 / 15 | 32 / 23 | 204 |
| none | 352 / 39 / 44 | 45 / 74 | 554 |
| **all** | 827 / 92 / 102 | 114 / 119 | **1 254** |

| rooms head | public train / val / test | QU train / test | all |
|---|---|---|---|
| corridor | 251 / 28 / 31 | 24 / 26 | 360 |
| elevator | 74 / 9 / 9 | 0 / 2 | 94 |
| classroom | 204 / 23 / 26 | 24 / 38 | 315 |
| office | 195 / 22 / 24 | 0 / 0 | 241 |
| bathroom | 223 / 24 / 28 | 0 / 16 | 291 |
| other | 247 / 27 / 30 | 0 / 0 | 304 |
| **all** | 1 194 / 133 / 148 | 48 / 82 | **1 605** |

**How the labels were made:**
1. **Dataset labels** where the source has them (MIT and Places365 categories, Mendeley and Roboflow up / down).
2. **AI-suggested labels, checked by the team**: for 577 stairs photos without a direction (Roboflow without
   labels, MIT "staircase", Places365 "staircase") Claude (Anthropic's AI assistant) suggested up / down / not usable
   (`data/raw/stairs_manual_labels.csv`, column `decided_by`); they count only after a person confirmed them.
3. **The team review** (2026-11-07): the team looked at every one of the 2 985 photos in the class folders and
   **removed 483** wrong or doubtful ones (plus 75 copies of them; elevator 206, office 65, classroom 60, other 46,
   corridor 40, bathroom 19, down 19, none 15, up 13), and 6 more doubtful "down" labels in a second review: all in
   `data/processed/rejected.csv`. Since then only photos a person checked are used.
4. **Cleaning**: broken files, copies and near-copies (same photo cropped, recoloured or mirrored) removed, one copy
   kept per group, and a group never in two splits.
5. **Our QU photos**: taken by the team with the hat webcam and sorted by them, so they count as checked.

**QU photos per place** (training places / test places; `config/qu_split.yaml`):
- stairs: 11 staircases: B (escalator), D, F, H, I, K in training (69 up / down photos), A, C, E, G, J in the test
  (45); about half of the staircases are in training on purpose, because "down" seen by the hat is the hard case;
- rooms: classrooms A, E and corridors E, F in training; classrooms B, C, D, F, corridors A, B, C, D, G, the restroom
  bathA and the elevator elevA in the test.

**Privacy**: no recognisable faces (photos with faces were removed, and every photo with a person is skipped in the
figures); restrooms only when empty and with permission; our QU photos and videos stay on the team's laptops and
are never on GitHub.

Sample grids (8 photos per class of the training split, and one photo of every QU place):

![stairs dataset](dataset_stairs.jpg)
![rooms dataset](dataset_place.jpg)
![our QU photos](dataset_qu.jpg)

## 8. From-scratch lecture functions

Our own NumPy code for the lecture topics (RGB -> HSV, convolution, Gaussian blur, Sobel, median filter, Otsu,
erosion / dilation / opening / closing, Hough, HOG, colour histograms, line features, pixel -> angle): **25 of 25
checks PASS** against OpenCV / scikit-image or known answers (`tests/test_scratch.py`, `results/from_scratch.md`).
They are used live (the light check, left / ahead / right of an obstacle) and in the classic stair detector and
Version C. Version C's features on one QU staircase: `results/version_c_features.png`.

## 9. Limitations

- **Dim light was not tested** with the hat camera (the camera test was done in room light only). A simulated
  lighting test of the test photos (2026-11-22, `results/lighting.md`): stairs 96 to 98 % from over-exposed (x1.5)
  to half dark (x0.5), 59 % almost fully dark (x0.08); the light check says "too dark" from x0.3 on. A version
  trained with darkened copies was better in the dark but not kept (it called some stairs going down "up").
- **A textured wall can trigger a false "stairs going up"**: on the camera check the wall was read as "up" at about
  70 % and the hat said "stairs going up" 3 times in 8 minutes (the speak threshold for "up" is 0).
- **Restrooms and elevators have few QU photos** (one restroom, 16 photos; one elevator, 2 photos): the QU
  restroom was partly called "corridor" or "elevator", the QU elevator "corridor".
- **No QU office photos** (no permission) and no QU "other" photos: office and other are tested on public photos only.
- **QU room classD may be the same room as classA** (test and training): left out, the results change by under 2
  points (DINOv2: QU rooms 91.5 -> 90.1 %, QU stairs 97.5 -> 97.2 %).
- **About 1 hour on battery** with the GPU path (46 -> 30 % in 10 minutes).
- The "final" test set (new QU places from the team's videos, never looked at) has not been made: the videos were
  not recorded.

## 10. Where every number comes from

| numbers | file (made by) |
|---|---|
| accuracy per class, voice, confusion matrices | `results/<head>_metrics.json`, `results/<head>_confusion.png` (`17_evaluate.py`) |
| model choice by cross-validation | `results/<head>_choice.json` (`14_choose_model.py`) |
| classic stair detector | `results/stair_lines.json` (`19_eval_stair_lines.py`) |
| Version C; the CPU time per frame of every model (section 2) | `results/<head>_version_c.json` (`21_version_c.py`) |
| overfitting checks and figure | `results/overfitting.json`, `results/learning_curve_<head>.png`, `results/closest_pairs.jpg` (`23_overfitting.py`), `results/overfitting_proof.png` (`24_overfitting_figure.py`) |
| speed and reaction (2026-11-17) | `results/live_test.md`, "Final version before the camera test" |
| speed and reaction (2026-11-20, demo video) | `results/speed_<cpu or gpu>_charger.json` and `.txt` (`27_measure_speed.py`; the video: `26_demo_video.py`) |
| camera check, battery | `results/camera_fps_bright.json` (`25_camera_fps.py`), `results/camera_check_battery.txt`, `results/camera_check_battery_samples.txt` |
| dataset counts and grids | `data/processed/<head>_manifest.csv`, `results/dataset_report.md` (`11_dataset_report.py`), `results/dataset_*.jpg` (`12_dataset_grids.py`) |
| failure cases (example pictures) | `results/qu_mistakes.jpg` and `.csv` (`18_qu_mistakes.py`), `results/<head>_mistakes.jpg` (public test, `17_evaluate.py`), `results/version_c_mistakes.jpg` (`21_version_c.py`) |
| lighting test (simulated light levels, v1.1 and the candidate v1.2) | `results/lighting_v1.1.json`, `results/lighting_v1.2.json` (`30_lighting_test.py`), `results/lighting.md`, `results/lighting_test.png` (`31_lighting_figure.py`) |
| from-scratch checks | `tests/test_scratch.py`, `results/from_scratch.md` |
| app checks (YOLO = Ultralytics, GPU = CPU, voice, start-up) | `tests/test_app.py` |
