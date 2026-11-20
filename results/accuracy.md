# Step 3: accuracy of the two heads (v4: DINOv2 + SVM)

Dates: v1 2026-11-11 (QU photos + retrain), v2 2026-11-12 (safety-first stairs + QU weighting), v3 2026-11-15
(the voice speaks only when certain; stairs fine-tuning options), **v4 2026-11-17** (frozen DINOv2 features + an
SVM per head; speak thresholds at precision 0.90, stairs down 0.85). 2026-11-19: **Version C** (hand-made features
+ SVM, no deep learning) compared with the others, and **overfitting checks** (both below; the app is unchanged). Trained and tested on the **CPU**, plugged
in. Data: `data/processed/<head>_manifest.csv`, public photos (team-checked) plus our QU hat-camera photos (the
same photos as v1 to v3). Scripts: `13_export_models.py` (DINOv2 to ONNX), `14_choose_model.py` (choices, 5-fold
cross-validation), `15_train_svm.py`, `16_finetune.py`, `17_evaluate.py` (numbers in `results/<head>_metrics.json`),
`18_qu_mistakes.py`, `19_eval_stair_lines.py` (the classic detector).

## Summary (test photos only, the kept model: DINOv2 + SVM; the % = photos whose top answer is right)

| head | public test | QU test | combined test |
|---|---|---|---|
| stairs | **98.0 %** (102 photos) | **97.5 %** (119) | **97.7 %** (221) |
| place | **93.9 %** (148) | **91.5 %** (82) | **93.0 %** (230) |

| class | public test | QU test | combined test |
|---|---|---|---|
| stairs up | 98 % (43) | 95 % (22) | 97 % (65) |
| stairs down | 100 % (15) | **91 % (23)** (v3: 26 %) | 95 % (38) |
| stairs none | 98 % (44) | 100 % (74) | 99 % (118) |
| corridor | 90 % (31) | 100 % (26) | 95 % (57) |
| elevator | 100 % (9) | 0 of 2 (**2**: too few) | 82 % (11) |
| classroom | 100 % (26) | 100 % (38) | 100 % (64) |
| office | 88 % (24) | no QU photos (**0**) | 88 % (24) |
| bathroom | 96 % (28) | 69 % (16; one restroom only) | 86 % (44) |
| other | 93 % (30) | no QU photos (**0**) | 93 % (30) |

Too few QU photos to trust the %: **elevator (2), office (0), other (0)**; bathroom (16) and stairs down (23) come
from one restroom and five staircases (95 % uncertainty about +-20 points). What the voice SAYS is below.

**Honest reporting.** The QU test set has now been looked at four times (v1, v2, v3, v4). Every choice of v4 was
made by cross-validation on train + val, never by a test set. But the switch to DINOv2 was decided by the team
after the investigation of 2026-11-16 (`results/improvement_plan.md`, removed at the v1.0 cleanup, still in git:
`git show 029da42:results/improvement_plan.md`), which showed the cross-validation AND the test numbers of DINOv2
(`scripts/bench/judge_test.py`, also removed at v1.0); the cross-validation alone already preferred DINOv2 by far
(below). The test numbers above are exactly the ones of the investigation. The unbiased test is still to come:
the "final" split from the team's new videos, which nobody looks at before the end.

## Classic detector vs ResNet-18 vs DINOv2 (the same test photos)

| model | stairs: public / QU / combined test | place: public / QU / combined test | CPU ms per photo (stairs, 23) |
|---|---|---|---|
| ResNet-18 (ImageNet), frozen, + SVM | 96.1 % / 86.6 % / 90.9 % | 85.8 % / 70.7 % / 80.4 % | 37 |
| ResNet-18 fine-tuned (the app's model until v3) | 98.0 % / 85.7 % / 91.4 % | 86.5 % / 69.5 % / 80.4 % | 37 |
| **DINOv2 ViT-S/14, frozen, + SVM (kept)** | **98.0 % / 97.5 % / 97.7 %** | **93.9 % / 91.5 % / 93.0 %** | 73 |

Stairs as two classes (up + down = "stairs", none), the classic stair-line detector of `src/scratch/` (our
from-scratch Hough transform, no learning) against the three models (`19_eval_stair_lines.py`,
`results/from_scratch.md`):

| model | public test (102): accuracy / up found / down found | QU test (119): accuracy / up found / down found |
|---|---|---|
| stair-line detector (from scratch) | 0.578 / 30 of 43 / 2 of 15 | 0.529 / 7 of 22 / 10 of 23 |
| ResNet-18 + SVM | 0.980 / 41 / 15 | 0.975 / 22 / 20 |
| ResNet-18 fine-tuned | 0.980 / 42 / 15 | 0.975 / 22 / 20 |
| DINOv2 + SVM | **0.990 / 43 / 15** | **0.983 / 22 / 21** |

- The classic detector finds horizontal, evenly spaced lines; corridors, tiles and shelves have them too, and stairs
  seen from the top often do not show them. It is a useful lecture baseline, not a safe detector.
- ResNet-18 already tells stairs from no stairs (97.5 % on QU) but not the direction on our hat photos: the
  fine-tuned model called 12 of 23 QU down photos "up" (v3). DINOv2 + SVM gets the direction right on 21 of 23.
- The ResNet-18 SVM here is trained with the QU photos counted 3 times (chosen by the v4 cross-validation, which
  uses the new speak targets); in v3 it was once (0.951 / 0.882 / 0.914).
- DINOv2 is twice as slow per photo on the CPU (one network for both heads in the app: about 63 ms; the two
  ResNet-18 of v3 together about 25 ms with onnxruntime). Speed in the live app: `results/live_test.md`.

## Version C: hand-made features + SVM, no deep learning (2026-11-19)

The course instructor's suggestion: no network at all. Every feature is our own code in plain NumPy
(`src/scratch/`, checked against OpenCV / scikit-image in `tests/test_scratch.py`, all 25 checks PASS), joined into
one vector per photo (`src/models/version_c.py`), then an SVM per head (`scripts/2_training/21_version_c.py`). **Not used by
the app** (the app still runs DINOv2 + SVM).

What each feature is, in one sentence:

- **HOG** (`hog.py`): in every small square of the picture (16 or 32 px of a 128 x 128 copy) a histogram of the
  edge directions, weighted by the edge strength from our Sobel filter, normalised over groups of 2 x 2 squares.
- **Line features** (`line_features.py`): from our Hough lines (the classic stair detector's chain), how many
  near-horizontal lines there are, how far apart they are, and whether the gaps shrink toward the top or the
  bottom of the picture (steps further away look smaller: a clue for up vs down); plus the classic detector's own
  answer (its longest run of evenly spaced lines). One edge gives several Hough peaks, so `main_lines` keeps only
  the real edges first (checked on a drawn staircase: 35 Hough lines -> the 6 real edges).
- **HSV colour histograms** (`histograms.py`): how much of the picture has each colour (hue, coloured pixels
  only), each colourfulness (saturation) and each brightness (value).
- **Spatial layout**: each feature for the whole picture AND for its top, middle and bottom thirds, joined (a
  staircase has its lines low in the picture, a corridor its lights at the top).

![Version C's features of one QU stairs photo](version_c_features.png)

*One QU staircase (train split) through Version C's own code (`scripts/3_evaluation/22_version_c_figure.py`): the thirds, our
Sobel edges, the HOG cells, the Hough lines (15 found, 9 real edges kept: the gaps grow toward the bottom, trend
+2.9, as for steps going up seen from below), the HSV histograms of the whole picture and each third, and the line
features per third: 2 113 numbers for the SVM.*

**Chosen fairly**: the same train / val / test splits, the same 5 folds and inner val splits as 14 (14's own
functions; checked: the DINOv2 SVM computed by 21 gives exactly 14's saved held-out probabilities, difference 0),
the same scores and rules. Versions: 4 feature sizes (HOG cells 16 or 32 px x 8 or 16 bins per H / S / V
histogram, `version_c` in `config/train.yaml`) x QU weight 1 / 3; kernel (linear / RBF) and C chosen on the inner
val split of every fold. Never the test set.

| head | Version C version kept (best on the QU held-out photos) | features | CV accuracy (QU) | CV score of 14's rule (3) | 14's rule (3) keeps |
|---|---|---|---|---|---|
| stairs | HOG 16 px, 16 bins, QU weight 1; RBF, C = 10 | 2 113 | 0.782 (0.728) | down spoken 34 of 166 (QU 4 of 32) | DINOv2 SVM (149; fine-tuned 127, ResNet-18 SVM 82) |
| place | HOG 32 px, 16 bins, QU weight 3; RBF, C = 10 | 673 | 0.594 (0.667) | macro F1 0.563 | DINOv2 SVM (0.947; fine-tuned 0.856, ResNet-18 SVM 0.834) |

The other Version C versions were close (stairs CV accuracy 0.739 to 0.782, place 0.578 to 0.605; all in
`results/<head>_version_c.json`).

### The four models on the test photos (% answered right: public / QU / combined)

Stairs (public 102 photos: up 43, down 15, none 44; QU 119: 22, 23, 74):

| model | all classes | up | down | none | CPU ms per frame, this head |
|---|---|---|---|---|---|
| **Version C** (no deep learning) | 79.4 / 79.8 / 79.6 | 74 / 68 / 72 | 60 / **48** / 53 | 91 / 93 / 92 | 54 |
| ResNet-18 + SVM | 96.1 / 86.6 / 91.0 | 93 / 96 / 94 | 93 / 35 / 58 | 100 / 100 / 100 | 18 |
| fine-tuned ResNet-18 | 98.0 / 85.7 / 91.4 | 98 / 100 / 98 | 100 / 26 / 55 | 98 / 100 / 99 | 18 |
| **DINOv2 + SVM** (the app) | 98.0 / 97.5 / 97.7 | 98 / 96 / 97 | 100 / **91** / 95 | 98 / 100 / 99 | 72 |

Rooms (public 148 photos: corridor 31, elevator 9, classroom 26, office 24, bathroom 28, other 30; QU 82: corridor
26, elevator 2, classroom 38, bathroom 16):

| model | all classes | corridor | elevator | classroom | office | bathroom | other | CPU ms per frame, this head |
|---|---|---|---|---|---|---|---|---|
| **Version C** | 64.2 / 68.3 / 65.6 | 84 / 96 / 90 | 56 / 0 of 2 / 46 | 62 / 60 / 61 | 54 / - / 54 | 71 / 50 / 64 | 50 / - / 50 | 44 |
| ResNet-18 + SVM | 85.8 / 70.7 / 80.4 | 87 / 88 / 88 | 100 / 0 of 2 / 82 | 81 / 74 / 77 | 92 / - / 92 | 89 / 44 / 73 | 77 / - / 77 | 17 |
| fine-tuned ResNet-18 | 86.5 / 69.5 / 80.4 | 97 / 96 / 96 | 100 / 1 of 2 / 91 | 85 / 66 / 73 | 92 / - / 92 | 86 / 38 / 68 | 70 / - / 70 | 16 |
| **DINOv2 + SVM** (the app) | 93.9 / 91.5 / 93.0 | 90 / 100 / 95 | 100 / 0 of 2 / 82 | 100 / 100 / 100 | 88 / - / 88 | 96 / 69 / 86 | 93 / - / 93 | 68 |

CPU time: one 1280 x 720 frame at a time, 30 test photos, median, the networks with onnxruntime (spinning off),
other programs open. Per frame for BOTH heads: DINOv2 one pass for both (about 70 ms), ResNet-18 + SVM one pass
(about 17 ms), fine-tuned two networks (about 34 ms), Version C two different feature settings (about 98 ms; the
slow part, the Hough lines, could be shared).

### Why Version C is worse (5 lines), with 2 example mistakes

1. It is clearly worse: 79.6 % on the stairs tests and 65.6 % on the room tests, against 97.7 % and 93.0 % for
   DINOv2; on the QU down staircases it gets 11 of 23 (DINOv2 21 of 23).
2. Edges, lines and colours are the same for many places: stairs going up and going down both have horizontal
   lines, and a restroom's long counter looks like a corridor's lines and white walls. Telling them apart needs
   knowing what the things are, which DINOv2 learnt from 142 million photos.
3. It overfits: 100 % on its own training photos against 64 to 80 % on the tests; more photos still help it (its
   learning curve is still rising), while DINOv2 is near its best from a quarter of the photos.
4. Its strengths: every number has a meaning we can explain, it is all our own code (lecture topics end to end),
   it needs no download and no GPU, and one head takes 44 to 54 ms on the CPU (DINOv2: about 70 ms for both).
5. Example mistakes (`results/version_c_mistakes.jpg`, the QU test): **stairA**, a wide staircase going down seen
   from the top, Version C says "stairs going up" (the dangerous mistake; DINOv2: down); **bathA**, the QU
   restroom with its long white counter, Version C says "corridor" (DINOv2: bathroom). Also corrB, a corridor
   with a shiny tiled floor: Version C sees steps ("up"; DINOv2: none).

![Version C's most confident QU test mistakes](version_c_mistakes.jpg)

## Overfitting checks (2026-11-19, `scripts/3_evaluation/23_overfitting.py`, all numbers in `results/overfitting.json`)

For Version C and for DINOv2 + SVM, both heads. The SVMs are trained again in memory only, with the settings of
the final models; nothing the app uses was changed.

**a. Train, cross-validation and test accuracy side by side** (flag: train more than 10 points above a test):

| head, model | train | cross-validation: all held-out (QU held-out) | public test | QU test | train - test (public / QU) | flag |
|---|---|---|---|---|---|---|
| stairs, Version C | 100.0 % | 78.2 % (72.8 %) | 79.4 % | 79.8 % | 20.6 / 20.2 points | **yes** |
| stairs, DINOv2 + SVM | 99.5 % | 96.5 % (100 %) | 98.0 % | 97.5 % | 1.4 / 2.0 points | no |
| rooms, Version C | 100.0 % | 59.4 % (66.7 %) | 64.2 % | 68.3 % | 35.8 / 31.7 points | **yes** |
| rooms, DINOv2 + SVM | 99.1 % | 94.8 % (85.4 %) | 93.9 % | 91.5 % | 5.2 / 7.7 points | no |

**Version C overfits** (it learns its training photos by heart); **DINOv2 + SVM does not**. For both, the
cross-validation predicted the test results well (within 1 to 7 points), so the way we choose models is honest.

**b. Learning curves** (25, 50, 75 and 100 % of the train split, 3 random parts each, the same test sets):
Version C stays at 100 % on its training photos while its test accuracy climbs (stairs public 68 -> 79 %, QU 73
-> 80 %; rooms 54 -> 64 % and 58 -> 68 %): the typical picture of overfitting that more photos would still
improve. DINOv2 is at 94 to 98 % (stairs) and 91 to 95 % (rooms) already with a quarter of the photos, 2 to 9
points below its training accuracy: more public photos would not change much; more QU photos of the weak rooms
would.

![learning curves, stairs](learning_curve_stairs.png) ![learning curves, rooms](learning_curve_place.png)

**c. Shuffled labels** (the train labels shuffled, the SVM trained again, 100 times, averaged): every model falls
to chance on every test set, so nothing leaks from the training labels into the test.

| head, model | public test: balanced accuracy (accuracy) | QU test | chance (balanced) |
|---|---|---|---|
| stairs, Version C | 33 % (41 %; chance for its answers 42 %) | 33 % (40 %; 41 %) | 33 % |
| stairs, DINOv2 + SVM | 33 % (34 %; 35 %) | 32 % (34 %; 35 %) | 33 % |
| rooms, Version C | 16 % (19 %; 19 %) | 16 % (20 %; 21 %) | 17 % |
| rooms, DINOv2 + SVM | 17 % (19 %; 18 %) | 17 % (20 %; 18 %) | 17 % |

"Balanced accuracy" = the mean of the per-class accuracies (chance = 1 / number of classes); "chance for its
answers" = what guessing with the same mix of answers would score. With only 5 or 20 runs, DINOv2 on the QU room
photos looked 5 to 8 points above chance; 100 runs here (and 100 more with other seeds) put it at chance: the 82
QU room photos come from only 11 rooms, so a single run swings from 0 to 61 %.

**d. Leak check** (train + val against test): **no near-copy group (dup_group), WhatsApp series or QU place is in
both**, for both heads; no test photo has a train photo within the near-copy limits of the data set (perceptual
hash <= 4, also mirrored, or ResNet-18 cosine >= 0.95). The closest pairs (`results/closest_pairs.jpg`):

| head | by DINOv2 cosine | by ResNet-18 cosine | by perceptual hash |
|---|---|---|---|
| stairs | 0.905: two classrooms (MIT), different rooms | **0.929: the same room (a large painting, a pillar) from almost the same spot** (MIT, none / none) | 12: different scenes |
| rooms | **0.905: QU classD (test) and classA (train)** | 0.911: two different elevators (MIT) | 12: different scenes |

Looked at by eye (the 8 closest pairs per head and measure), the near-copy rules miss a few **second shots of
the same scene**: in the stairs test, 5 public photos (the room with the painting above; 2 staircases from Roboflow with a twin
photo in train; 2 photos from phone series whose other photos of the same day, `IMG_<date>_<time>`, are in train).
And **QU classD (test) looks like the same lecture room as classA (train)**: the same yellow chairs, the same
window wall with round holes and whiteboard (`config/qu_split.yaml` calls classA "yellow chairs"); it may be the
same room under two names, or two identical rooms: **the team must check**. They do not change the picture: left
out, DINOv2 gets stairs public 97.9 % (98.0), stairs QU 97.2 % (97.5), rooms QU 90.1 % (91.5); Version C stairs
public 79.4 % (79.4), stairs QU 77.8 % (79.8), rooms QU 67.6 % (68.3).

![the closest train / test pairs](closest_pairs.jpg)

## What changed in v4 (all chosen by cross-validation, never by a test set)

1. **A new model compared**: an SVM on the frozen features of **DINOv2 ViT-S/14** (Meta, 2023; trained without
   labels on 142 million photos; Apache-2.0, `docs/datasets.md`), next to the SVM on frozen ResNet-18 features and
   the fine-tuned ResNet-18. One DINOv2 pass gives 384 features for both heads; an SVM per head decides.
   `14_choose_model.py` uses the same folds, scores and rules as v3. The fine-tuned versions were not trained again
   (`--reuse-finetuned`): their held-out probabilities of v3 (the same photos and folds) were scored again with the
   new speak targets (195 + 69 min of CPU saved).
2. **Speak thresholds** at precision **0.90** for every class and **0.85 for stairs down** (missing it is the
   dangerous mistake; v3: 0.95 for all), decided by the team on 2026-11-17.
3. The app runs DINOv2 with onnxruntime (`models/dinov2_vits14.onnx`, `src/models/backbone.py`). The SAME code
   prepares the training photos and the camera frames (squeezed to 224 x 224, ImageNet normalisation), and the
   features are computed with the same ONNX file, so training and live use exactly the same numbers
   (`tests/test_app.py heads`: the app gives the training path's probabilities on 80 test photos, difference 2e-16).

## Model choice v4 (`14_choose_model.py`, 5-fold cross-validation on train + val)

Stairs: 1 033 train + val photos, 114 QU (32 QU down). Each version gets its own speak thresholds (up / down) at the
v4 targets; "down spoken" = real down photos the voice says "down" at them.

| version | thresholds up / down | down spoken (of 166) | **QU down spoken (of 32)** | down recall | accuracy | QU accuracy |
|---|---|---|---|---|---|---|
| ResNet-18 SVM, QU 1 | 0.702 / 0.702 | 68 | 4 | 0.62 | 0.880 | 0.728 |
| ResNet-18 SVM, QU 3 | 0.700 / 0.697 | 82 | 8 | 0.61 | 0.875 | 0.702 |
| **DINOv2 SVM, QU 1 (kept)** | **0 / 0** | **149** | **32** | **0.90** | **0.965** | **1.000** |
| DINOv2 SVM, QU 3 | 0 / 0 | 150 | 32 | 0.90 | 0.974 | 1.000 |
| fine-tuned v2 settings, QU 1 | 0.529 / 0.623 | 108 | 12 | 0.69 | 0.897 | 0.719 |
| fine-tuned v2 settings, QU 3 | 0 / 0.762 | 127 | 24 | 0.82 | 0.913 | 0.816 |
| + layer3 / longer / hat_augment / down_weight (QU 3) | | 102 / 125 / 114 / 113 | 17 / 18 / 14 / 21 | | | |

Per model the best version on the QU held-out photos: the two DINOv2 versions tie on QU (32 of 32, recall 1.0,
accuracy 1.0), so the earlier one (QU weight 1) is kept, although QU 3 is one photo better on all held-out photos.
Then the best model on all held-out photos: **DINOv2 SVM** (149 down photos spoken) before fine-tuned (127) and the
ResNet-18 SVM (82). Run time: 2 min, including the DINOv2 features of the 1 254 photos.

Place (1 375 photos, 48 QU): macro F1 ResNet-18 SVM 0.834 (QU 1) / 0.840 (QU 3), fine-tuned 0.856 (QU 1) / 0.849
(QU 3), **DINOv2 SVM 0.947 (QU 1, kept)** / 0.945 (QU 3); on the QU held-out photos 0.728 / 0.835 / **0.918**.

## Speak thresholds at precision 0.85 / 0.90 / 0.95 (the kept DINOv2 SVM, held-out photos of the 5 folds)

Per class the smallest probability at which a spoken message is right on at least the target part of the held-out
photos ("missed" = real photos not said as that class: silent or said as another class).

| class | target | threshold | all held-out: real / said right / missed / false alarms / precision | QU held-out: real / said right / missed / false alarms |
|---|---|---|---|---|
| up | 0.85, 0.90, 0.95 | 0 | 431 / 414 / 17 / 13 / 0.970 | 37 / 37 / 0 / 0 |
| **down** | **0.85**, 0.90 | **0** | 166 / 149 / 17 / 13 / 0.920 | 32 / 32 / 0 / 0 |
| down | 0.95 | 0.688 | 166 / 146 / 20 / 7 / 0.954 | 32 / 32 / 0 / 0 |
| corridor | 0.85, **0.90** | **0** | 303 / 291 / 12 / 16 / 0.948 | 24 / 23 / 1 / 0 |
| corridor | 0.95 | 0.639 | 303 / 291 / 12 / 15 / 0.951 | 24 / 23 / 1 / 0 |
| elevator | 0.85, **0.90**, 0.95 | **0** | 83 / 76 / 7 / 3 / 0.962 | none |
| classroom | 0.85, **0.90**, 0.95 | **0** | 251 / 240 / 11 / 11 / 0.956 | 24 / 18 / 6 / 0 |
| office | 0.85, **0.90** | **0** | 217 / 200 / 17 / 17 / 0.922 | none, but **6 QU classroom photos said "office"** |
| office | 0.95 | 0.663 | 217 / 158 / 59 / 8 / 0.952 | 4 QU classroom photos said "office" |
| bathroom | 0.85, **0.90**, 0.95 | **0** | 247 / 244 / 3 / 1 / 0.996 | none |

**Used (bold): 0.90 for every class, 0.85 for down -> every threshold is 0**: the voice says the top class of the
averaged probabilities (the app still averages over 0.6 s for stairs and 2 s for places, and stays silent for
stairs "none" and place "other"). With DINOv2 the top class is already right often enough: a spoken class is right
on 92 % (down, office) to 99.6 % (bathroom) of the held-out photos. Even 0.95 would change only down, corridor and
office.

## What the voice says on the test photos (v4: thresholds 0; one photo = one check)

Stairs (right / said as another class / silent):

| photos | public test | QU test | combined test |
|---|---|---|---|
| up | 42 / 1 / 0 (of 43) | 21 / 1 / 0 (of 22) | 63 / 2 / 0 (of 65) |
| down | 15 / 0 / 0 (of 15) | **21 / 0 / 2** (of 23; v3: 1 / 12 / 10) | 36 / 0 / 2 (of 38) |
| none | 1 said "down", 43 silent | 74 silent | 1 said, 117 silent |

- **No down staircase was said "stairs going up"** (v3: 12 of 23 QU down photos). The 2 QU down photos missed are
  silent (called "none": stairA, stairJ).
- A spoken "stairs going up" was right every time (63 of 63). A spoken "stairs going down" was right 36 of 39
  times: the 3 false ones are 2 up photos (one public, stairJ on QU) and 1 public no-stairs photo.

Place (right / said as another class / silent; "other" is never said):

| class | public test | QU test |
|---|---|---|
| corridor | 28 / 0 / 3 (of 31) | 26 / 0 / 0 (of 26) |
| elevator | 9 / 0 / 0 (of 9) | 0 / 2 / 0 (of 2: both said "corridor") |
| classroom | 26 / 0 / 0 (of 26) | 38 / 0 / 0 (of 38) |
| office | 21 / 3 / 0 (of 24) | - |
| bathroom | 27 / 0 / 1 (of 28) | 11 / 5 / 0 (of 16: 3 said "elevator", 2 "corridor") |
| other | 2 said as a room, 28 silent | - |

Precision of a spoken place (combined test): corridor 0.92, elevator 0.75, classroom 0.94, office 1.00, bathroom
1.00; on the QU test alone: corridor 0.87 (4 false: the 2 elevator photos and 2 restroom photos), elevator 0 of 3
(3 restroom photos), classroom 1.00, bathroom 1.00.

### False alarms at the new thresholds (0.90, down 0.85): too many?

- **Stairs: no.** False "stairs going down": 3 of 39 spoken on the test photos (precision 0.92, the 0.85 target
  holds); false "stairs going up": none. On the test video (72 s, `results/live_test.md`) no wrong stairs message.
  The safety trade-off goes the right way: v3 missed or reversed 22 of 23 QU down photos, v4 misses 2 (silent).
- **Places: on the QU photos, more than the target allows**, in exactly the rooms we have too few QU photos of:
  the one QU elevator (2 photos, both "corridor"), the one QU restroom (5 of 16 said "corridor" / "elevator"), and
  6 QU classroom photos said "office" in the cross-validation (no QU office photos at all). Higher thresholds would
  not fix this: at 0.95 the office threshold removes only 2 of those 6. **This needs the QU videos of elevators and
  restrooms, not other thresholds.** Until then a wrong room name is possible (said at most once per change of
  place, after 2 s).

Confusion matrices (rows: ResNet-18 SVM, DINOv2 SVM, fine-tuned; columns: public, QU, combined test):
![stairs confusion](stairs_confusion.png) ![place confusion](place_confusion.png)

## The 10 worst QU mistakes (`results/qu_mistakes.jpg`)

All QU test mistakes of the kept model, most confident first, and what the voice does: 3 stairs (stairA and stairJ
down called "none", silent; stairJ up called "down", spoken) and 7 places (bathA 3 times "elevator" and 2 times
"corridor", elevA twice "corridor", all spoken). The confidences are 0.65 to 0.71 (v3: 0.98 to 1.00), so the
mistakes are less confident than before. Full list: `results/qu_mistakes.csv`.

![worst QU mistakes](qu_mistakes.jpg)

## Data (the same for v1 to v4)

QU photos: 248 hat-camera photos (1280x720) in 25 places for the stairs head (11 staircases, 14 rooms /
corridors without stairs) and 15 places for the place head. A place is entirely train or entirely test
(`config/qu_split.yaml`); no place, near-copy group or Mendeley WhatsApp series is in two splits.

| stairs | public train / val / test | QU train / QU test |
|---|---|---|
| up | 354 / 40 / 43 | 37 / 22 |
| down | 121 / 13 / 15 | 32 / 23 |
| none | 352 / 39 / 44 | 45 / 74 |

| place | public train / val / test | QU train / QU test |
|---|---|---|
| corridor | 251 / 28 / 31 | 24 / 26 |
| elevator | 74 / 9 / 9 | 0 / **2** |
| classroom | 204 / 23 / 26 | 24 / 38 |
| office | 195 / 22 / 24 | 0 / **0** |
| bathroom | 223 / 24 / 28 | 0 / 16 |
| other | 247 / 27 / 30 | 0 / **0** |

- QU test places: staircases A, C, E, G, J and bathA, classB, C, D, F, corrA, B, C, D, G, elevA. QU train places:
  staircases B (escalator), D, F, H, I, K and classA, classE, corrE, corrF.
- **About half of the QU staircases are in train on purpose** (6 of 11, 69 of 115 up / down photos): "down" is the
  weak class and the model must learn the hat's view of stairs. The rooms follow the usual rule (most in test).

## Open points

1. **QU elevators and restrooms**: the place mistakes on QU are all in the one elevator and the one restroom we
   have; office and other have no QU photos. The team's videos (5 to 10 elevators, 2 to 3 restrooms) are the fix.
2. **The final test**: new staircases and rooms from the videos go partly to the "final" split, the first QU test
   nobody has looked at (`scripts/1_data/05_frames_from_video.py`).
3. Two QU down photos are still silent (stairA, stairJ); one QU up photo is said "down" (stairJ).
4. **Is QU classD the same lecture room as classA?** (2026-11-19, leak check) If it is, classD's 11 photos must move
   to train (or classA to test) in `config/qu_split.yaml`; left out, the QU numbers change by at most 2 points
   (DINOv2: 1.4).
5. **Second shots of the same scene** are not caught by the near-copy rules (phash <= 4 or ResNet-18 cosine >=
   0.95): 5 public stairs test photos (of 102) have a twin shot in train. A stricter check (for example DINOv2
   cosine >= 0.88, then by eye, and phone photo series `IMG_<date>_<time>` kept together like the WhatsApp series)
   would catch them at the next data build; left out, the public stairs numbers change by at most 0.1 points.

## Training details (v4)

| | stairs | place |
|---|---|---|
| train / val photos (QU in train) | 941 / 92 (114) | 1 242 / 133 (48) |
| kept: DINOv2 SVM, QU photos counted | once | once |
| DINOv2 SVM: best on val (kernel x C grid of config/train.yaml) | linear, C = 0.01 (0.978) | RBF, C = 1 (0.962) |
| comparison: ResNet-18 SVM (QU weight), best on val | RBF, C = 1 (0.946), QU 3 | RBF, C = 1 (0.917), QU 1 |
| comparison: fine-tuned ResNet-18 | v3 model, unchanged (val 0.989) | v3 model, unchanged (val 0.910) |
| 5-fold cross-validation | 10 versions (6 fine-tuned reused from v3), 2 min | 6 versions (2 reused), 2 min |
| speak thresholds (precision 0.90, down 0.85) | up 0, down 0 | corridor, elevator, classroom, office, bathroom 0 |
| DINOv2 ONNX copy | largest difference to PyTorch 2.3e-5 | the same network |

The held-out probabilities of every version: `data/processed/<head>_cv_probs.npz` (the v3 file is kept in
`data/processed/v3_backup/`).

## Earlier runs (full reports in git)

| run | stairs public test | place public test | report |
|---|---|---|---|
| first run, 2026-11-03 | fine-tuned 0.930 (kept), SVM 0.895 | SVM 0.873 (kept), fine-tuned 0.892 | `results/accuracy.md` at commit 3fbbb17 |
| data round 2, 2026-11-07 | SVM 0.922 (kept), fine-tuned 0.981 | SVM 0.858 (kept), fine-tuned 0.838 | at commit 3cf27f5 |
| QU photos v1, 2026-11-11 | fine-tuned 0.912 (kept), SVM 0.941 | fine-tuned 0.865 (kept), SVM 0.858 | at commit 7fffe7a |
| QU photos v2, 2026-11-12 | fine-tuned + down rule 0.961 (kept), fine-tuned 0.980, SVM 0.951 | the same as v1 | at commit 81e50bc |
| v3, 2026-11-15 | fine-tuned 0.980 (kept, = v2), SVM 0.951; QU 0.857 / 0.882 | the same as v1; QU 0.695 / 0.707 | at commit 1d225fa |
| **v4, 2026-11-17** | **DINOv2 SVM 0.980 (kept)**; QU 0.975 | **DINOv2 SVM 0.939 (kept)**; QU 0.915 | this file |
