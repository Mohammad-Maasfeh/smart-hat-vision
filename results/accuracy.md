# Step 3: accuracy of the two heads (v3: speak thresholds, stairs training options)

Dates: v1 2026-11-11 (QU photos + retrain), v2 2026-11-12 (safety-first stairs + QU weighting), **v3 2026-11-15**
(the voice speaks only when certain; stairs fine-tuning options compared). Trained and tested on the **CPU**,
plugged in. Data: `data/processed/<head>_manifest.csv`, public photos (team-checked) plus our QU hat-camera photos.
Scripts: `22_choose_model.py` (choices, 5-fold cross-validation), `20_train_svm.py`, `21_finetune.py`,
`23_evaluate.py` (numbers in `results/<head>_metrics.json`), `25_qu_mistakes.py`.

## Summary (test photos only, the kept models; the % = photos whose top answer is right)

| head | public test | QU test | combined test |
|---|---|---|---|
| stairs (fine-tuned) | **98.0 %** (102 photos) | **85.7 %** (119) | **91.4 %** (221) |
| place (fine-tuned) | **86.5 %** (148) | **69.5 %** (82) | **80.4 %** (230) |

| class | public test | QU test | combined test |
|---|---|---|---|
| stairs up | 98 % (43) | 100 % (22) | 98 % (65) |
| stairs down | 100 % (15) | **26 % (23)** | 55 % (38) |
| stairs none | 98 % (44) | 100 % (74) | 99 % (118) |
| corridor | 97 % (31) | 96 % (26) | 96 % (57) |
| elevator | 100 % (9) | 1 of 2 (**2**: too few) | 91 % (11) |
| classroom | 85 % (26) | 66 % (38) | 73 % (64) |
| office | 92 % (24) | no QU photos (**0**) | 92 % (24) |
| bathroom | 86 % (28) | 38 % (16; one bathroom only) | 68 % (44) |
| other | 70 % (30) | no QU photos (**0**) | 70 % (30) |

Too few QU photos to trust the %: **elevator (2), office (0), other (0)**; bathroom (16) and stairs down (23) are
from one bathroom and five staircases, so their QU % says more about those places than about QU in general
(95 % uncertainty about +-20 points). These are the models' top answers; what the voice SAYS is below (it stays
silent when it is not sure).

**Honest reporting.** We have now looked at the QU test set three times: v1 (before the fixes), v2 (after the
fixes) and v3. All choices of v3 were made by cross-validation on train + val, never by a test set. **The v3 models
are exactly the v2 models** (same settings won, same data, same seed: identical weights), so the v3 test numbers of
the models are the v2 ones; what is new is what the voice says. New staircases will come as a final test that
nobody looks at before the end (the "final" split, `scripts/11_frames_from_video.py`).

- Uncertainty (95 %): about +-4 points for the 221 / 230 combined photos, +-6 for 100 to 150 photos, +-10 for the 82
  QU place photos, +-15 to 25 for one class with 15 to 40 photos.

## Data (the same for v1, v2 and v3)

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

## What changed in v3 (all chosen by cross-validation, never by a test set)

1. **The voice speaks only when certain**: per class a speak threshold, the smallest probability at which a spoken
   message is right on >= 95 % of the held-out photos (`speak_min_prob` in `config/app.yaml`). The app averages
   the probabilities over 0.6 s (stairs) / 2 s (place) first. It replaces v2's down rule (P(down) >= 0.141) and
   direction share ("stairs ahead, careful" is gone). Details and the other voice rules: `results/live_test.md`,
   "Voice: speak only when certain".
2. **Stairs ranking**: the real down photos the voice says "down" (at the version's own thresholds), then down
   recall, then accuracy. Per model the best version on the **QU** held-out photos, then SVM or fine-tuned on all
   held-out photos.
3. **Four fine-tuning options for the stairs head**, each changing ONE thing of the v2 settings, all with the QU
   photos counted 3 times; the ones better than v2 on the QU held-out photos would then be tried together:
   - **layer3**: layer3 learns too (not only layer4 + the last layer);
   - **longer**: up to 30 epochs (was 15), early stopping on val loss (was val accuracy), patience 6;
   - **hat_augment**: augmentation like the hat camera: random crop and zoom down to 35 % of the photo, small
     perspective change, brightness +-50 %, contrast, saturation, motion blur (a 5 to 11 px line in a random
     direction, 30 % of the photos);
   - **down_weight**: "down" counts 2 times more in the loss, on top of the class weights.

## Model choice v3 (`22_choose_model.py`, 5-fold cross-validation on train + val)

Stairs: 1 033 train + val photos, 114 QU (32 QU down). Each version gets its own speak thresholds (up / down).

| version | thresholds up / down | down spoken (of 166) | **QU down spoken (of 32)** | down recall | QU down recall | accuracy | QU accuracy | minutes |
|---|---|---|---|---|---|---|---|---|
| SVM, QU 1 | 0.716 / 0.758 | 4 | 0 | 0.62 | 0.50 | 0.880 | 0.728 | 0.0 |
| SVM, QU 3 | 0.716 / 0.745 | 19 | 0 | 0.61 | 0.44 | 0.875 | 0.702 | 0.1 |
| fine-tuned v2 settings, QU 1 | 0.935 / 0.988 | 59 | 5 | 0.69 | 0.41 | 0.897 | 0.719 | 23 |
| **fine-tuned v2 settings, QU 3 (kept)** | **0.758 / 0.96** | **100** | **16** | **0.82** | **0.78** | 0.913 | 0.816 | 30 |
| + layer3 | 0.844 / 0.978 | 75 | 7 | 0.70 | 0.66 | 0.901 | 0.816 | 38 |
| + longer | 0.891 / 0.934 | 102 | 12 | 0.78 | 0.62 | **0.920** | **0.842** | 46 |
| + hat_augment | 0.98 / 0.942 | 79 | 8 | 0.69 | 0.44 | 0.909 | 0.728 | 31 |
| + down_weight | 0.856 / 0.981 | 80 | 8 | 0.77 | 0.72 | 0.913 | 0.807 | 28 |

**None of the four options did better than the v2 settings on the QU held-out photos** (16 QU down photos spoken
"down", QU down recall 0.78), so none was tried together and **the v2 settings stay** (the kept version is the v2
one; `results/stairs_choice.json`). "longer" was slightly better on all held-out photos (102 down spoken,
accuracy 0.920) but worse on the QU ones (12, 0.62). The SVM never says "down" on a QU photo at its thresholds.
The differences come from 32 QU down photos in 6 staircases, so they are uncertain, but every option lost on both
QU numbers. Run time: 195 min.

Place (1 375 photos, 48 QU; no options): macro F1 SVM 0.834 (QU 1) / 0.840 (QU 3), fine-tuned **0.856 (QU 1)** /
0.849 (QU 3); kept: **fine-tuned, QU weight 1**, the same as v1 and v2 (69 min). Every fold gave exactly the v2
numbers.

Retrained with the kept settings (20, 21): **the same weights as v2** for both fine-tuned models (checked tensor by
tensor) and the same SVM settings.

## Stairs head (up / down / none)

| model | public test (102) | QU test (119) | combined test (221) |
|---|---|---|---|
| v1 SVM | 0.941 | 0.882 | 0.910 |
| v1 fine-tuned (kept in v1, epoch 1) | 0.912 | 0.874 | 0.891 |
| v2 = v3 SVM (QU weight 1) | 0.951 | 0.882 | 0.914 |
| **v2 = v3 fine-tuned (QU weight 3, epoch 7; kept)** | **0.980** | 0.857 | 0.914 |

**What the voice says, v3** (speak thresholds up 0.758, down 0.96; one photo = one check):

| photos | public test: right / another class / silent | QU test | combined test |
|---|---|---|---|
| up | 41 / 0 / 2 (of 43) | 21 / 0 / 1 (of 22) | 62 / 0 / 3 (of 65) |
| down | 13 / 0 / 2 (of 15) | **1 / 12 / 10** (of 23) | 14 / 12 / 12 (of 38) |
| none | no stairs message on any of the 44 | none of the 74 | none of the 118 |

A spoken "stairs going down" was right every time (14 of 14); a spoken "stairs going up" was right on all public
photos but only on 21 of 33 QU photos (the other 12 were down photos).

**QU "down" photos (23, from 5 staircases)**, QU test v1 / v2 / v3:

| version | "stairs going down" | "stairs ahead, careful" | "stairs going up" | nothing | stairs announced at all |
|---|---|---|---|---|---|
| v1 fine-tuned (the v1 app) | 9 | - | 6 | 8 | 15 |
| v2 app (down rule + direction share) | 1 | 10 | 9 | 3 | 20 |
| **v3 voice (speak only when certain)** | **1** | - | **12** | **10** | 13 |

Per QU test staircase, down photos (v3 voice; P(up), P(down) of the model):
- stairA: 2 "up" (P(up) 0.92 to 0.97), 2 silent (the model sees no stairs);
- stairC: 2 "up" (0.89, 0.94), 2 silent (0.55 / 0.40 and 0.24 / 0.75);
- **stairE: 4 silent**: the model says "down" (P(down) 0.65 to 0.91) but not sure enough for 0.96;
- **stairG: 4 "up"**, confidently wrong (P(up) 0.93 to 0.99);
- stairJ: 1 "down" (0.96), 4 "up" (0.89 to 0.98), 2 silent.
QU up photos: 21 of 22 said "up" (stairJ: 1 silent at 0.53 / 0.47).

What this says:

- **The v3 voice is quieter but not safer on the QU down staircases.** Where the model is unsure (stairE), it is now
  silent instead of "careful"; where it is confidently wrong (stairG, most of stairA / stairJ), no threshold can
  catch it, and the v2 direction share had hidden 3 of those as "careful". So 12 of 23 QU down photos are said
  "stairs going up", and only 1 "stairs going down".
- On the held-out folds the thresholds keep a spoken message right >= 95 % of the time; on the QU test that holds
  for "down" (1 of 1) and for no stairs (0 false messages on 74 photos), not for "up" (21 of 33). The QU test
  staircases look different from the train ones.
- The training options did not help the QU down photos in the cross-validation; the only fix left is **more QU
  down photos from more staircases** in train (the team's videos, `11_frames_from_video.py`).

Confusion matrices (rows: SVM, fine-tuned; columns: public, QU, combined test): ![stairs confusion](stairs_confusion.png)

## Place head (corridor / elevator / classroom / office / bathroom / other)

v1, v2 and v3 are the same models.

| model | public test (148) | QU test (82) | combined test (230) |
|---|---|---|---|
| SVM (v1 = v2 = v3) | 0.858 | 0.707 | 0.804 |
| **fine-tuned (kept, v1 = v2 = v3)** | 0.865 | 0.695 | 0.804 |

Per class, fine-tuned: top answer right (photos), and **what the voice says** (right / another class / silent):

| class | public test | QU test | combined test | voice, public test | voice, QU test |
|---|---|---|---|---|---|
| corridor | 0.97 (31) | 0.96 (26) | 0.96 (57) | 26 / 0 / 5 | 23 / 0 / 3 |
| elevator | 1.00 (9) | 1 of 2 (**2**) | 0.91 (11) | 9 / 0 / 0 | 1 / 0 / 1 |
| classroom | 0.85 (26) | 0.66 (38) | 0.73 (64) | 20 / 0 / 6 | 23 / 1 / 14 |
| office | 0.92 (24) | no QU photos (**0**) | 0.92 (24) | 17 / 1 / 6 | - |
| bathroom | 0.86 (28) | 0.38 (16) | 0.68 (44) | 24 / 0 / 4 | 6 / 6 / 4 |
| other (never said) | 0.70 (30) | no QU photos (**0**) | 0.70 (30) | 3 said as a room, 27 silent | - |

Precision of a spoken place on the QU test: corridor 0.82 (23 of 28: the other 5 are bathA photos), classroom
1.00, bathroom 1.00, elevator 1 of 2. Thresholds: corridor 0.893, elevator 0.886, classroom 0.805, office 0.974,
bathroom 0.345.

- **No QU test photos for office and other, only 2 for elevator**: the QU place number covers corridor,
  classroom and bathroom only.
- The QU bathroom (bathA: long counters, cubicle doors) is called "corridor" (8 of 16): the public bathroom photos
  are mostly homes and hotels. QU classroom B goes to office / other.

Confusion matrices (rows: SVM, fine-tuned; columns: public, QU, combined test): ![place confusion](place_confusion.png)

## The 10 worst QU mistakes (`results/qu_mistakes.jpg`)

The kept models' wrong top answers, most confident first, and whether the voice would say them: 7 place
mistakes (bathA called corridor / elevator, classB called other / office; 6 of them spoken) and 3 stairs mistakes
(stairG down called "up" twice, spoken; stairJ down called "none", silent), all with confidence 0.98 to 1.00. Of
all QU test mistakes, 12 of 17 stairs and 7 of 25 place mistakes would be spoken. Full list:
`results/qu_mistakes.csv`.

![worst QU mistakes](qu_mistakes.jpg)

## Open points

1. **QU down staircases**: 12 of 23 QU down photos are said "stairs going up" with high confidence (stairG, stairA,
   stairJ). Neither thresholds nor the four training options fix this; more QU down photos from more staircases
   in train is the next step (the team's videos -> `11_frames_from_video.py` -> rebuild -> retrain).
2. The speak thresholds were set on all held-out photos (mostly public ones, only 114 QU); on the QU photos alone a
   spoken "up" is right less often. When the videos have added QU photos, the thresholds can be checked again.
3. Place on QU: bathroom 0.38; office / other / elevator untested on QU.

## Training details (v3)

| | stairs | place |
|---|---|---|
| train / val photos (QU in train) | 941 / 92 (114, counted 3 times for the fine-tuned model) | 1 242 / 133 (48, counted once) |
| class weights (fine-tuned) | up 0.84, down 1.80, none 0.80 | corridor 0.75, elevator 2.80, classroom 0.91, office 1.06, bathroom 0.93, other 0.84 |
| fine-tuning settings (chosen by 22) | v2 settings: layer4 + fc, 15 epochs, early stopping on val accuracy (patience 4), basic augmentation | the same |
| SVM: best on val | RBF, C = 1 (0.935) | RBF, C = 1 (0.917) |
| fine-tuning: epochs run / best | 11 / 7 (val 0.989) | 14 / 10 (val 0.910) |
| fine-tuning time | 6.3 min | 8.7 min |
| 5-fold cross-validation | 8 versions, 195 min | 4 versions, 69 min |
| speak thresholds | up 0.758, down 0.96 | corridor 0.893, elevator 0.886, classroom 0.805, office 0.974, bathroom 0.345 |
| ONNX copy | max difference 6.7e-6, same class | 3.8e-6, same class |

The held-out probabilities of every version: `data/processed/<head>_cv_probs.npz`. Backups of the v2 models:
`models/v2/` (identical to the v3 ones).

Curves: ![stairs curves](stairs_curves.png) ![place curves](place_curves.png)

## Earlier runs (full reports in git)

| run | stairs public test | place public test | report |
|---|---|---|---|
| first run, 2026-11-03 | fine-tuned 0.930 (kept), SVM 0.895 | SVM 0.873 (kept), fine-tuned 0.892 | `results/accuracy.md` at commit 3fbbb17 |
| data round 2, 2026-11-07 | SVM 0.922 (kept), fine-tuned 0.981 | SVM 0.858 (kept), fine-tuned 0.838 | at commit 3cf27f5 |
| QU photos v1, 2026-11-11 | fine-tuned 0.912 (kept), SVM 0.941 | fine-tuned 0.865 (kept), SVM 0.858 | at commit 7fffe7a |
| QU photos v2, 2026-11-12 | fine-tuned + down rule 0.961 (kept), fine-tuned 0.980, SVM 0.951 | the same as v1 | at commit 81e50bc (down rule, "careful", v2 cross-validation tables) |
| v3, 2026-11-15 | fine-tuned 0.980 (kept, = v2), SVM 0.951 | the same as v1 | this file |
