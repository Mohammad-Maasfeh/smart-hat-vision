# Step 3: accuracy of the two heads (QU photos, before and after the fixes)

Dates: v1 2026-11-11 (QU photos + retrain), v2 2026-11-12 (safety-first stairs + QU weighting). Trained and
tested on the **CPU**, plugged in. Data: `data/processed/<head>_manifest.csv`, public photos (team-checked) plus our
QU hat-camera photos. Scripts: `22_choose_model.py` (choices, 5-fold cross-validation), `20_train_svm.py`,
`21_finetune.py`, `23_evaluate.py` (numbers in `results/<head>_metrics.json`), `25_qu_mistakes.py`.

**Honest reporting.** We have now looked at the QU test set twice: **QU test v1** (before the fixes) and **QU test
v2** (after the fixes). The fixes were chosen by cross-validation on train + val, not by the test set. New
staircases will come later as a final test that nobody looks at before the end.

- Three numbers per head: **public test**, **QU test**, and **combined test** (public + QU photos together).
- Uncertainty (95 %): about +-4 points for the 221 / 230 combined photos, +-6 for 100 to 150 photos, +-10 for the 82
  QU place photos, +-15 to 25 for one class with 15 to 40 photos.

## Data (the same for v1 and v2)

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

## What changed from v1 to v2 (all chosen by cross-validation, never by a test set)

1. **Tie rule** in early stopping: same val accuracy -> the epoch with the lower val loss. The v1 stairs model
   was kept at epoch 1 (train accuracy 0.80); v2 stops at epoch 7 of 11.
2. **Safety-first stairs choice**: stairs versions ranked by the number of "down" photos called "none" first (no
   warning at the top of the stairs), then down recall, then accuracy. Place: macro F1 (unchanged).
3. **QU weighting**: the QU train photos counted once or 3 times (oversampling), compared inside the
   cross-validation on the QU photos of the held-out folds (folds keep each place together).
4. **Down safety threshold** t: the stairs head says "stairs" with direction "down" when P(down) >= t even if it
   is not the top class. t = the largest value giving down recall >= 0.90 on the held-out folds: **t = 0.141**.
5. **Direction only when sure**: the direction ("up" / "down") is said only when it has at least a share s of
   P(up) + P(down); otherwise the hat says **"stairs ahead, careful"**. s = the smallest share for which a spoken
   direction is right on >= 95 % of the held-out stairs photos: **s = 0.932** (`config/app.yaml`).

## Model choice v2 (`22_choose_model.py`, 5-fold cross-validation on train + val)

Stairs (1 033 photos, 114 QU): rank = (minus "down" called "none", down recall, accuracy), higher is better.

| version | all held-out photos | QU held-out photos | accuracy |
|---|---|---|---|
| SVM, QU weight 1 | -9, 0.621, 0.880 | -3, 0.500, 0.728 | 0.880 |
| SVM, QU weight 3 | -9, 0.608, 0.875 | -3, 0.438, 0.702 | 0.875 |
| fine-tuned, QU weight 1 | -15, 0.693, 0.897 | -7, 0.406, 0.719 | 0.897 |
| **fine-tuned, QU weight 3** | **-8, 0.819, 0.913** | -5, 0.781, 0.816 | 0.913 |

QU weight: SVM 1, fine-tuned **3** (on the QU held-out photos the fine-tuned model finds 0.78 of the down photos
with weight 3, 0.41 with weight 1). Kept: **fine-tuned, QU weight 3** (8 "down" called "none" against 9 for the
SVM).

Effect of the two rules on the held-out photos (kept model):

| held-out photos | plain model | + down rule (t = 0.141) | + direction share (s = 0.932) = the app |
|---|---|---|---|
| down (166): down / careful / up / nothing | 136 / 0 / 22 / 8 | 150 / 0 / 13 / 3 | 115 / 37 / 11 / 3 |
| up (431): down / careful / up / nothing | 39 / 0 / 379 / 13 | 80 / 0 / 338 / 13 | 12 / 82 / 324 / 13 |
| none (436): down / careful / up / nothing | 2 / 0 / 6 / 428 | 8 / 0 / 6 / 422 | 5 / 3 / 6 / 422 |

The down rule gives 6 extra false "down" on "none" photos and 41 more "up" photos called "down"; the direction
share then turns most of the uncertain directions into "stairs ahead, careful".

Place (1 375 photos, 48 QU): macro F1 SVM 0.834 (weight 1) / 0.840 (weight 3), fine-tuned **0.856 (weight 1)** /
0.849 (weight 3); on the QU held-out photos weight 3 is not better for either model, so both keep weight 1.
Kept: **fine-tuned, weight 1**, the same as v1: the v2 place models are identical to v1 (same data, same seed, no
tie in early stopping).

## Stairs head (up / down / none)

| model | public test (102) | QU test (119) | combined test (221) |
|---|---|---|---|
| v1 SVM | 0.941 | 0.882 | 0.910 |
| v1 fine-tuned (kept in v1, epoch 1) | 0.912 | 0.874 | 0.891 |
| v2 SVM (QU weight 1) | 0.951 | 0.882 | 0.914 |
| v2 fine-tuned (QU weight 3, epoch 7) | **0.980** | 0.857 | 0.914 |
| v2 fine-tuned + down rule (kept) | 0.961 | 0.866 | 0.909 |

**QU "down" photos (23, from 5 staircases)**: what each version says

| version | "stairs going down" | "stairs ahead, careful" | "stairs going up" | nothing (dangerous) | stairs warned at all |
|---|---|---|---|---|---|
| v1 fine-tuned (the v1 app) | 9 | - | 6 | **8** | 15 |
| v2 fine-tuned | 6 | - | 14 | 3 | 20 |
| v2 + down rule | 8 | - | 12 | 3 | 20 |
| **v2 app (down rule + direction share)** | 1 | 10 | 9 | **3** | **20** |

QU down recall: v1 0.39 (9 / 23), v2 + down rule 0.35 (8 / 23), v2 app 0.04 "going down" + 0.43 "careful".

What the v2 app says per test set and true class (`app_answers` in `results/stairs_metrics.json`):

| photos | public test: down / careful / up / nothing | QU test | combined test |
|---|---|---|---|
| down | 14 / 1 / 0 / 0 (of 15) | 1 / 10 / 9 / 3 (of 23) | 15 / 11 / 9 / 3 (of 38) |
| up | 0 / 4 / 38 / 1 (of 43) | 0 / 1 / 21 / 0 (of 22) | 0 / 5 / 59 / 1 (of 65) |
| none | 0 / 1 / 0 / 43 (of 44) | 0 / 0 / 0 / 74 (of 74) | 0 / 1 / 0 / 117 (of 118) |

Per QU test staircase, down photos (v2 app): stairA 2 up, 2 nothing (wide steps seen from the top in a big hall);
stairC 1 up, 3 careful; stairE 4 careful (the model says "down" with P(down) 0.65 to 0.91, under the 0.932 share);
stairG 4 up (P(up) 0.93 to 0.99: confidently wrong); stairJ 1 down, 3 careful, 2 up, 1 nothing (curved glass).

What this says:

- **The dangerous mistake went down**: "nothing" on a QU down photo 8 -> 3, so the hat warns of stairs on 20 of 23
  down photos instead of 15; on photos without stairs it stays silent (74 of 74 QU, 117 of 118 combined).
- **The direction on QU down photos is still poor**: 9 of 23 are said "going up" with high confidence (stairG,
  stairA, stairJ), which no threshold can catch; the direction share removes wrong directions on the held-out
  folds (13 -> 11 down photos, 80 -> 12 up photos said "down") but on the QU test it mostly turns right "down"
  answers (stairE) into "careful".
- The cross-validation promised down recall 0.90 with the rule; the QU test staircases reach 0.35: the 5 test
  staircases look different from the 6 in train (only 23 photos, so this is uncertain, but the gap is large).
- Public test: the v2 fine-tuned model is the best one so far (0.980, all 15 down photos).

Confusion matrices (rows: SVM, fine-tuned, fine-tuned + down rule; columns: public, QU, combined test):
![stairs confusion](stairs_confusion.png)
(v1 matrices: `results/stairs_confusion.png` at commit 7fffe7a.)

## Place head (corridor / elevator / classroom / office / bathroom / other)

v1 and v2 are the same models (see "Model choice v2").

| model | public test (148) | QU test (82) | combined test (230) |
|---|---|---|---|
| SVM (v1 = v2) | 0.858 | 0.707 | 0.804 |
| **fine-tuned (kept, v1 = v2)** | 0.865 | 0.695 | 0.804 |

Per class, fine-tuned (recall; QU test photos in brackets):

| class | public test | QU test | combined test |
|---|---|---|---|
| corridor | 0.97 (31) | 0.96 (26) | 0.96 (57) |
| elevator | 1.00 (9) | 1 of 2 (**2**) | 0.91 (11) |
| classroom | 0.85 (26) | 0.66 (38) | 0.73 (64) |
| office | 0.92 (24) | no QU photos (**0**) | 0.92 (24) |
| bathroom | 0.86 (28) | 0.38 (16) | 0.68 (44) |
| other | 0.70 (30) | no QU photos (**0**) | 0.70 (30) |

- **No QU test photos for office and other, only 2 for elevator**: the QU place number covers corridor,
  classroom and bathroom only.
- The QU bathroom (bathA: long counters, cubicle doors) is called "corridor" (8 of 16): the public bathroom photos
  are mostly homes and hotels. QU classroom B goes to office / other.

Confusion matrices (rows: SVM, fine-tuned; columns: public, QU, combined test): ![place confusion](place_confusion.png)

## The 10 worst QU mistakes (`results/qu_mistakes.jpg`)

What the v2 app would say, most confident first ("stairs ahead, careful" on a staircase counts as right):
7 place mistakes (5 bathA called corridor / elevator, 2 classB called other / office) and 3 stairs mistakes (stairG
down called "up" twice, stairJ down called "none"), all with confidence 0.98 to 1.00. Full list:
`results/qu_mistakes.csv`.

![worst QU mistakes](qu_mistakes.jpg)

## Open points

1. **QU down direction**: the model is confidently wrong on stairG and part of stairA / stairJ. More QU down
   photos in train (different staircases) is the only real fix; the final test staircases will show whether the
   v2 weighting generalises.
2. The direction share (0.932) is high because the held-out direction errors are confident too: the hat says
   "stairs ahead, careful" for 37 of 166 held-out down photos and 82 of 431 up photos.
3. Place on QU: bathroom 0.38; office / other untested on QU.

## Training details (v2)

| | stairs | place |
|---|---|---|
| train / val photos (QU in train) | 941 / 92 (114, counted 3 times for the fine-tuned model) | 1 242 / 133 (48, counted once) |
| class weights (fine-tuned) | up 0.84, down 1.80, none 0.80 | corridor 0.75, elevator 2.80, classroom 0.91, office 1.06, bathroom 0.93, other 0.84 |
| SVM: best on val | RBF, C = 1 (0.935) | RBF, C = 1 (0.917) |
| fine-tuning: epochs run / best | 11 / 7 (val 0.989) | 14 / 10 (val 0.910) |
| fine-tuning time | 7.3 min | 9.3 min |
| 5-fold cross-validation (4 versions) | 52 min (first run), 50 min (second run) | 63 min |
| ONNX copy | max difference 6.7e-6, same class | 3.8e-6, same class |
| choices | t = 0.141, s = 0.932 (`results/stairs_choice.json`, `config/app.yaml`) | |

The held-out probabilities of every version: `data/processed/<head>_cv_probs.npz` (stairs). The cross-validation
of stairs was run twice (2026-11-11 and 2026-11-12, the second to save these probabilities): the same results to
the last digit (t = 0.14054568111896515 both times).

Curves: ![stairs curves](stairs_curves.png) ![place curves](place_curves.png)

## Earlier runs (full reports in git)

| run | stairs public test | place public test | report |
|---|---|---|---|
| first run, 2026-11-03 | fine-tuned 0.930 (kept), SVM 0.895 | SVM 0.873 (kept), fine-tuned 0.892 | `results/accuracy.md` at commit 3fbbb17 |
| data round 2, 2026-11-07 | SVM 0.922 (kept), fine-tuned 0.981 | SVM 0.858 (kept), fine-tuned 0.838 | at commit 3cf27f5 |
| QU photos v1, 2026-11-11 | fine-tuned 0.912 (kept), SVM 0.941 | fine-tuned 0.865 (kept), SVM 0.858 | at commit 7fffe7a |
| QU photos v2, 2026-11-12 | fine-tuned + down rule 0.961 (kept), fine-tuned 0.980, SVM 0.951 | the same as v1 | this file |
