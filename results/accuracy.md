# Step 3: accuracy of the two heads (data round 2)

Date: 2026-11-07. Trained and tested on the **CPU** (Smart App Control blocks CUDA, see docs/gpu_options.md).
Data: `data/processed/<head>_manifest.csv` (data round 2, after the team review). Settings: `config/train.yaml`,
**unchanged since the first run** (git commit 3fbbb17, 2026-11-03).
Scripts: `20_train_svm.py`, `21_finetune.py`, `23_evaluate.py` (numbers in `results/<head>_metrics.json`) and
`24_compare_first_run.py` (fair before / after, numbers in `results/<head>_compare.json`); in round 2 these two
were still called 22_evaluate.py and 23_compare_first_run.py.

- **SVM baseline**: frozen ImageNet ResNet-18 -> 512 features -> scaling -> SVM with `class_weight="balanced"`.
  Kernel (linear / RBF) and C (0.01 to 100) chosen on the **val** split only.
- **Fine-tuned ResNet-18**: new last layer; only `layer4` and `fc` learn, the rest frozen. Augmentation on train
  only, class weights in the loss, AdamW (lr 0.0003), batch 32, early stopping on val accuracy (patience 4).
- **Which model we keep** (round 2): the better **val** accuracy; on a tie the simpler SVM. The test sets were
  not used to choose anything. From the next retrain on, the choice is made by 5-fold cross-validation
  (`22_choose_model.py`, see "Round 2 fixes" below).
- **QU test**: no QU photos yet, so there is no QU column with numbers.
- Uncertainty: with 100 to 150 test photos, an accuracy has a 95 % margin of about +-4 to 6 points; for one class
  with 9 to 15 test photos, one photo moves its recall by 7 to 11 points.

## What changed in the data (first run -> data round 2)

1. Near-copies (crops, burst photos: ResNet-18 cosine >= 0.95) are now in the same duplicate group, so they never
   end up in two splits.
2. New photos: Places365 (place head; 256 px), the stairs labelling pool (Roboflow photos without direction, MIT
   "stairscase", Places365 "staircase") labelled by Claude, "other" without auditorium (looks like a lecture
   room; replaced by indoor pool).
3. **Team review**: the team checked all 2 985 photos of the class folders and moved 483 into `_wrong`
   (elevator 206, office 65, classroom 60, other 46, corridor 40, bathroom 19, down 19, none 15, up 13); those and
   75 copies of them are out. Only photos the team checked are used (2 502).

| photos (train / val / test) | first run | data round 2 |
|---|---|---|
| stairs: up | 282 / 31 / 35 | 353 / 40 / 44 |
| stairs: down | 136 / 16 / 16 | 126 / 14 / 15 |
| stairs: none | 282 / 31 / 35 | 352 / 39 / 44 |
| place: corridor | 203 / 22 / 25 | 251 / 28 / 31 |
| place: elevator | 81 / 9 / 10 | 74 / 9 / 9 |
| place: classroom | 91 / 11 / 11 | 204 / 23 / 26 |
| place: office | 87 / 10 / 11 | 195 / 22 / 24 |
| place: bathroom | 160 / 17 / 20 | 223 / 24 / 28 |
| place: other | 202 / 23 / 25 | 247 / 27 / 30 |

## Before / after

Two kinds of numbers:

- **own test set**: each run on its own test set. These are different photos: the new test set is bigger and,
  for the place head, 40 of its 148 photos are Places365 photos (the first-run test set was all MIT).
- **same photos (fair)**: the saved first-run models and the new models on the same photos: the new test set
  without every photo the first run used. Left out: **stairs 73 of 103** (67 were in the first run's train
  split, 6 in its val split, 0 more as copies / near-copies); **place 88 of 148** (85 in train, 3 in val, 0
  copies). This leaves 30 stairs and 60 place photos. Note what is left: mostly photos from sources that are
  new in round 2 (place: 40 Places365 + 20 MIT; stairs: 13 of the 18 up / down photos are hand-labelled pool
  photos). Neither model saw these photos, but the new models saw other photos of the same kinds, so this gain
  mixes "cleaner labels" with "more kinds of photos".

### Stairs head (up / down / none)

| | first run | data round 2 |
|---|---|---|
| SVM: val accuracy | 0.910 | 0.946 |
| SVM: own test | 0.895 (77 / 86) | 0.922 (95 / 103) |
| SVM: same 30 photos | 0.900 (27 / 30) | 0.933 (28 / 30) |
| fine-tuned: val accuracy | 0.936 | 0.935 |
| fine-tuned: own test | 0.930 (80 / 86) | **0.981** (101 / 103) |
| fine-tuned: same 30 photos | 0.867 (26 / 30) | 0.967 (29 / 30) |
| kept (val rule) | fine-tuned | **SVM** (by one val photo) |

Per class, own test sets (first run -> data round 2):

| class (test photos) | SVM recall | SVM F1 | fine-tuned recall | fine-tuned F1 |
|---|---|---|---|---|
| up (35 -> 44) | 0.89 -> 0.95 | 0.90 -> 0.94 | 0.94 -> 0.95 | 0.92 -> 0.98 |
| down (16 -> 15) | 0.88 -> **0.73** | 0.78 -> 0.76 | 0.81 -> **1.00** | 0.87 -> 0.94 |
| none (35 -> 44) | 0.91 -> 0.95 | 0.95 -> 0.95 | 0.97 -> 1.00 | 0.97 -> 1.00 |

Per class, same 30 photos (recall, first run -> data round 2):

| class (photos) | SVM | fine-tuned |
|---|---|---|
| up (14) | 0.93 -> 0.93 | 0.86 -> 0.93 |
| down (4) | 0.50 -> 0.75 | 0.50 -> 1.00 |
| none (12) | 1.00 -> 1.00 | 1.00 -> 1.00 |

30 photos with 4 "down" are too few for strong claims: the differences are 1 to 3 photos.

### Place head (corridor / elevator / classroom / office / bathroom / other)

| | first run | data round 2 |
|---|---|---|
| SVM: val accuracy | 0.913 | 0.917 |
| SVM: own test | 0.873 (89 / 102) | 0.858 (127 / 148) |
| SVM: same 60 photos | 0.550 (33 / 60) | **0.767** (46 / 60) |
| fine-tuned: val accuracy | 0.913 | 0.902 |
| fine-tuned: own test | 0.892 (91 / 102) | 0.838 (124 / 148) |
| fine-tuned: same 60 photos | 0.600 (36 / 60) | 0.750 (45 / 60) |
| kept (val rule) | SVM | **SVM** |

Per class, own test sets (first run -> data round 2):

| class (test photos) | SVM recall | SVM F1 | fine-tuned recall | fine-tuned F1 |
|---|---|---|---|---|
| corridor (25 -> 31) | 0.96 -> 0.87 | 0.92 -> 0.89 | 1.00 -> 0.94 | 0.96 -> 0.94 |
| elevator (10 -> 9) | 0.60 -> **1.00** | 0.75 -> 0.90 | 0.90 -> 0.89 | 0.95 -> 0.84 |
| classroom (11 -> 26) | 0.82 -> 0.81 | 0.90 -> 0.84 | 0.91 -> 0.77 | 0.91 -> 0.80 |
| office (11 -> 24) | 0.91 -> 0.92 | 0.91 -> 0.86 | 0.91 -> 0.75 | 0.71 -> 0.84 |
| bathroom (20 -> 28) | 0.85 -> 0.89 | 0.90 -> 0.94 | 0.80 -> 0.86 | 0.89 -> 0.87 |
| other (25 -> 30) | 0.92 -> 0.77 | 0.82 -> 0.75 | 0.84 -> 0.83 | 0.89 -> 0.75 |

Per class, same 60 photos (recall, first run -> data round 2):

| class (photos) | SVM | fine-tuned |
|---|---|---|
| corridor (10) | 0.80 -> 0.80 | 0.90 -> 0.90 |
| elevator (0) | no photos | no photos |
| classroom (14) | 0.21 -> **0.71** | 0.21 -> **0.71** |
| office (12) | 0.33 -> 0.83 | 0.67 -> 0.50 |
| bathroom (11) | 0.64 -> 0.73 | 0.55 -> 0.73 |
| other (13) | 0.85 -> 0.77 | 0.77 -> 0.92 |

What this says:

- **Own test, place head, looks worse (0.873 -> 0.858) but is a harder test set.** On its 108 MIT photos the new
  SVM gets 0.907, on its 40 Places365 photos 0.725 (fine-tuned: 0.898 / 0.675). Places365 photos are small
  (256 px) and much more varied than MIT's professional room photos. The first-run test set had no such photos.
- **Same photos: the new models are clearly better on the place head** (SVM +22 points, fine-tuned +15). Most of
  the gain is classroom: the first run called 10 of 14 lecture rooms "other", because its "other" class
  contained auditoriums. With auditorium gone from "other" and lecture rooms added to classroom, this is fixed.
- **Stairs: better on every number except SVM down recall**, which fell from 0.88 to 0.73 (11 of 15). The
  fine-tuned model finds all 15 down photos.
- No elevator photo is in the fair set: all 9 elevator test photos were in the first run's train split, so the
  first-run models cannot be scored fairly on elevators.

## Data round 2 results (full new test set)

### Stairs head

| model | val (93) | public test (103) | QU test | CPU ms / photo | GPU |
|---|---|---|---|---|---|
| **SVM (linear, C = 0.01)** | **0.946** | 0.922 (95 / 103) | no photos yet | 26 | blocked |
| fine-tuned ResNet-18 (best epoch 4 of 8, 4.8 min) | 0.935 | 0.981 (101 / 103) | no photos yet | 29 | blocked |

| class (test photos) | SVM P | SVM R | SVM F1 | fine-tuned P | fine-tuned R | fine-tuned F1 |
|---|---|---|---|---|---|---|
| up (44) | 0.93 | 0.95 | 0.94 | 1.00 | 0.95 | 0.98 |
| down (15) | 0.79 | 0.73 | 0.76 | 0.88 | 1.00 | 0.94 |
| none (44) | 0.95 | 0.95 | 0.95 | 1.00 | 1.00 | 1.00 |

Confusion matrices: ![stairs confusion](stairs_confusion.png)

**Kept: SVM**, by the rule fixed before testing (val 0.946 against 0.935: 88 against 87 of 93 val photos).
Honest note: on the test set the fine-tuned model is much better (101 against 95 of 103, and it finds all down
photos). Switching because of the test set would be tuning on the test set, so the rule stays; the choice should
be checked again on the QU test set, where it matters.

### Place head

| model | val (133) | public test (148) | QU test | CPU ms / photo | GPU |
|---|---|---|---|---|---|
| **SVM (RBF, C = 1)** | **0.917** | 0.858 (127 / 148) | no photos yet | 76 (*) | blocked |
| fine-tuned ResNet-18 (best epoch 4 of 8, 6.0 min) | 0.902 | 0.838 (124 / 148) | no photos yet | 31 | blocked |

(*) measured once while other programs were running; both models need the same one ResNet-18 pass, so the SVM
cannot really be 2.5 times slower (first run: 41 to 50 ms).

| class (test photos) | SVM P | SVM R | SVM F1 | fine-tuned P | fine-tuned R | fine-tuned F1 |
|---|---|---|---|---|---|---|
| corridor (31) | 0.90 | 0.87 | 0.89 | 0.94 | 0.94 | 0.94 |
| elevator (9) | 0.82 | 1.00 | 0.90 | 0.80 | 0.89 | 0.84 |
| classroom (26) | 0.88 | 0.81 | 0.84 | 0.83 | 0.77 | 0.80 |
| office (24) | 0.81 | 0.92 | 0.86 | 0.95 | 0.75 | 0.84 |
| bathroom (28) | 1.00 | 0.89 | 0.94 | 0.89 | 0.86 | 0.87 |
| other (30) | 0.74 | 0.77 | 0.75 | 0.68 | 0.83 | 0.75 |

Confusion matrices: ![place confusion](place_confusion.png)

**Kept: SVM** (val 0.917 against 0.902; it is also 3 photos better on the test set).

Typical mistakes (`place_mistakes.jpg`): "other" is still the class most errors go into or come from (SVM: 7 of
its 30 "other" photos wrong, 8 photos of other classes called "other"): big lecture halls and long open halls
become "other", lobbies and lab photos become corridor or office.

## The two smallest classes: elevator and down

**Elevator** (92 photos: 74 train, 9 val, 9 test; the team kept only 22 of the 199 Places365 "elevator" photos,
which were mostly front doors, door close-ups, corridors and hotel lobbies).

- Test: the SVM finds **all 9** (recall 1.00, first run 0.60) but also calls 2 bathrooms "elevator"
  (precision 0.82). The fine-tuned model finds 8 of 9 (the 9th it calls bathroom) and also calls 2 bathrooms
  "elevator".
- Val + test together (18 photos, more stable): both models get 17 of 18 right. Photos wrongly called
  "elevator": SVM 3 bathrooms + 2 corridors, fine-tuned 4 bathrooms + 2 corridors. So elevator is mixed up with
  **bathroom** (small closed rooms with metal or mirror walls and cubicle doors: `place_mistakes.jpg` shows a
  toilet cubicle and a washbasin seen through a door) and **corridor** (doors along a hallway).
- Caveat: all 18 val / test elevators are MIT photos; the 22 Places365 elevators happen to be all in train. With
  9 test photos, one photo is 11 points of recall.

**Down** (155 photos: 126 train, 14 val, 15 test; fewer than in the first run, 136 train, because the team
removed 19 down photos and their 35 copies).

- Test: SVM finds 11 of 15 (recall 0.73: 3 called up, 1 none) and calls 1 up and 2 none photos "down". The
  fine-tuned model finds **all 15** and calls 2 up photos "down" (precision 0.88).
- Val + test together (29 photos): SVM 22 right (6 called up, 1 none); fine-tuned 27 right (2 called up).
- So down is mixed up with **up**: stairs seen from the top and from the bottom share the same parts (steps,
  rails), and frozen ImageNet features (SVM) do not keep the direction well; fine-tuning learns it better.
  `stairs_mistakes.jpg`: down photos with strong stripes on the steps or seen at an angle become "up".

## Known limitation: near-copies below the 0.95 rule

Most similar photo pair in two different splits: cosine 0.935 (stairs) and 0.923 (place), under the 0.95 limit
(`dataset_report.md`). Some pairs below the limit are still the same scene: see the leakage check in "Round 2
fixes" below.

## Photos that may be labelled wrong (suspects)

New lists from the round-2 fine-tuned models: `stairs_suspects.jpg` / `place_suspects.jpg` (paths in
`stairs_suspects.csv` / `place_suspects.csv`), 15 per class, for the next review with `07_review.py`.

## Training details

| | stairs | place |
|---|---|---|
| train / val photos | 831 / 93 | 1 194 / 133 |
| class weights | up 0.78, down 2.20, none 0.79 | corridor 0.79, elevator 2.69, classroom 0.98, office 1.02, bathroom 0.89, other 0.81 |
| SVM: best on val | linear, C = 0.01 (0.946; rbf best 0.914) | RBF, C = 1 (0.917; linear best 0.857) |
| fine-tuning: epochs run / best | 8 / 4 (early stop) | 8 / 4 (early stop) |
| time per epoch / total | 32 to 39 s / 4.8 min | 43 to 48 s / 6.0 min |
| overfitting | train accuracy 0.99 by epoch 7, val loss jumps around: early stopping needed | train 0.97 by epoch 8, val stays 0.84 to 0.90 |
| ONNX copy (`models/<head>_resnet18.onnx`) | max difference to PyTorch 4.3e-6 on 10 photos, same class | 5.7e-6, same class |

Curves: ![stairs curves](stairs_curves.png) ![place curves](place_curves.png)

The first-run models and data are kept for comparisons: `models/first_run/`, `data/processed/first_run/`.

## Round 2 fixes (2026-11-08, no retraining yet)

- **6 more down labels rejected** by the team ("team review 2" in `data/processed/rejected.csv`): MIT N24, N28,
  S28, N457075, N457078 and Places365 00009910, labels by Claude that were doubtful (stairs going up seen from
  the bottom, no steps visible, or curved stairs seen from the side). None has a near-copy under the 0.95 rule.
  They leave the data set at the next rebuild; **the numbers above still include them** (N28 is one of the 15
  down test photos, the other 5 are in train).
- **Leakage check below the rule** (`09_dataset_report.py` -> `near_pairs.csv`, `near_pairs.jpg`): train / val
  photos with a test photo above cosine 0.90: **stairs 4 pairs, place 7 pairs**. Looking at them, **3 are the
  same scene, all stairs "down"**: S28 / N28 (both now rejected) and two pairs of Mendeley WhatsApp photos
  (`IMG-20210903-WA0013` / `WA0014` and `WA0001` / `WA0004`: the same staircase, a few shots apart). The other 8
  are different places that look alike: 6 pairs of long corridors (one of them stairs "none"), a corridor and an
  elevator, and two different elevators with open doors. Mendeley has 39
  of these WhatsApp photos from 6 dates (38 down, 5 of them in test), so more shots of the same staircase may
  sit below 0.90. The 0.95 rule is unchanged for now.
- **Model choice by 5-fold cross-validation** from the next retrain on (`22_choose_model.py`): one val split
  of about 100 photos is too small (stairs: 88 against 87 right). The same 5 folds for both models, a whole
  near-copy group (QU photos: a whole place) in one fold; inside each fold both models are trained exactly like
  20 / 21 (shared code in `src/models/train.py`) with a 10 % inner val split; all held-out predictions are
  scored together. Stairs: down recall first, then accuracy; place: macro F1 (the small elevator class counts
  as much as the others). The test sets stay out. CPU time: about 20 to 40 min (stairs) and 25 to 50 min (place).

## Next

1. QU photos with the hat camera: the QU test set is the number that matters for the demo, especially for
   elevators and for walking down stairs (both are the smallest classes, and every val / test elevator is MIT).
2. Retrain once with the QU photos: `04_build_dataset.py`, `05_make_splits.py`, `09_dataset_report.py`, then
   per head `20_train_svm.py`, `21_finetune.py`, `22_choose_model.py`, `23_evaluate.py`.
