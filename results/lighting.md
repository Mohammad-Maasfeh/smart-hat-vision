# Lighting test: how the model handles different light (2026-11-22)

**Result: the app keeps v1.1.** v1.1 stays at 96 to 98 % on stairs from over-exposed down to half dark, and the
app's own light check says "too dark" before the answers really fall. A candidate trained with darkened copies (v1.2)
was much better in the dark but missed a staircase going down in normal light and sometimes called stairs going
down "up", so it was not kept (section 4). Figure: `results/lighting_test.png`.

## For the doctor: three sentences

1. Our model keeps working when the light changes: from over-exposed to half the normal light it still finds the
   stairs right 96 to 98 % of the time and the room 92 to 93 %, because the image network we use (DINOv2, by Meta)
   learned from 142 million photos whose brightness was changed on purpose during its training.
2. When it gets very dark the camera picture turns mostly into noise and the answers drop (almost fully dark: 59 %
   for stairs and 56 % for rooms), but our own light check already says "too dark" from a third of the normal light
   on (94 % of the test photos), so the user is warned before that.
3. We also trained a version with darkened copies of the training photos: it was clearly better in the dark (85
   instead of 59 % at the darkest level), but in normal light it missed one more "stairs going down" and sometimes
   called stairs going down "up", so for safety we kept the original model.

## 1. The test

The **test photos only** (public test + our QU test photos, both heads: 221 stairs and 230 room photos, never used
for training), each at 7 light levels, made in memory by `src/models/lighting.py` (settings: `lighting` in
`config/train.yaml`; script: `scripts/3_evaluation/30_lighting_test.py`):

- x1.5 brighter (over-exposed): every pixel x 1.5, bright parts cut at white;
- x1.0 normal: the photo as it is (these are exactly the test numbers of `results/FINAL_RESULTS.md`);
- x0.7 slightly dim, x0.5 half dark, x0.3 dark, x0.15 very dark, x0.08 almost fully dark, like a real low-light
  camera: every pixel x the level, a slight blur (Gaussian, sigma 1 px x (1 - level)), camera noise that grows as it
  gets darker (standard deviation 12 x (1 - level) on the 0-255 scale, per colour: 3.6 at x0.7, 11 at x0.08), and
  the camera's JPEG compression (quality 75, typical for a webcam; the hat camera's own setting cannot be read).

The answer of a head is its top class, which is what the voice says (`speak_min_prob` is 0 for every class).

**The "too dark" check**: `light_level` in `src/scratch/color.py` (our own RGB -> HSV): the mean brightness V (0 to 1)
of every 8th pixel; below `light_dark_below: 0.20` (in `config/app.yaml`) the frame is "dark". The app says "too
dark" when "dark" holds the majority of the light checks of the last second (`light_window_s: 1.0`), at most once a
minute, and it skips the rooms head while it is dark (the stairs head keeps running: stairwells are often dim). On
the test photos it starts at **x0.3**: 94 % of the photos are "dark" there, 8 % at x0.5, 2 % at x0.7.

## 2. Results: every level, v1.1 / v1.2

Each cell: v1.1 (the app) / v1.2 (the candidate with lighting copies). 38 photos of stairs going down, 183 other
stairs photos (up or no stairs), 230 room photos. Numbers: `results/lighting_v1.1.json`, `results/lighting_v1.2.json`.

| light level | test photos our light check calls "dark" | stairs accuracy, % | stairs going down found (of 38) | stairs going down called "up" | false "stairs going down" (of 183 other photos) | rooms accuracy, % |
|---|---|---|---|---|---|---|
| x1.5 brighter (over-exposed) | 1 of 451 (0 %) | 96.8 / 95.9 | 36 / 34 | 0 / 2 | 4 / 4 | 91.7 / 93.0 |
| x1.0 normal | 1 of 451 (0 %) | 97.7 / 98.2 | 36 / 35 | 0 / 1 | 3 / 1 | 93.0 / 94.3 |
| x0.7 slightly dim | 7 of 451 (2 %) | 96.8 / 95.9 | 36 / 33 | 0 / 2 | 5 / 4 | 92.2 / 93.0 |
| x0.5 half dark | 38 of 451 (8 %) | 96.4 / 96.8 | 36 / 34 | 0 / 2 | 6 / 3 | 91.7 / 92.2 |
| x0.3 dark | 426 of 451 (94 %) | 92.3 / 97.3 | 36 / 35 | 0 / 1 | 15 / 3 | 90.4 / 91.3 |
| x0.15 very dark | 451 of 451 (100 %) | 85.5 / 95.0 | 38 / 34 | 0 / 3 | 31 / 6 | 79.1 / 87.4 |
| x0.08 almost fully dark | 451 of 451 (100 %) | 59.3 / 84.6 | 33 / 27 | 2 / 7 | 77 / 13 | 56.1 / 68.3 |

Note on v1.1 in the dark: it finds all 38 stairs going down at x0.15 partly because a very dark picture pushes it
towards "down": at x0.08 it says "stairs going down" for 77 of the 183 photos that are not going down (false alarms
on the cautious side). This is why the "too dark" warning matters: in near darkness the stairs answers are not reliable.

## 3. Why it works when the light changes a little, and why it fails in the dark

**Why a little more or less light does not matter much:**
- **What DINOv2 learned from**: Meta trained DINOv2 on 142 million photos without labels, by teaching it to describe
  two differently edited copies of the same photo in the same way. Its training code
  (`models/facebookresearch_dinov2_main/dinov2/data/augmentations.py`) changes the brightness at random between
  x0.6 and x1.4, and also the contrast, the colours, grey copies, blur and solarisation. So "the same staircase, a
  bit darker" gives almost the same 384 numbers: our x0.7 and x1.5 are close to what it was trained on.
- **Our pixel normalisation** (`src/models/backbone.py`, the same for training and live): the whole picture squeezed
  to 224 x 224 (the averaging also removes most of the pixel noise), the values put between 0 and 1, then the fixed
  ImageNet mean taken away and divided by the fixed standard deviation, as DINOv2 was trained. These numbers are
  the same for every picture, so this step alone does NOT undo a darker picture; it keeps our pictures in the form
  DINOv2 expects. The robustness comes from the network: what it learned (above), and its own normalisation layers
  inside (LayerNorm), which absorb part of a uniform change of brightness.
- **What the SVM decides on**: the shapes in DINOv2's description (step edges, railings, doors, desks), and shapes
  stay when the light dims; colours and brightness matter less.

**Why it fails when it gets very dark:**
- **The picture is gone**: at x0.08 the mean brightness is 0.05 (the brightest parts reach about 20 of 255); the
  camera noise (about 11) is as large as the picture's own detail, and the JPEG compression throws away the faint
  edges that are left. The step edges that tell up from down disappear first.
- **Far outside what DINOv2 ever saw**: its training darkened photos only to x0.6 and had no strong sensor noise,
  so its 384 numbers start to describe "dark noise" more than the scene.
- **The SVM never saw such numbers**: it still has to pick a class, so very dark pictures end up on one side of its
  boundaries: v1.1 says "stairs going down" too often for stairs photos and "corridor" or "other" for rooms.
- That is what the light check is for: from x0.3 on it calls almost every photo "dark", the app says "too dark" and
  stops naming rooms.

## 4. The candidate v1.2: trained with lighting copies

- **Backup first**: the v1.1 model files are in `models/v1.1_backup/` (with checksums); the app's files were never
  overwritten (the candidate was saved under its own name) and are byte for byte v1.1.
- **Lighting copies of the TRAINING photos only** (`scripts/1_data/28_lighting_copies.py`): every train and val photo
  at the 6 other levels, with exactly the same camera simulation: 14 448 files (stairs 6 198, rooms 8 250, 303 MB) in
  `data/processed/lighting_train/<head>/x<level>/<class>/`, with `<head>_manifest.csv` and a README. No test photo
  has a copy, and each copy keeps its photo's label, QU place, split and duplicate group: the QU place split is
  exactly as before. (Not in git: they include our QU photos.)
- **Chosen and trained the same way as before** (`scripts/2_training/29_lighting_train.py`, using
  `14_choose_model.py`'s own functions): the same 5 folds of the training photos, a photo's copies always in its
  photo's fold (no copy of a held-out photo is ever trained on), kernel and C on the inner val split, the QU weight
  by 14's rule (stairs 3, rooms 1), the speak thresholds from the held-out photos (all 0, as v1.1), then the final
  SVM on the train split + its copies (stairs RBF C = 1, rooms RBF C = 0.1). Check: v1.1 retrained on the same folds
  gives exactly 14's saved results (difference 0).
- **On held-out TRAINING photos** (cross-validation, no test photo involved), v1.1 / v1.2:

| | normal light | x0.3 | x0.15 | x0.08 |
|---|---|---|---|---|
| stairs accuracy, % | 96.5 / 97.1 | 93.1 / 96.4 | 83.9 / 93.2 | 62.8 / 81.5 |
| stairs going down found (of 166) | 149 / 146 | 147 / 148 | 136 / 145 | 81 / 145 |
| stairs going down called "up" (of 166) | 12 / 16 | 8 / 17 | 4 / 18 | 12 / 19 |
| rooms accuracy, % | 94.8 / 93.2 | 91.3 / 92.1 | 79.3 / 85.6 | 49.8 / 72.9 |

  The cross-validation already showed the trade: much better in the dark, but in normal light more stairs going down
  called "up" and rooms 1.6 points lower.

## 5. The decision (rules fixed before the candidate was measured on the test photos)

| rule | result | |
|---|---|---|
| better in the dark (average of x0.5, x0.3, x0.15, x0.08) | stairs 83.4 -> 93.4 %, rooms 79.3 -> 84.8 % | yes |
| not worse in normal light (x1.0), at most 0.5 point lower | stairs 97.7 -> 98.2 %, rooms 93.0 -> 94.3 %, but stairs going down found 36 -> 35 of 38 (2.6 points) | **no** |
| "stairs going down" never called "up" (at any level) | v1.2: 1 to 7 at every level, also 1 in normal light (v1.1: 0, except 2 at x0.08) | **no** |

**v1.2 is not kept; the app runs v1.1, unchanged** (its model files are byte for byte the v1.1 files). Kept as
evidence: the candidate's models (`models/v1.2_candidate_not_kept/`, not used by the app), the lighting copies
(`data/processed/lighting_train/`), the measurements (`results/lighting_v1.1.json`, `lighting_v1.2.json`,
`<head>_lighting_choice.json`) and this file. The test photos were looked at once for this single candidate, with
the rules written down before; a next try (for example copies only down to x0.3, where the light check has not yet
taken over) must again be chosen by cross-validation on the training photos, not on these test photos.

## Files

| file | what |
|---|---|
| `src/models/lighting.py` | the light levels and the low-light camera simulation (one function for test and copies) |
| `scripts/1_data/28_lighting_copies.py` | the lighting copies of the training photos |
| `scripts/2_training/29_lighting_train.py` | the candidate v1.2: cross-validation and final training |
| `scripts/3_evaluation/30_lighting_test.py` | the lighting test of one version on the test photos |
| `scripts/3_evaluation/31_lighting_figure.py` | `results/lighting_test.png` and the table above |
