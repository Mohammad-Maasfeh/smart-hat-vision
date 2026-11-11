# Step 3: accuracy of the two heads (QU photos + retrain)

Date: 2026-11-11. Trained and tested on the **CPU** (Smart App Control blocks CUDA, see docs/gpu_options.md).
Data: `data/processed/<head>_manifest.csv`, public photos (data round 2, team-checked) **plus our QU photos**
from the hat webcam. Settings: `config/train.yaml`, unchanged. Scripts: `20_train_svm.py`, `21_finetune.py`,
`22_choose_model.py` (model choice), `23_evaluate.py` (numbers in `results/<head>_metrics.json`),
`25_qu_mistakes.py` (worst QU mistakes).

- **SVM baseline**: frozen ImageNet ResNet-18 -> 512 features -> scaling -> SVM, `class_weight="balanced"`,
  kernel and C chosen on val.
- **Fine-tuned ResNet-18**: new last layer, only `layer4` + `fc` learn, augmentation, class weights, AdamW,
  early stopping on val accuracy (patience 4).
- **Which model we keep**: chosen by **5-fold cross-validation on train + val** (`22_choose_model.py`), never by
  the test sets: stairs by down recall first, then accuracy; place by macro F1.
- **Public test and QU test are reported separately.** Uncertainty (95 %): about +-6 points for 100 to 120 test
  photos, +-10 for the 82 QU place photos, +-15 to 25 for one class with 15 to 40 photos.

## Data

QU photos: 248 hat-camera photos (1280x720) in 25 places for the stairs head (11 staircases, 14 rooms /
corridors without stairs) and 15 places for the place head. A place is entirely train or entirely test
(`config/qu_split.yaml`); checked after the split: **no place, near-copy group or Mendeley WhatsApp series is in
two splits**. The near-copy step dropped 7 QU shots taken seconds after another of the same place (4 stairs,
3 place); no QU photo was dropped because of a public photo.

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

- QU test places: stairs A, C, E, G, J (5 staircases) and bathA, classB, C, D, F, corrA, B, C, D, G, elevA.
  QU train places: stairs B (escalator), D, F, H, I, K and classA, classE, corrE, corrF.
- The stairs QU split is train-heavy: 6 of the 11 staircases (69 of 115 up / down photos) are in train, as set
  in `config/qu_split.yaml`.
- The public **place** split is the same as in data round 2 (no place photo changed). The public **stairs** split
  is new (6 more "down" photos rejected by the team, WhatsApp series kept together), so stairs public-test
  numbers are not directly comparable with earlier runs.

## Model choice (`22_choose_model.py`, 5-fold cross-validation on train + val)

Same folds for both models; a whole near-copy group, WhatsApp series or QU place in one fold; every train / val
photo predicted once by a model that did not see it. The test sets are not used.

| stairs (1 033 photos) | down recall (decides) | accuracy | accuracy per fold |
|---|---|---|---|
| SVM | 0.627 (104 / 166) | 0.880 | 0.880, 0.884, 0.879, 0.879, 0.879 |
| **fine-tuned** | **0.693** (115 / 166) | **0.911** | 0.928, 0.903, 0.942, 0.913, 0.869 |

| place (1 375 photos) | macro F1 (decides) | accuracy | elevator recall | accuracy per fold |
|---|---|---|---|---|
| SVM | 0.832 | 0.838 | 0.735 | 0.811, 0.815, 0.844, 0.855, 0.866 |
| **fine-tuned** | **0.856** | **0.860** | 0.831 | 0.847, 0.902, 0.815, 0.880, 0.855 |

**Kept: fine-tuned for both heads.** Stairs: clearly (11 more down photos found, better in 4 of 5 folds).
Place: by 2.4 points of macro F1, mostly from the small elevator class; better in 3 of 5 folds.

## Stairs head (up / down / none)

| model | val (92) | public test (102) | QU test (119) | CPU ms / photo |
|---|---|---|---|---|
| SVM (RBF, C = 1) | 0.935 | 0.941 (96) | 0.882 (105) | 18 |
| **fine-tuned** (kept; best epoch 1 of 5) | 0.989 | 0.912 (93) | 0.874 (104) | 21 |

Per class (P = precision, R = recall):

| class | public test SVM P / R / F1 | public test fine-tuned P / R / F1 | QU test SVM P / R / F1 | QU test fine-tuned P / R / F1 |
|---|---|---|---|---|
| up (43 / QU 22) | 0.97 / 0.88 / 0.93 | 0.95 / 0.86 / 0.90 | 0.68 / 0.95 / 0.79 | 0.78 / 0.95 / 0.86 |
| down (15 / QU 23) | 0.78 / 0.93 / 0.85 | 0.87 / 0.87 / 0.87 | 0.91 / **0.43** / 0.59 | 1.00 / **0.39** / 0.56 |
| none (44 / QU 74) | 0.98 / 1.00 / 0.99 | 0.90 / 0.98 / 0.94 | 0.96 / 1.00 / 0.98 | 0.89 / 1.00 / 0.94 |

Confusion matrices (SVM public, SVM QU, fine-tuned public, fine-tuned QU): ![stairs confusion](stairs_confusion.png)

QU test per staircase (right answers; "stairs found" = up or down said, the direction aside):

| place | photos | SVM | fine-tuned | fine-tuned wrong as | stairs found SVM / fine-tuned |
|---|---|---|---|---|---|
| stairA down | 4 | 0 | 0 | none 4 | 2 / **0** |
| stairA up | 4 | 4 | 4 | | 4 / 4 |
| stairC down | 4 | 3 | 4 | | 4 / 4 |
| stairC up | 4 | 4 | 4 | | 4 / 4 |
| stairE down | 4 | 2 | 3 | up 1 | 4 / 4 |
| stairE up | 4 | 4 | 4 | | 4 / 4 |
| stairG down | 4 | 4 | 2 | none 2 | 4 / 2 |
| stairG up | 4 | 3 | 3 | none 1 | 4 / 3 |
| stairJ down (curved glass) | 7 | 1 | 0 | up 5, none 2 | 6 / 5 |
| stairJ up | 6 | 6 | 6 | | 6 / 6 |
| 10 places without stairs | 74 | 74 | 74 | | |

- **QU "down" is the weak spot**: 9 of 23 right with the fine-tuned model, and **8 of the 23 are called "none"**
  (no stairs at all), against 3 for the SVM. Almost all of it is stairA (wide steps seen from the top in a big
  hall: all 4 called "none") and stairJ (curved glass staircase: 5 called "up"). "Up" and "none" are almost
  perfect on QU (21 of 22, 74 of 74).
- Merged to stairs / none (`results/from_scratch.md`): QU stairs found SVM 42 of 45, fine-tuned 36 of 45.

## Place head (corridor / elevator / classroom / office / bathroom / other)

| model | val (133) | public test (148) | QU test (82) | CPU ms / photo |
|---|---|---|---|---|
| SVM (RBF, C = 1) | 0.917 | 0.858 (127) | 0.707 (58) | 23 |
| **fine-tuned** (kept; best epoch 10 of 14) | 0.910 | 0.865 (128) | 0.695 (57) | 25 |

Per class:

| class | public test SVM P / R / F1 | public test fine-tuned P / R / F1 | QU test photos | QU test SVM P / R / F1 | QU test fine-tuned P / R / F1 |
|---|---|---|---|---|---|
| corridor (31) | 0.90 / 0.87 / 0.89 | 0.88 / 0.97 / 0.92 | 26 | 0.77 / 0.88 / 0.82 | 0.74 / 0.96 / 0.83 |
| elevator (9) | 0.82 / 1.00 / 0.90 | 0.82 / 1.00 / 0.90 | **2** | 0 of 2 right | 1 of 2 right |
| classroom (26) | 0.88 / 0.81 / 0.84 | 0.85 / 0.85 / 0.85 | 38 | 1.00 / 0.74 / 0.85 | 1.00 / 0.66 / 0.79 |
| office (24) | 0.81 / 0.92 / 0.86 | 0.85 / 0.92 / 0.88 | **0** | no QU photos (said 5 times, all wrong) | no QU photos (said 8 times, all wrong) |
| bathroom (28) | 1.00 / 0.89 / 0.94 | 0.96 / 0.86 / 0.91 | 16 | 1.00 / 0.44 / 0.61 | 1.00 / **0.38** / 0.55 |
| other (30) | 0.74 / 0.77 / 0.75 | 0.81 / 0.70 / 0.75 | **0** | no QU photos (said 6 times, all wrong) | no QU photos (said 5 times, all wrong) |

Confusion matrices (SVM public, SVM QU, fine-tuned public, fine-tuned QU): ![place confusion](place_confusion.png)

- **No QU test photos for office and other** (no permission for offices; no "other" places photographed), and
  only **2 for elevator** (one lobby, elevA), so the QU place number says nothing about those three classes.
  The QU place test covers corridor, classroom and bathroom only.
- Per place (fine-tuned): bathA 6 of 16 (8 called corridor, 2 elevator), classB 2 of 10 (4 other, 4 office),
  classF 6 of 9, classC 8 of 8, classD 9 of 11, corridors 25 of 26 (corrB 6 of 7).
- **The QU bathroom looks like a corridor to the model**: a washroom with long counters and rows of cubicle
  doors, while the public bathroom photos are mostly homes and hotels. Classrooms with modern furniture go to
  office / other.
- Public test, same photos as data round 2: SVM 0.858 (unchanged), fine-tuned 0.865 (round 2: 0.838).

## The 10 worst QU mistakes (`results/qu_mistakes.jpg`)

The kept models' wrong answers on QU test photos, most confident first (all from the fine-tuned models,
confidence 0.99 to 1.00): 3 stairs "down" called "none" (stairA, stairJ), 5 bathA photos called corridor or
elevator, 2 classB photos called other / office. Full list: `results/qu_mistakes.csv`.

![worst QU mistakes](qu_mistakes.jpg)

The models are very sure even when wrong, so the "3 of the last 5" rule in the live app does not filter these
mistakes out: a wrong answer that is stable is spoken.

## Please check (open points)

1. **The kept stairs model stopped at epoch 1.** Its val accuracy was 91 of 92 at epoch 1 and again at epoch 5;
   the early-stopping rule only takes a *better* val accuracy, so the epoch-1 weights were kept (train accuracy
   0.80 then, 0.97 at epoch 5, val loss lower at epoch 5: 0.065 against 0.083). The val split (92 public photos,
   no QU) is almost full marks, so it cannot tell these epochs apart. This is the agreed procedure (the
   cross-validation measured the same procedure: its folds stopped at epochs 6, 4, 8, 1, 1), but a tie rule
   "same val accuracy -> lower val loss" would keep a better-trained model. It needs a retrain of the stairs head
   (21, 22, 23: about 25 minutes). Not done without your OK.
2. **QU down -> "none"** (8 of 23 with the kept model, 3 with the SVM) is the most dangerous mistake for a blind
   user. On the QU test the SVM is not worse than the fine-tuned model (0.882 against 0.874, stairs found 42
   against 36 of 45), but the choice is made by cross-validation, not by the test set, and 23 down photos from
   5 staircases are few. A choice score that counts "down -> none" as worse than "down -> up" would follow
   this better.
3. The public / QU gap: stairs 0.91 -> 0.87, place 0.87 -> 0.70. QU place is the number for the demo, and it
   only covers corridor, classroom and bathroom.

## Training details

| | stairs | place |
|---|---|---|
| train / val photos (QU in train) | 941 / 92 (114) | 1 242 / 133 (48) |
| class weights | up 0.80, down 2.05, none 0.79 | corridor 0.75, elevator 2.80, classroom 0.91, office 1.06, bathroom 0.93, other 0.84 |
| SVM: best on val | RBF, C = 1 (0.935; linear best 0.913) | RBF, C = 1 (0.917; linear best 0.857) |
| fine-tuning: epochs run / best | 5 / 1 (early stop) | 14 / 10 (early stop) |
| time per epoch / total | 25 to 26 s / 2.1 min | 31 to 34 s / 7.5 min |
| 5-fold cross-validation | 13.5 min | 18.1 min |
| ONNX copy | max difference to PyTorch 4.8e-6, same class | 3.8e-6, same class |

Curves: ![stairs curves](stairs_curves.png) ![place curves](place_curves.png)

The data-round-2 models and manifests are kept for comparisons in `models/round2/` and `data/processed/round2/`
(the first-run ones in `models/first_run/`, `data/processed/first_run/`).

## Earlier runs (full reports in git)

| run | stairs public test | place public test | report |
|---|---|---|---|
| first run, 2026-11-03 | fine-tuned 0.930 (kept), SVM 0.895 | SVM 0.873 (kept), fine-tuned 0.892 | `results/accuracy.md` at commit 3fbbb17 |
| data round 2, 2026-11-07 | SVM 0.922 (kept), fine-tuned 0.981 | SVM 0.858 (kept), fine-tuned 0.838 | at commit 3cf27f5 (with the before / after table) |
| QU photos, 2026-11-11 | fine-tuned 0.912 (kept), SVM 0.941 | fine-tuned 0.865 (kept), SVM 0.858 | this file |

In the first two runs the model was kept by val accuracy alone; since this run by 5-fold cross-validation.
