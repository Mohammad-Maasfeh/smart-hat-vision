# Step 3: accuracy of the two heads

Date: 2026-11-03. Trained and tested on the **CPU** (Smart App Control blocks CUDA, see docs/gpu_options.md).
Data: `data/processed/<head>_manifest.csv` (step 2). Settings: `config/train.yaml`.
Scripts: `20_train_svm.py`, `21_finetune.py`, `22_evaluate.py` (numbers in `results/<head>_metrics.json`).

- **SVM baseline**: frozen ImageNet ResNet-18 -> 512 features -> scaling -> SVM with `class_weight="balanced"`.
  Kernel (linear / RBF) and C (0.01 to 100) chosen on the **val** split only.
- **Fine-tuned ResNet-18**: new last layer; only `layer4` and `fc` learn (8.4 M of 11.2 M weights), the rest
  frozen. Augmentation on train only (random resized crop, mirror, rotation up to 10 degrees, brightness /
  contrast, slight blur), class weights in the loss, AdamW (lr 0.0003), batch 32, early stopping on val
  accuracy (patience 4). Epoch 1 was timed first: about 30 s, so 15 epochs = about 8 min per head (limit 60).
- **Which model we keep**: the better **val** accuracy; on a tie the simpler SVM. The test sets were not
  used to choose anything.
- **QU test**: no QU photos yet, so there is no QU column with numbers. It will be added when the photos exist.
- Uncertainty: with about 90 to 100 test photos, an accuracy has a 95 % margin of about +-5 to 6 points.

## Stairs head (up / down / none)

| model | val (78) | public test (86) | QU test | CPU ms / photo | GPU |
|---|---|---|---|---|---|
| SVM (linear, C = 0.1) | 0.910 | 0.895 (77 / 86) | no photos yet | 37 to 58 | blocked |
| **fine-tuned ResNet-18** (best epoch 2 of 6, 3.0 min) | **0.936** | **0.930** (80 / 86) | no photos yet | 32 to 45 | blocked |

Per class, public test (P = precision, R = recall):

| class (test photos) | SVM P | SVM R | SVM F1 | fine-tuned P | fine-tuned R | fine-tuned F1 |
|---|---|---|---|---|---|---|
| up (35) | 0.91 | 0.89 | 0.90 | 0.89 | 0.94 | 0.92 |
| down (16) | 0.70 | 0.88 | 0.78 | 0.93 | 0.81 | 0.87 |
| none (35) | 1.00 | 0.91 | 0.95 | 0.97 | 0.97 | 0.97 |

Confusion matrices: ![stairs confusion](stairs_confusion.png)

**Kept: fine-tuned ResNet-18** (val 0.936 against 0.910; it is also better on the test set and on every F1).

Typical mistakes (`stairs_mistakes.jpg`): most errors are up vs down (4 of the 6 fine-tuned errors, 6 of the
9 SVM errors), and almost all are photos without a clear walker's view: close-ups of the step edges, stairs
seen from the side, or steps far below a landscape. **"down" is the weakest class** (recall 0.81): it has only
136 train photos, because 137 of its photos were mirrored or recoloured copies and were removed in step 2.
The other two: a MIT corridor whose striped floor and ceiling look like steps (none -> up), and floating
stairs seen from the side (up -> none).

## Place head (corridor / elevator / classroom / office / bathroom / other)

| model | val (92) | public test (102) | QU test | CPU ms / photo | GPU |
|---|---|---|---|---|---|
| **SVM (RBF, C = 10)** | **0.913** | 0.873 (89 / 102) | no photos yet | 41 to 50 | blocked |
| fine-tuned ResNet-18 (best epoch 3 of 7, 3.8 min) | 0.913 | 0.892 (91 / 102) | no photos yet | 34 to 43 | blocked |

Per class, public test:

| class (test photos) | SVM P | SVM R | SVM F1 | fine-tuned P | fine-tuned R | fine-tuned F1 |
|---|---|---|---|---|---|---|
| corridor (25) | 0.89 | 0.96 | 0.92 | 0.93 | 1.00 | 0.96 |
| elevator (10) | 1.00 | **0.60** | 0.75 | 1.00 | 0.90 | 0.95 |
| classroom (11) | 1.00 | 0.82 | 0.90 | 0.91 | 0.91 | 0.91 |
| office (11) | 0.91 | 0.91 | 0.91 | **0.59** | 0.91 | 0.71 |
| bathroom (20) | 0.94 | 0.85 | 0.90 | 1.00 | 0.80 | 0.89 |
| other (25) | 0.74 | 0.92 | 0.82 | 0.95 | 0.84 | 0.89 |

Confusion matrices: ![place confusion](place_confusion.png)

**Kept: SVM**, by the rule fixed before testing: both have val accuracy 0.913, so the simpler model wins.
Honest note: the fine-tuned model is 2 photos better on the test set (0.892 against 0.873), which is well
inside the +-6 point margin, so the two are not really different. Each has its own weak spot: the SVM misses
elevators (recall 0.60, 4 of 10), the fine-tuned model calls bathrooms "office" (4 of 20). For a blind user a
missed elevator matters, so this choice is worth checking again on the QU photos.

Typical mistakes (`place_mistakes.jpg`): 10 of the 13 SVM errors go into or out of the broad "other" class:
elevators with people or colourful walls become "other", lobbies and waiting rooms become "corridor". MIT
photos are mostly professional photos of nice rooms, which is not what a forehead camera in a QU building
sees; the QU test set will show how big that gap is.

## Photos that may be labelled wrong (suspects)

For every class, the 15 photos (all splits) where the fine-tuned model is most sure the label is wrong:
`stairs_suspects.jpg`, `place_suspects.jpg`, with the paths in `stairs_suspects.csv` / `place_suspects.csv`.
Looking at them, some are probably real label mistakes, for example:

- stairs `up`, rank 4 (train, p(up) = 0.21, `mendeley__..._4316492799_output`): wooden steps clearly going
  DOWN to a beach. Almost certainly a wrong label.
- stairs `down`, ranks 1 to 5 (p(down) <= 0.13): several look like stairs going UP, seen from the bottom.
  4 of these 5 are Mendeley `*_output_output.jpg` files; all 78 such files are in "down", and the model agrees
  with them less often (90 %) than with Mendeley's other down photos (98 %). Most of them look right, though.
- place `bathroom`, rank 2 (test, `mit__data_7__indoor_0187`): mostly a fridge and a microwave; the bathroom is
  only visible through a door at the back. A borderline label.
- Not every suspect is a label mistake: stairs `none` rank 1 (`mit__data_10__Main_Hallway`, a tall atrium) shows
  no stairs that I can see, so there the model is wrong, not the label.

Train photos on that list are the strongest hints: the model learned them with that label and still disagrees.
To fix: mark them in `scripts/07_review.py`, rebuild (04, 05) and train again.

## Known limitation: near-copies that phash does not catch

phash finds exact, mirrored and recoloured copies, but not **crops or burst photos** of the same staircase.
Checking the ResNet features afterwards: 5 stairs **test** photos have an almost identical train photo
(cosine similarity >= 0.95; also 1 in val). Both models get all 5 right; without them the stairs test accuracy
is 0.926 (fine-tuned) and 0.889 (SVM) instead of 0.930 / 0.895, so the effect is under 1 point. The place
test set has none. Fix for the next rebuild: also put photos with cosine >= 0.95 into the same dup_group.

## Training details

| | stairs | place |
|---|---|---|
| train / val photos | 700 / 78 | 824 / 92 |
| class weights | up 0.83, down 1.72, none 0.83 | corridor 0.68, elevator 1.70, classroom 1.51, office 1.58, bathroom 0.86, other 0.68 |
| SVM: best on val | linear, C = 0.1 (rbf best 0.910 too, linear chosen first) | RBF, C = 10 (linear best 0.870) |
| fine-tuning: epochs run / best | 6 / 2 (early stop) | 7 / 3 (early stop) |
| time | 3.0 min | 3.8 min |
| overfitting | train accuracy 0.99 by epoch 6 while val loss rises: early stopping needed | same pattern, milder |
| ONNX copy (`models/<head>_resnet18.onnx`) | max difference to PyTorch 5.7e-6 on 10 photos, same class | 5.0e-6, same class |

Curves: ![stairs curves](stairs_curves.png) ![place curves](place_curves.png)

CPU times are for one photo at a time (preprocessing + model), measured twice while another program
(Blender) was using part of the CPU, hence the ranges. Both models need one ResNet-18 pass per photo.

## Next

1. Label the 322 generic stairs photos (`06_label_stairs.py`): "down" is the weakest class.
2. Check the suspects and the near-copies, rebuild, train again.
3. QU photos with the hat camera: the QU test set is the number that matters for the demo.
