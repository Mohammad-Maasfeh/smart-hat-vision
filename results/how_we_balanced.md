# How we balanced the classes (2026-12-05)

Our classes do not have the same number of photos: there are far fewer photos of stairs going **down** than of
stairs going up, and far fewer photos of an **elevator** than of a corridor. A model trained on such data can learn
to ignore the small class and still look good. The two models compared here fix this in two different ways:

- **the hat (DINOv2 + SVM, app5)** keeps the photos as they are and gives a small class a **bigger weight**;
- **app6 (DINOv2 fine-tuned + softmax)** gives every class the **same number of pictures** in every epoch, filling
  the small classes with **augmented copies** (new random versions of their own photos). No class weights.

Only **training** photos are used for either kind of balancing. The validation photos (the validation fold during
cross-validation) and the test photos are never weighted, repeated or augmented.

## 1. How many photos each class has, before and after

The final training of each model: the train split (the val split is kept apart for early stopping, the test split
for the one test). "QU x3" = each of our own hat-camera photos counted 3 times; the QU weight was chosen by
cross-validation on the training photos (`results/<head>_choice.json` for the hat, `results/<head>_dinov2_finetune.json`
for app6).

### Stairs (941 train photos)

| class | photos | the hat: weight per photo | the hat: photos x weight | app6 before balancing (QU x1) | app6 after balancing, every epoch | of them augmented |
|---|---|---|---|---|---|---|
| up | 391 | 0.802 | 313.7 | 391 | 397 | 6 |
| down | 153 | 2.050 | 313.7 | 153 | 397 | 244 |
| none | 397 | 0.790 | 313.7 | 397 | 397 | 0 |
| **all** | **941** | | **941** | **941** | **1191** | **250** |

### Rooms (1242 train photos; 48 of them are QU photos: 24 corridor, 24 classroom)

| class | photos | the hat: weight per photo | the hat: photos x weight | app6 before balancing (QU x3) | app6 after balancing, every epoch | of them augmented |
|---|---|---|---|---|---|---|
| corridor | 275 | 0.753 | 207.0 | 323 | 323 | 0 |
| elevator | 74 | 2.797 | 207.0 | 74 | 323 | 249 |
| classroom | 228 | 0.908 | 207.0 | 276 | 323 | 47 |
| office | 195 | 1.062 | 207.0 | 195 | 323 | 128 |
| bathroom | 223 | 0.928 | 207.0 | 223 | 323 | 100 |
| other | 247 | 0.838 | 207.0 | 247 | 323 | 76 |
| **all** | **1242** | | **1242** | **1338** | **1938** | **600** |

So in both models every class counts the same in the end: in the hat through the weights (photos x weight is the same
for every class), in app6 through the number of pictures.

During cross-validation (choosing the settings, section 3) the same rule was applied inside every fold: stairs 742 to
744 training photos became 942 pictures per epoch (198 to 200 augmented), or 1122 to 1194 with QU x3; rooms 990
became 1302 to 1314 (312 to 324 augmented), or 1386 to 1590 with QU x3.

## 2. The hat: DINOv2 + SVM (app5)

- **Class weights:** `SVC(kernel=kernel, C=C, class_weight="balanced")` at
  [src/models/train.py:70](../src/models/train.py#L70) (the reason is written at lines 68-69: "down" is rare and is the
  dangerous class). scikit-learn's "balanced" gives each class the weight
  *all photos / (number of classes x photos of the class)*, the same formula as `class_weights` at
  [src/models/train.py:100](../src/models/train.py#L100). Example for stairs: 941 / (3 x 153) = 2.050 for "down",
  941 / (3 x 391) = 0.802 for "up". A mistake on a "down" photo therefore costs the SVM about 2.6 times as much as a
  mistake on an "up" photo.
- **QU weight: x1 for both heads** (each QU photo counted once). The weight is read by `qu_weight(head, model)` at
  [src/models/heads.py:44](../src/models/heads.py#L44) from `results/<head>_choice.json` (chosen by
  `scripts/2_training/14_choose_model.py`) and applied at
  [scripts/2_training/15_train_svm.py:43-45](../scripts/2_training/15_train_svm.py#L43-L45) (`oversample_qu`,
  [src/models/train.py:83](../src/models/train.py#L83)). `results/stairs_svm_dinov2.json` and
  `results/place_svm_dinov2.json` both say `"qu_weight": 1`. (The ResNet-18 SVM and the fine-tuned ResNet-18 counted
  the QU stairs photos 3 times; the hat's model does not.)
- Nothing is copied or changed: the SVM sees each training photo exactly once.

## 3. app6: DINOv2 fine-tuned + softmax

All in [scripts/2_training/32_dinov2_finetune.py](../scripts/2_training/32_dinov2_finetune.py):

- **Balanced epochs:** `balanced_epoch` at
  [line 267](../scripts/2_training/32_dinov2_finetune.py#L267), called once per epoch in `fit` (line 331). The
  largest class is used as it is; every smaller class keeps all its own photos and is filled up to the size of the
  largest class with copies of its photos (a shuffled list of the class, repeated as needed, so every photo is used
  about equally often). A copy is not the same picture again: `augment` makes a **new random version** of it every
  time (section 4). The order is then shuffled.
- **No class weights:** `loss_fn = torch.nn.CrossEntropyLoss()` at
  [line 327](../scripts/2_training/32_dinov2_finetune.py#L327), without the `weight=` option.
- **QU weight:** chosen by cross-validation like the hat's, from the versions tried: **stairs x1, rooms x3**
  (`oversample` at line 359 repeats the QU training photos before balancing).
- **Training photos only:** the augmented copies are made in `Data.batch` (line 292) only for the training rows of
  the epoch. Validation accuracy and loss are computed by `predict` on the photos as they are (line 341). The test
  photos are not even loaded by the augmentation code (`small_photos`, line 189, keeps the train and val photos
  only).

## 4. The augmentation: only operations from our lectures, all mild

The settings are `AUG` at [line 81](../scripts/2_training/32_dinov2_finetune.py#L81); the code is `augment` at
[line 228](../scripts/2_training/32_dinov2_finetune.py#L228). Each copy goes through these steps in this order, each
with its own new random value. Pixels are 0-255; the picture is 224 x 224 (the size the app gives DINOv2), so blur
sizes are in those pixels.

| step | lecture | range | made with |
|---|---|---|---|
| 1. mirror left <-> right | flipping | half of the copies; **never upside down** (stairs going up would look like going down) | NumPy (columns in reverse order), line 235 |
| 2. rotation | geometric transformations | a random angle from -10 to +10 degrees (the hat tilts while walking) | **our own** `geometry.rotate` (`src/scratch/geometry.py`), line 239 |
| 3. brightness | image arithmetic, Q = P + C | C from -20 to +20 | NumPy, line 241 |
| 4. contrast | image arithmetic, Q = P x C | C from 0.85 to 1.15 | NumPy, line 243 |
| 5. colour | colour models (HSV) | hue moved by -10 to +10 degrees (of 360), saturation x 0.9 to 1.1 | **OpenCV** `cv2.cvtColor`, line 249: our `src/scratch/color.py` converts RGB to HSV but not back |
| 6. blur | convolution, blur | one third none, one third Gaussian (5 x 5 kernel, sigma 0.5 to 1.0), one third motion blur (a line of 3 or 5 pixels: horizontal, vertical or diagonal) | **our own** `filters.conv2d` and `filters.gaussian_kernel` (`src/scratch/filters.py`), lines 257-259; the motion kernel is `motion_kernel`, line 205 |
| 7. Gaussian noise | noise | standard deviation from 0 to 6 | NumPy `rng.normal`, line 263 |

Our own functions were fast enough (about 16 ms per copy in all), so OpenCV is used only for the colour step.

The figure [results/app6_augmentation.png](app6_augmentation.png) shows one QU "stairs going down" training photo
as the hat sees it, then each change alone at the strongest value a training copy can get (each labelled with its
lecture), and last one real random training copy with all the changes together.

## 5. Checks

- The augmentation path with no change gives exactly the app's own input (largest difference 0.0), and the tokens
  it gives equal the cached ones (0.0): the training sees the same pictures as the app.
- The folds are the same as 14's: the DINOv2 SVM trained again on them gives exactly 14's saved held-out
  probabilities (largest difference 0.0).
