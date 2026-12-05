# DINOv2 fine-tuned + softmax (app6) against our other models (2026-12-05)

**Why this test:** the hat uses DINOv2 to describe a picture and an SVM to choose the class. We were asked why we do
not let the network classify by itself. app6 does that: DINOv2's last 2 blocks are retrained together with a new
softmax layer of our own, with no SVM (explained for students in [app6_explained.md](app6_explained.md)).

**Result: the hat keeps DINOv2 + SVM.** app6 is as good on stairs (97.5 %) and better on rooms (95.1 % against
91.5 %), but it found one staircase going down fewer, once called stairs going down "up" (the hat never does), is
slower (about 1.3 times per frame on the GPU, because each head needs its own network), and took hours to train
instead of under a second. The app itself was not changed; app6 is a separate starter for the comparison
(`approaches/app6.py`).

## For the doctor: three sentences

1. We tested it: we let DINOv2 classify by itself by retraining its last 2 blocks together with a new softmax layer
   of our own (app6), chose its settings on the training photos only, with the same folds and the same rule as our
   other models, and tested it once on our own QU photos.
2. It matches our DINOv2 + SVM on stairs (97.5 % both) and is better on rooms (95.1 % against 91.5 %, 3 more photos
   right out of 82), but it found one staircase going down fewer (20 against 21 of 23), once said "up" for stairs
   going down, which the SVM never did, and it is about 1.3 times slower per frame because each head needs its own
   network.
3. So we keep DINOv2 + SVM in the hat: with about 1,000 training photos per head, DINOv2's ready-made description of
   a picture is already so good that a simple SVM does as well as the retrained network on the stairs, which matter
   most for safety, trains in under a second instead of hours, and needs only one network for both heads.

## 1. The table

QU test = our own hat-camera photos from places no model saw in training: 119 stairs photos (23 of them going down)
and 82 room photos. Every number is on these photos except the gap's training side and the times.

| model (approach) | QU stairs | going down found (of 23) | going down called "up" | QU rooms | gap: training - QU test, points (stairs / rooms) | training time on this laptop (stairs / rooms) | time per frame on the GPU (model alone) |
|---|---|---|---|---|---|---|---|
| ResNet-18 + SVM (app2) | 86.6 % | 8 | 12 | 70.7 % | 13.0 / 27.5 | 1.0 / 1.4 s (SVM search) | 18 ms (11 ms) |
| fine-tuned ResNet-18 (app3) | 85.7 % | 6 | 14 | 69.5 % | 14.1 / 30.3 | 6.3 / 8.7 min | 18 ms (11 ms) |
| Version C (app4) | 79.8 % | 11 | 10 | 68.3 % | 20.2 / 31.7 | 7.6 / 3.1 s (SVM search) | 68 ms (45 ms) |
| **DINOv2 + SVM (the hat, app5)** | **97.5 %** | **21** | **0** | 91.5 % | **2.0** / 7.7 | 0.4 / 0.9 s (SVM search) | **21 ms (14 ms)**; 18 ms (12 ms) in the run that timed all five |
| DINOv2 fine-tuned + softmax (app6) | **97.5 %** | 20 | 1 | **95.1 %** | 2.5 / **4.8** | 14 / 15 min, plus 105 / 158 min to choose the settings | 24 ms (17 ms) |

- **QU stairs:** up, down and none all right. **Going down found:** the photos of stairs going down that the model
  called "down". **Called "up":** stairs going down called "up", the most dangerous mistake.
- **Gap:** accuracy on the model's own training photos minus accuracy on the QU test photos, in points (as in
  `results/overfitting.json`); a big gap means the model learned its training photos by heart and works less well on
  new places. Computed before rounding, so it can differ by 0.1 from the rounded numbers.
- **Training time:** the final training of each model on this laptop's CPU. For the SVMs it is the search over the
  SVM settings on picture features saved beforehand (computing those features once is not counted). For app6 the
  5-fold cross-validation that chose its settings is shown separately; the other models' choice of settings (script
  14) is not counted.
- **Time per frame:** one camera frame (1280 x 720) through the app's own pipeline (`process()` in
  `src/app/pipeline.py`: the light check + YOLO + the approach's stairs and rooms model), on the GPU the hat uses
  (NVIDIA RTX 3050 Ti through DirectML); in brackets the stairs and rooms model alone. The hat's speed is 21 ms
  per frame (14 ms for the model alone), measured by `tests/test_app.py` and by the app on the demo video. To
  compare the rows, all five were also timed together in one run (`--compare`, the GPU free: the median of the
  same 60 test photos after 5 warm-up frames); in that run the hat took 18 ms (12 ms), so app6 took about 1.3
  times as long per frame (1.4 times for the model alone) and the two ResNet-18 models about the same as the hat.
  Times vary by a few ms from run to run. Version C has no network: only YOLO uses the GPU. All of them are fast
  enough for the camera's 30 frames per second on the GPU (app6 gave 28 to 30 answers per second on the demo
  video). On the CPU alone, per frame (model alone): ResNet-18 + SVM 35 ms (18), fine-tuned ResNet-18 43 ms (25),
  Version C 63 ms (45), the hat 76 ms (56), app6 114 ms (96): app6 about 1.5 times the hat.

The public test photos (from the internet datasets) tell the same story: app6 99.0 % stairs and 93.9 % rooms, the
hat 98.0 % and 93.9 %.

## 2. What app6 is and how it was trained

- **Network:** DINOv2 ViT-S/14 (the hat's network). Blocks 1 to 10 frozen; blocks 11-12, the final normalisation and
  our new layer (scores = W x + b, then softmax) learn: 3.55 million of DINOv2's 22 million weights.
- **Balancing the classes:** every epoch every class gets the same number of pictures; the smaller classes are filled
  with new random augmented copies of their own photos (mirror, rotation up to 10 degrees, brightness, contrast, a
  small colour change, blur, noise: only lecture operations, all mild). No class weights. Details and counts:
  [how_we_balanced.md](how_we_balanced.md); figure: [app6_augmentation.png](app6_augmentation.png).
- **Learning:** cross-entropy loss, AdamW, learning rate 1e-5 or 3e-5 for the 2 blocks and 1e-3 for our new layer,
  batches of 32, at most 15 epochs with early stopping (patience 4) on the validation photos. The learning curve
  (train loss and val loss per epoch) of every training is saved in `results/<head>_dinov2_finetune.json`.
- **Choosing the settings (training photos only):** 5-fold cross-validation with the **same folds as script 14**
  (checked: the DINOv2 SVM trained again on them gives exactly 14's saved results). Tried: learning rate 1e-5 and 3e-5
  with the QU photos counted once, then the better one with the QU photos counted 3 times. Kept by 14's rule: the
  best on the QU photos held out in the cross-validation (stairs: the "down" photos the voice would say "down", then
  down recall, then accuracy; rooms: macro F1); a tie keeps the earlier version.

| head | version | held out: all photos | held out: QU photos | minutes |
|---|---|---|---|---|
| stairs | **lr 1e-5, QU x1 (kept)** | 97.2 % (154 photos going down said "down") | 100 % (32 of 32 going down said "down") | 35 |
| stairs | lr 3e-5, QU x1 | 96.9 % (145) | 100 % (32 of 32) | 30 |
| stairs | lr 1e-5, QU x3 | 97.1 % (149) | 100 % (32 of 32) | 40 |
| rooms | lr 1e-5, QU x1 | 95.1 % (macro F1 0.947) | 75.0 % (macro F1 0.847) | 61 |
| rooms | lr 3e-5, QU x1 | 93.4 % (0.930) | 79.2 % (0.868) | 37 |
| rooms | **lr 3e-5, QU x3 (kept)** | 94.6 % (0.940) | 81.3 % (0.893) | 60 |

  On stairs the three versions tied on the QU photos, so the first was kept.
- **The final model:** the kept settings trained once more on the train split, early stopping on the val split
  (stairs: best epoch 10 of 14 run; rooms: best epoch 5 of 9 run). Then **one** test on the test photos.
- **Checks:** blocks 11-12 really changed (largest weight change 0.001 stairs, 0.002 rooms); the ONNX file the app
  uses gives the same scores as PyTorch (largest difference 0.00003); the app's own code
  (`src/models/approaches.py`) gives exactly the script's answers on every test photo.
- **Script:** [scripts/2_training/32_dinov2_finetune.py](../scripts/2_training/32_dinov2_finetune.py)
  (`--head stairs`, `--head place`, then `--compare`). Results: `results/stairs_dinov2_finetune.json`,
  `results/place_dinov2_finetune.json`, `results/dinov2_finetune_comparison.json`. Models (not in git):
  `models/stairs_dinov2_finetuned.onnx`, `models/place_dinov2_finetuned.onnx`. Total time: 4 hours 55 minutes on
  the CPU (PyTorch cannot use the GPU on this laptop).

## 3. Where app6 goes wrong on the QU test photos

- **Stairs, 3 of 119 wrong (the hat: also 3):** app6 got 3 of the 23 photos going down wrong: 1 called "up", 2
  called "none"; up (22 photos) and none (74) all right. The hat got 2 going down wrong (both called "none") and
  called 1 staircase going up "down".
- **Rooms, 4 of 82 wrong (the hat: 7):** app6 called 1 of the 2 elevator photos "corridor" and got 3 of the 16
  bathroom photos wrong (2 "corridor", 1 "elevator"); corridor (26) and classroom (38) all right. The hat called both
  elevator photos "corridor" and got 5 bathroom photos wrong (2 "corridor", 3 "elevator").
