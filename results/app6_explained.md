# app6 explained: DINOv2 fine-tuned + a softmax layer

The question: the hat uses DINOv2 to turn a picture into numbers and then an **SVM** to choose the class. Why not
let the network choose the class by itself? app6 is exactly that: we gave DINOv2 a classification layer of its own
and trained it **together with DINOv2's last 2 blocks** on our photos. There is no SVM in app6.
app6 is for the comparison only; the hat keeps DINOv2 + SVM (app5). The results are in
[dinov2_finetune_comparison.md](dinov2_finetune_comparison.md).

Everything here is in [scripts/2_training/32_dinov2_finetune.py](../scripts/2_training/32_dinov2_finetune.py)
(training) and [src/models/approaches.py](../src/models/approaches.py) (how the app runs it).

## 1. DINOv2 in one paragraph

DINOv2 (ViT-S/14, by Meta) is a network of **12 blocks**. It cuts the 224 x 224 picture into 16 x 16 = 256 small
squares, turns each into 384 numbers, adds one extra "class token", and lets the 12 blocks mix all of them. After the
last block and a final normalisation, the class token is **384 numbers that describe the whole picture**. Meta
trained DINOv2 on 142 million photos **without any labels**, so DINOv2 has **no classifier**: it describes a
picture but cannot say "stairs going down". Something has to be added on top:

- the hat (app5) adds an **SVM**;
- app6 adds **our own linear layer + softmax** and also retrains the last 2 blocks.

## 2. The layer we added

At [32_dinov2_finetune.py line 136](../scripts/2_training/32_dinov2_finetune.py#L136):

```python
self.fc = torch.nn.Linear(384, n_classes)      # OUR CLASSIFIER: scores = W x + b
```

- **x** = the 384 numbers of the picture.
- **W** = a table of weights, one row per class: 3 x 384 for stairs (up, down, none), 6 x 384 for rooms.
- **b** = one number per class (the bias).
- **scores = W x + b**: one score per class. The score of class *k* is
  *W[k,1] x[1] + W[k,2] x[2] + ... + W[k,384] x[384] + b[k]*. A high score = "this picture looks like class k".

The scores can be any numbers (negative too). **Softmax** turns them into percentages that are all positive and add up
to 100 %:

> percentage of class k = e^(score k) / (e^(score 1) + e^(score 2) + ... )

The biggest score gets the biggest percentage. Softmax is in `predict` at
[line 306](../scripts/2_training/32_dinov2_finetune.py#L306) (training) and in `softmax` at
[src/models/approaches.py:57](../src/models/approaches.py#L57), used for app6 at
[line 138](../src/models/approaches.py#L138) (the app). The layer starts with random weights; training finds W and b.

## 3. What was trained and what stayed frozen, and why

`class Top` at [line 127](../scripts/2_training/32_dinov2_finetune.py#L127):

| part of the network | weights | during training |
|---|---|---|
| picture -> squares, position numbers, blocks 1 to 10 | 18,505,344 (84 %) | **frozen** (never change) |
| blocks 11 and 12 + the final normalisation | 3,551,232 (16 %) | **learn** (start from Meta's weights) |
| our new layer W and b | 1,155 (stairs) / 2,310 (rooms) | **learn** (start from random numbers) |

So 3,552,387 weights learn for stairs and 3,553,542 for rooms (`learning_weights` in
`results/<head>_dinov2_finetune.json`); the script checks after training that blocks 11-12 really changed.

Why not train everything?

- **We have few photos:** about 940 stairs and 1240 room photos for training. 22 million weights trained on so few
  photos would learn the training photos by heart (overfitting) and forget what DINOv2 learned from 142 million.
- **The first blocks are already general:** early blocks find edges, corners and textures, which are the same in
  every photo. The last blocks put these together into "what the picture is about", and that is the part worth
  adapting to stairs and rooms.
- **Time:** we train on the laptop's CPU. Blocks 1 to 10 are frozen, so for an unchanged photo their output is
  computed once and saved (`tokens_of`, line 169). Only the augmented copies (`how_we_balanced.md`) go through
  blocks 1 to 10 again during training.

## 4. How it learns

`fit` at [line 310](../scripts/2_training/32_dinov2_finetune.py#L310). Training takes a **batch** of 32 pictures at a
time:

1. **The answer:** the pictures go through blocks 11-12 and our layer: scores, then softmax percentages.
2. **The error (loss):** cross-entropy, `loss_fn = torch.nn.CrossEntropyLoss()` at
   [line 325](../scripts/2_training/32_dinov2_finetune.py#L325). For one picture it is
   *-log(the percentage given to the right class)*: 88.4 % on the right class gives a loss of 0.12; 11.6 % gives
   2.16. The more sure and right the network is, the smaller the loss. No class weights: every class already has
   the same number of pictures in every epoch.
3. **The blame:** `loss.backward()` at [line 336](../scripts/2_training/32_dinov2_finetune.py#L336) works out, for
   every one of the 3.55 million learning weights, how much the loss would grow if that weight grew a little (the
   gradient, computed backwards from our layer through blocks 12 and 11).
4. **The update:** `opt.step()` at [line 337](../scripts/2_training/32_dinov2_finetune.py#L337) moves every weight a
   small step against its blame, so the loss gets smaller. The size of the step is the **learning rate** (AdamW,
   line 322). Two learning rates:
   - blocks 11-12: **1e-5 or 3e-5** (0.00001 or 0.00003), small steps, because they already know a lot;
   - our new layer: **1e-3** (0.001), bigger steps, because it starts from nothing.
5. One **epoch** = every picture of the balanced training set once (stairs: 1191 pictures, 38 batches). After each
   epoch the network is tested on the **validation photos** (never trained on, never augmented). **Early stopping:**
   the best epoch so far (highest validation accuracy; a tie: lower validation loss) is kept, and training stops after
   4 epochs without a better one (at most 15 epochs).

The **learning curve** of the final stairs model (from `results/stairs_dinov2_finetune.json`, every epoch is there):

| epoch | train loss | val loss | val accuracy |
|---|---|---|---|
| 1 | 0.208 | 0.079 | 95.7 % |
| 3 | 0.024 | 0.056 | 97.8 % |
| 6 | 0.021 | 0.052 | 98.9 % |
| **10 (kept)** | 0.007 | **0.038** | **98.9 %** |
| 14 (stopped) | 0.008 | 0.075 | 98.9 % |

The train loss falls almost to 0 (the network gets the training pictures right), the validation loss stops falling
after epoch 10, so epoch 10 was kept.

**The settings** (the learning rate of the blocks, and whether our QU photos count once or 3 times) were chosen by
5-fold cross-validation on the training photos only, with the same folds and the same rule as the hat's model
(`scripts/2_training/14_choose_model.py`). Chosen: **stairs** 1e-5, QU photos once; **rooms** 3e-5, QU photos 3 times.
The test photos were used once, at the end.

## 5. Classifying a new picture, step by step

1. **Picture:** a camera frame (1280 x 720).
2. **Resize:** shrunk to 224 x 224 and the colours scaled the way DINOv2 expects (`backbone.to_input`, the same as
   the hat).
3. **DINOv2:** blocks 1 to 10 (Meta's), then blocks 11 and 12 (retrained by us) and the final normalisation.
4. **384 numbers:** the class token, the description of the picture.
5. **W x + b:** our layer gives one score per class.
6. **Scores -> softmax -> percentages.**
7. **The answer the hat says:** the app averages the percentages over a short time (stairs 0.6 s, rooms 2 s, so one
   blurred frame alone cannot make it speak) and says the class with the highest average: "stairs going up",
   "stairs going down", or the room's name. Stairs "none" and room "other" are never said. These rules are the same
   for every approach (`src/app/decide.py`).

In the app steps 2 to 6 run as one ONNX file per head (`models/stairs_dinov2_finetuned.onnx`,
`models/place_dinov2_finetuned.onnx`), loaded by `dinov2_fine_tuned` at
[src/models/approaches.py:130](../src/models/approaches.py#L130).

## 6. A real example: one QU test photo

The photo `qu__down__stairA_001_94a6c7.jpg`: a staircase going down, taken with the hat camera at QU, a **test**
photo (never seen in training). The stairs model:

- **The 384 numbers x:** 1.240, 0.972, 1.269, -2.030, 4.460, ... (384 numbers).
- **W** is 3 x 384, **b** = 0.018 (up), 0.004 (down), -0.025 (none).
- **Scores W x + b:**

| class | score | e^score | percentage = e^score / 73.917 |
|---|---|---|---|
| up | -6.872 | 0.001 | 0.0014 % |
| **down** | **4.180** | **65.366** | **88.4 %** |
| none | 2.146 | 8.551 | 11.6 % |
| sum | | 73.917 | 100 % |

- **The answer:** "down" has the highest percentage, so the hat says **"stairs going down"**.

The app's own code (`src/models/approaches.py` with the ONNX file) gives the same percentages for this photo
(largest difference 0.000001), and the same answers as the training script on every test photo.

## 7. How app6 differs from app5 (the hat)

| | app5: DINOv2 + SVM (the hat) | app6: DINOv2 fine-tuned + softmax |
|---|---|---|
| DINOv2 | used as it is, nothing changed | blocks 11-12 retrained on our photos |
| what chooses the class | an SVM on the 384 numbers | our linear layer W x + b, trained together with blocks 11-12 |
| percentages | softmax of the SVM's scores, added after training only so the app can average them (`src/models/heads.py:107-110`) | softmax is part of the training: the loss is computed on it |
| networks per frame | **one** DINOv2 pass, shared by both SVMs (stairs and rooms) | **two** networks, one per head (each head has its own blocks 11-12) |
| balancing the classes | class weights (`class_weight="balanced"`) | every class filled with augmented copies, no weights |
| QU photos counted | once (both heads) | stairs once, rooms 3 times |
| training | the SVM settings search: under a second (0.4 s stairs, 0.9 s rooms) on saved DINOv2 numbers | 105 min (stairs) and 158 min (rooms) to choose the settings, then 14 and 15 min for the final model (CPU) |
| QU test: stairs / going down found / down called "up" / rooms | 97.5 % / 21 of 23 / 0 / 91.5 % | 97.5 % / 20 of 23 / 1 / 95.1 % |

How these were measured and the speed of each: [dinov2_finetune_comparison.md](dinov2_finetune_comparison.md).
How the classes were balanced: [how_we_balanced.md](how_we_balanced.md).
