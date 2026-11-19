# Smart Hat for the blind: Computer Vision part

Read this file first in every session. It is the project's context and rules. The step-by-step plan is in PLAN.md.

## What we are building
A hard hat for blind users. The hardware part already exists: 8 ultrasonic sensors around the hat
drive 8 vibration motors (Arduino UNO R4). That tells the user WHERE an obstacle is.

This folder is the Computer Vision part: one USB webcam on the forehead (tilted 10 to 15 degrees
down) connected to a laptop. The laptop runs the vision code LIVE on the camera stream and tells the
user WHAT is in front of them, by voice and as text on the screen.

Team: 5 students, Qatar University, Computer Vision course. Live demo in weeks 14 to 15.
Final language: **Python** (approved by the course instructor).

## Features (final)
1. **Obstacles**: ready Ultralytics YOLO11n (COCO), filtered to objects useful to a walker,
   with position from the box centre: "chair ahead", "person front-left".
2. **Stairs head** (our trained SVM on frozen DINOv2 features): `up`, `down`, `none`.
3. **Where am I head** (our trained SVM on the same DINOv2 features): `corridor`, `elevator`, `classroom`,
   `office`, `bathroom`, `other`.

## Architecture
```
three loops at the same time (app.py, 2026-11-17): a camera thread keeps only the NEWEST frame; a model thread
works on the newest frame again and again (frames that come while it is busy are skipped); the Tk window shows
every camera frame with the newest answers. They share one dict guarded by one threading.Lock.
webcam frame (1280x720)
  -> our pre-processing (from-scratch lecture functions, NumPy)
  -> YOLO11n (ready, COCO, filtered; ONNX 416 x 256)  every yolo_every-th frame -> obstacles + left/ahead/right
  -> DINOv2 ViT-S/14 (frozen, ONNX) -> 384 features   one pass per frame for both heads
        -> stairs SVM (up / down / none)              every frame
        -> place SVM  (corridor / ... / other)        every frame (not in the dark)
  -> decision (src/app/decide.py, config/app.yaml): the voice speaks ONLY when almost certain: probabilities
     averaged over a time window (stairs 0.6 s, place 2 s) must reach the class's speak_min_prob; only on a
     change (stairs again only after > 5 s away, a place when new and certain for 2 s, never "other");
     obstacles only ahead and close with YOLO confidence >= 0.6, once per type per 10 s; at most one message
     per 2 s, stairs > obstacle > place ("stairs going down" skips the 2 s gap); "up" right after "down" is
     held back, "down" never
  -> voice (non-blocking) + text overlay in the GUI (every answer with its %, also when the voice is quiet)
```
Heads (since 2026-11-17, v4): an SVM per head on the frozen features of DINOv2 ViT-S/14 (kept), compared with
an SVM on frozen ResNet-18 features, the fine-tuned ResNet-18 (the model until v3) and, for stairs, the classic
stair-line detector (results/accuracy.md: classic vs ResNet vs DINOv2). Chosen by 5-fold cross-validation on
train + val (22_choose_model.py), never by the test set: per model the best version on the held-out QU photos (QU
photos counted 1 or 3 times; stairs fine-tuning options from config/train.yaml, one change at a time, then the
better ones together; --reuse-finetuned scores the saved fine-tuned versions again instead of retraining them),
then the best model on all held-out photos. Stairs ranked by the real down photos the voice says "down", then down
recall, then accuracy (since 2026-11-15); place by macro F1. Speak thresholds from the same
cross-validation: per class the smallest probability at which a spoken message is right on >= 90 % of the
held-out photos, >= 85 % for stairs down (since 2026-11-17; results/<head>_choice.json -> speak_min_prob in
config/app.yaml; with DINOv2 all are 0 = the top class is said). Stairs messages are only
"stairs going up" / "stairs going down" (no "stairs ahead, careful" since 2026-11-15).
DINOv2 runs as ONNX with the same preprocessing for training and live (src/models/backbone.py, made by
scripts/19_export_models.py); the live app needs no PyTorch.
Version C (2026-11-19, the instructor's idea, NOT used by the app): no deep learning, our own hand-made features
(HOG from our Sobel, line features from our Hough, HSV histograms; whole picture + top / middle / bottom thirds,
src/models/version_c.py) + an SVM per head, chosen with 22's folds and rules (scripts/26_version_c.py). Overfitting
checks for Version C and DINOv2 (train / CV / test, learning curves, shuffled labels, leak check):
scripts/27_overfitting.py. Results: results/accuracy.md.

## Course requirements (still apply with Python)
- At least one **from-scratch algorithm**, and use of the **lecture topics** (table below).
- **Hardware integration**: the USB webcam live (optionally the ultrasonic distances from the UNO).
- **Own data** with a provenance table and privacy rules (docs/datasets.md).
- A simple **GUI**, a **live demo**, a report with numbers (accuracy, confusion matrices, FPS),
  failure-case analysis.
- **Oral exam: every student must be able to change the code live**, so code stays simple.

| Lecture topic | Where it lives (from scratch, NumPy) |
|---|---|
| Image types, image formation | frame handling; pixel x -> angle -> left / ahead / right |
| Colour models | RGB -> HSV by hand; light level from V ("dark room"); HSV colour histograms (Version C) |
| Image arithmetic + rotation | brightness normalisation; rotated copies for augmentation |
| Convolution filters | own 2-D convolution, Gaussian blur, Sobel edges; HOG from our Sobel (Version C) |
| Noise | own median filter |
| Binary images | own Otsu threshold |
| Morphology | own erosion / dilation / opening / closing |
| Hough transform | own line voting -> classic stair-line detector (baseline vs. trained head); line features (Version C) |

## Code rules
- Simple student-level Python. A short comment on every block saying what and why. Functions, not
  classes, unless really needed. No features nobody asked for.
- From-scratch functions in `src/scratch/` use plain NumPy; next to each, a test that compares it
  with the OpenCV / scikit-image result.
- All settings (camera index, resolution, thresholds, intervals) live in `config/app.yaml`, not in code.
- **Runs on Windows AND Linux** (a Raspberry Pi 5 may replace the laptop later): no Windows-only
  libraries in the live app; text-to-speech via pyttsx3 (SAPI on Windows, espeak on Linux); camera
  opened by index from config; every network of the live app runs as ONNX with onnxruntime (fine-tuned
  networks also saved as PyTorch state_dict), the SVMs as joblib files.
- Models allowed: Ultralytics YOLO11n, torchvision ResNet-18, DINOv2 ViT-S/14 (Meta, Apache-2.0, frozen
  feature extractor; added 2026-11-17, the team tells the instructor), scikit-learn. Ultralytics is
  AGPL-3.0 (fine for a university project; say so in the report).

## Hardware
- Laptop: Lenovo Legion 5 15ACH6, AMD Ryzen 7 5800H (8 cores), 16 GB RAM,
  NVIDIA GeForce RTX 3050 Ti Laptop GPU 4 GB, Windows 11. Code picks CUDA if available, else CPU.
  Keep batch size about 32 at 224x224. Train with the laptop plugged in.
- **GPU decision (2026-11-03): we train on the CPU for now; Smart App Control stays on.**
  Windows Smart App Control blocks PyTorch's CUDA DLL (WinError 4551), so `.venv` has the CPU build of
  torch (`torch.cuda.is_available()` is False). Step 3 follows the training rule in docs/gpu_options.md
  (this overrides "Run on the GPU" in prompts/03_train_heads.md). How to switch to the GPU later:
  docs/gpu_options.md.
- **Live app on the GPU (2026-11-17), optional**: onnxruntime-directml on Windows (works with Smart App
  Control on), `device: auto / cpu / gpu` and `gpu_index` (1 = NVIDIA) in config/app.yaml, automatic fallback
  to the CPU. The CPU path stays the default everywhere else (Linux, Pi). No CUDA, TensorRT or GStreamer.
- Camera: a generic USB (UVC) webcam (Ikon IK-WC002 or Philips SPL6406BM, decided at purchase),
  1280x720 for BOTH the training photos and the live app. Index set in config/app.yaml.
- Later option: Raspberry Pi 5 runs the trained models (CPU only); training always on the laptop.

## Folder layout
```
CLAUDE.md  PLAN.md  README.md
prompts/             one prompt per step (01 ... 06)
config/              data.yaml, qu_split.yaml, app.yaml
docs/                proposal, datasets.md (provenance)
src/                 shared code: src/scratch/ (lecture functions), src/models/, src/app/
scripts/             numbered runnable scripts (01_..., 10_capture_qu.py, 11_frames_from_video.py, ...)
models/              downloaded + trained weights (git-ignored)
data/raw/            downloads exactly as received (git-ignored)
                     MIT lives on D:, reached through the junction data/raw/mit_indoor67
                     (mit_dir in config/data.yaml; never delete that folder recursively, see data/raw/README.md)
                     Places365 (val, 256 px) the same way: junction data/raw/places365 (places365_dir)
data/processed/      cleaned images + CSV manifests (git-ignored)
data/qu_photos/<head>/<class>/<place>_<nnn>.jpg   our QU photos
data/qu_videos/<place>_<class>.mp4                 the team's hat-camera videos (11 -> frames; git-ignored)
results/             benchmark, dataset report, accuracy, confusion matrices, sample grids
```

## Data rules
- Public datasets: listed in docs/datasets.md with URL, licence and date downloaded. Keep it updated.
- Public split: **90 % train / 10 % test**, stratified, seed 42. Inside train, **10 % becomes
  validation** for choosing settings. Never tune on the test set.
- QU photos: **Split BY PLACE, never by photo**: a staircase or room is entirely train or entirely test
  (config/qu_split.yaml). Rooms: a small part goes to training, most to the QU test set. Staircases: about
  half are in train ON PURPOSE (decided 2026-11-11): "down" is the weak class and the model must learn the
  hat's view of stairs. The QU test set has been looked at (v1 before the fixes, v2 after, v3). New places
  from the team's videos (11_frames_from_video.py): of the new places of a class every 3rd goes to the split
  **final** (about 1/3), the rest to train; "final" is the final test that nobody looks at, shows or scores
  before the end (05 accepts it, 22 / 23 / 25 / 30 / 09 leave it out).
- Walking tests: app.py --frames-dir saves 1 frame per second (never one with a person) OUTSIDE the project
  (the scratchpad), never in git.
- Always report two numbers separately: public test and QU test, each with a confusion matrix.
- Remove corrupt files and near-duplicates (perceptual hash); no near-duplicate pair across train/test.
  Duplicate groups (`dup_group`), across all sources of a head: same Mendeley/Roboflow stem before
  "_output", or phash distance <= 4 (also mirrored copies), or ResNet-18 feature cosine >= 0.95
  (near-copies: crops, burst photos). One copy per group is kept; a group never spans two splits.
  Mendeley WhatsApp series (IMG-<date>-WA...: shots of the same staircase) and QU places are kept together
  the same way, in the splits and in the cross-validation folds (split_group in src/dataset.py).
  Copies with different labels (up vs down): all dropped. A photo rejected in 07_review.py or the team
  review (08_team_review.py) takes its whole group with it.
- Caps per head (config/data.yaml): stairs 450 per class ("none" = size of the larger of up/down),
  place 350 per class. Classes stay unbalanced, so training ALWAYS uses class weights (step 3).
- Human work lives in git: data/raw/stairs_manual_labels.csv (06_label_stairs.py),
  data/processed/rejected.csv + reviewed.csv (07_review.py, 08_team_review.py) and
  data/processed/suspect_review.csv. AI-assisted labelling, human-verified: Claude's suggestions are
  `claude_suggested` in the `decided_by` column and count only after a human confirmed them (team review
  of every class folder, 2026-11-07). Since then only photos a human checked are used
  (`only_checked_photos` in config/data.yaml); new public photos must go through 07_review.py first.
- Privacy: no recognisable faces (avoid people or blur them); bathrooms only empty and with permission.
