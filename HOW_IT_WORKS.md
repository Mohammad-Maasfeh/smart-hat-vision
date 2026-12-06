# How the Smart Hat's camera part works

## Learn these first

The 10 most important Python files, in the order the app uses them on every camera frame:

1. `app.py`: starts everything (start-up checks, models, camera) and runs the three loops: camera, models, window.
2. `src/app/source.py`: gives the frames: the hat camera (it reconnects by itself), or a video / photos for testing.
3. `src/app/pipeline.py`: the work on one frame: light check, obstacles, stairs and room probabilities.
4. `src/scratch/color.py`: our own RGB -> HSV; the mean brightness V says "dark", "dim" or "bright".
5. `src/app/yolo.py`: YOLO11n (ready-made) on the frame with our own letterbox and box filtering; 15 kinds kept.
6. `src/scratch/geometry.py`: our pinhole camera model: the box centre pixel -> angle -> left / ahead / right.
7. `src/models/backbone.py`: DINOv2 (frozen, ready-made) turns the frame into 384 numbers, the same way as in training.
8. `src/models/heads.py`: our two trained SVMs: 384 numbers -> P(up, down, none) and P(corridor, ..., other).
9. `src/app/decide.py`: averages the answers over time and picks at most ONE message, only when almost certain.
10. `src/app/speech.py`: speaks the message in its own thread; "stairs going down" cuts in at once.

## What the project is

The Smart Hat is a hard hat for blind users. Its ring of 8 ultrasonic sensors and vibration motors (Arduino UNO
R4, a separate part) tells the wearer **where** something is close. This project is the **camera** part: a USB
webcam on the forehead (tilted 10 to 15 degrees down) streams to a laptop, and the laptop tells the wearer **what**
is in front of them, by voice and on the screen:

1. **stairs** in front: "stairs going up" / "stairs going down";
2. **where they are**: "corridor", "elevator", "classroom", "office", "bathroom" (any other place is not said);
3. **obstacles** straight ahead and close: "chair ahead", "person ahead", ... (15 kinds of objects).

All numbers (accuracy, speed, the dataset) are in `results/FINAL_RESULTS.md`. What the hat says, in plain words:
`docs/what_the_hat_detects.md`. Setup and starting the demo: `README.md`. These three are hidden in the folder
view, but still there (section 2).

## 1. The live pipeline, step by step

`app.py` runs **three loops at the same time**. They share one dictionary (`ui["latest"]`) guarded by one
`threading.Lock`, and a loop holds the lock only to copy in or out.

```
camera loop (thread)        keeps only the NEWEST camera frame (1280 x 720)
model loop (thread)         takes the newest frame, again and again; frames that came while it was busy are skipped
   1. light check           our from-scratch RGB -> HSV, mean V        -> "dark" / "dim" / "bright"
   2. obstacles (YOLO11n)   every 2nd frame, ONNX at 416 x 256         -> boxes; left / ahead / right from the box centre
   3. DINOv2 ViT-S/14       one pass per frame, ONNX, 224 x 224        -> 384 numbers
        stairs SVM          every frame (also in the dark)             -> P(up), P(down), P(none)
        place SVM           every frame, not in the dark               -> P(corridor), ..., P(other)
   4. decision              averages over time, rules, priorities      -> at most ONE message
   5. voice                 its own thread, never blocks the video     -> spoken message
window loop (Tkinter)       shows every camera frame with the newest boxes and answers, the side panel and switches
```

**1. Light check** (`src/scratch/color.py`, `light_level`): our own RGB -> HSV on every 8th pixel; the mean V
(brightness, 0 to 1) below 0.20 is "dark", below 0.40 "dim". In the dark the hat says "too dark" (at most once a
minute) and does not guess the room; the stairs check keeps running (stairwells are often dim).

**2. Obstacles** (`src/app/yolo.py`): YOLO11n is a ready-made detector (Ultralytics, trained on the COCO photos,
80 kinds of objects). It runs with onnxruntime, with our own short code around it: shrink the frame with grey bars
to 416 x 256, run the network, keep the confident boxes of the 15 kinds we use (`keep_classes` in
`config/app.yaml`), remove overlapping boxes (non-maximum suppression). The box centre gives the direction with our
pinhole camera model (`src/scratch/geometry.py`: pixel -> angle with the camera's 82 degree field of view; within
10 degrees = "ahead"). The bottom of the box gives the distance: the camera looks a little down, so an object
whose bottom is in the lowest tenth of the picture stands about 2.5 m away or closer. YOLO runs on every 2nd
frame to leave time for the stairs check.

**3. The two heads** (`src/models/backbone.py`, `src/models/heads.py`): DINOv2 ViT-S/14 (Meta, frozen: we never
train it) turns the whole frame, squeezed to 224 x 224, into 384 numbers. Our two SVMs (scikit-learn, trained on
our dataset) turn those 384 numbers into the probability of each class. One DINOv2 pass serves both heads, so the
place head costs about 1 ms more.

**4. Decision** (`src/app/decide.py`, settings in `config/app.yaml`): the hat speaks only when it is almost sure,
and only on a change.
- stairs: the probabilities are averaged over the last 0.6 s; "stairs going up / down" is said once when it
  appears, and again only after the stairs were gone for more than 5 s;
- room: averaged over 2 s; said when it is a new room and has been the top answer for 2 s; "other" is never said;
- obstacle: only straight ahead and close, with YOLO at least 60 % sure on average over 0.6 s; each kind at most
  once every 10 s;
- at most one message every 2 s, the most important first: stairs > obstacle > "too dark" > room;
  "stairs going down" never waits and cuts off a message being spoken (safety first);
- "stairs going up" right after "stairs going down" (the bottom of the same staircase) must hold for 1.5 s first.

**5. Voice** (`src/app/speech.py`): pyttsx3 (SAPI on Windows, espeak on Linux) in its own thread. An error is
shown ("VOICE FAILED") and the message is tried again with a fresh engine.

**The screen** (`src/app/screen.py` draws on the frame, `app.py` builds the window): the video with boxes (grey =
too unsure for the voice, orange = seen, red = straight ahead and close), the averaged answers with their %, the
warnings, a side panel, switches (voice, obstacles, stairs, place, "show ignored objects"), the list of spoken
messages, "Save frame" and "Record".

**No silent failures** (`src/app/checks.py`): at the start every library, model and the voice must load, and the
camera must be the hat camera (it can give bigger pictures than a laptop camera). Then the hat says "hat ready";
otherwise "hat not ready" (the screen says what failed) or "wrong camera". While running: "camera lost" (it keeps
reconnecting), "hat slow" (fewer than about 3.3 stairs answers per second), "VOICE FAILED" with a beep; a GPU that
fails is replaced by the CPU.

**GPU or CPU** (`src/app/onnx_models.py`): every network runs with onnxruntime. On Windows, the DirectML build can
use the NVIDIA GPU (`device: auto`, `gpu_index: 1` in `config/app.yaml`): about 30 stairs answers per second,
against about 13 on the CPU. Linux and a Raspberry Pi use the CPU. The live app needs no PyTorch.

## 2. What each file does

### The project folder: what is visible and what is hidden

**Visible:** `app.py`, `approaches/`, `HOW_IT_WORKS.md`, `src/`, `scripts/`, `tests/` and `data/` (the whole
dataset). Everything is started from VS Code: open `app.py` (the hat) or `approaches/appN.py` (an approach) and
press **Run**.

**Hidden, but still there and used** (the Windows hidden attribute, and `files.exclude` in `.vscode/settings.json`
for VS Code): `.venv/` (Python and the packages), `models/`, `config/`, `results/`, `docs/`, `README.md`,
`requirements.txt`, `.gitignore`, `.vscode/` and the `__pycache__` folders. To see
them: in File Explorer, View -> Show -> Hidden items; in VS Code, delete their lines in `.vscode/settings.json`.

| file | what it does |
|---|---|
| `app.py` | the live app: the three loops, the window, the start-up checks (section 1). Open it and press Run: the hat with the hat camera, no options needed; `USE_VIDEO = True` at its top plays the test video `data/demo/demo_walk.mp4` instead (the backup for the demo) |
| `approaches/app1.py` ... `app6.py` | the six approaches we compared, one file each, in the SAME app (`app.py --method app1` ... `app6`): classic stair detector, ResNet-18 + SVM, fine-tuned ResNet-18, Version C, DINOv2 + SVM (the hat's model), DINOv2 fine-tuned + softmax (comparison only). Open one in VS Code and press Run (see "The six approaches" below) |
| `approaches/recordings/` | each approach on the test video, and all six side by side (videos, not in git: they show our QU photos) |
| `requirements.txt` (hidden) | the Python packages, pinned to the versions that run on our laptop |
| `README.md` (hidden) | setup on Windows and Linux, starting the demo, common problems |

### `approaches/`: the six approaches

    approaches/
      README.md          one line per approach: its name, its main file, how to run it
      app1.py            classic stair detector (lecture code only, no learning, no rooms)
      app2.py            ResNet-18 + SVM
      app3.py            fine-tuned ResNet-18
      app4.py            Version C (hand-made features + SVM, no deep learning)
      app5.py            DINOv2 + SVM (the hat's model: the same answers as app.py)
      app6.py            DINOv2 fine-tuned + softmax layer (comparison only)
      recordings/        app1_classic.mp4 ... app6_dinov2_finetuned.mp4, all_six_side_by_side.mp4 (not in git)

**How to run one:** open `approaches/appN.py` in VS Code and press **Run**. No options are needed, and it works
from any folder and with any Python that VS Code picks (it starts itself again with the project's `.venv`). The top
of each file has one switch:

    USE_VIDEO = False   # False = the hat camera, True = the demo video data/demo/demo_walk.mp4

With `False` the camera is always the hat camera (`camera_index` in `config/app.yaml`). Before any camera is opened
the file asks Windows whether the hat camera (a Thronmax) is plugged in (`hat_camera_plugged_in` in
`src/app/checks.py`); if it is not, it stops with a message, so the laptop's own camera is never used by mistake.
Every approach changes only the stairs and rooms model (`src/models/approaches.py`); YOLO, the light check, the
decision rules and the window are the same, so the comparison is fair. The numbers: `results/FINAL_RESULTS.md`
(app1 to app5) and `results/dinov2_finetune_comparison.md` (app6).

**app6 in short** (explained for students in `results/app6_explained.md`). The hat's DINOv2, but its last 2 blocks
are trained again on our photos together with a new layer of our own (scores = W x + b, then softmax gives the
percentages), instead of the SVM. Kept for the comparison only: as good as the hat on the QU stairs (97.5 %),
better on the QU rooms (95.1 % against 91.5 %), but it found one staircase going down fewer, once called one "up",
and needs two networks per frame.

- **Main file:** `scripts/2_training/32_dinov2_finetune.py` (training: `--head stairs`, `--head place`, then `--compare`). In the app:
  `dinov2_fine_tuned` in `src/models/approaches.py` (line 130) loads `models/stairs_dinov2_finetuned.onnx` and
  `models/place_dinov2_finetuned.onnx`; `softmax` (line 57) turns the scores into percentages (used at line 138).
- **The important code** (lines of `scripts/2_training/32_dinov2_finetune.py`):

| line | code | what it does |
|---|---|---|
| 129 | `class Top` | what learns: DINOv2's blocks 11 and 12, the final norm, and our new layer |
| 138 | `self.fc = torch.nn.Linear(384, n_classes)` | our new layer: one score per class |
| 171 | `tokens_of` | blocks 1 to 10 are frozen, so their output is computed once per photo and saved |
| 228 | `augment` | a new random copy of a photo: mirror, turn, light, contrast, colour, blur, noise (lecture operations) |
| 267 | `balanced_epoch` | every epoch every class gets the same number of pictures (small classes filled with copies) |
| 312 | `fit` | the training: cross-entropy loss (327), `loss.backward()` (338), AdamW's `opt.step()` (339), early stopping |
| 359 | `oversample` | counts the QU training photos 1 or 3 times |

- **Its settings:**

| setting | value | where | chosen by |
|---|---|---|---|
| frozen blocks | 10 of 12 (`FROZEN = 10`) | `scripts/2_training/32_dinov2_finetune.py` line 74 | hand |
| learning rate of blocks 11-12 | 1e-5 (stairs), 3e-5 (rooms), from `LRS = [1e-5, 3e-5]` | line 75 | 5-fold cross-validation |
| learning rate of our new layer | 1e-3 (`HEAD_LR`) | line 76 | hand |
| QU photos counted | once (stairs), 3 times (rooms), from `QU_WEIGHTS = [1, 3]` | line 77 | 5-fold cross-validation |
| augmentation | mirror 50 %, turn up to 10 degrees, light +-20, contrast x0.85-1.15, hue +-10 degrees, saturation x0.9-1.1, blur, noise sigma 0-6 (`AUG`) | line 81 | hand (mild) |
| batch, epochs, early stopping | 32 pictures, at most 15 epochs, stop after 4 without a better val score | `config/train.yaml` lines 11-13 | the same as the fine-tuned ResNet-18 |

### `src/`: the shared code

| file | what it does |
|---|---|
| `src/app/camera.py` | opens the webcam the same way everywhere (DirectShow on Windows, MJPG for 30 FPS at 1280 x 720) |
| `src/app/source.py` | the frames of the app: the camera (reconnects by itself), a video, or a folder of photos, in real time |
| `src/app/pipeline.py` | loads the models; one frame -> light, obstacles, stairs and place probabilities |
| `src/app/yolo.py` | YOLO11n with onnxruntime: our letterbox, box decoding and non-maximum suppression |
| `src/app/onnx_models.py` | opens a network on the CPU or the GPU (DirectML), with the CPU as the fallback |
| `src/app/decide.py` | the decision: averages, certainty, priorities, "hat slow" |
| `src/app/speech.py` | the voice thread (non-blocking, retries, urgent messages) |
| `src/app/screen.py` | draws the boxes, answers and warnings on the frame |
| `src/app/checks.py` | the start-up checks (libraries, voice, camera) and clear error messages |
| `src/app/config.py` | reads the YAML settings from `config/` |
| `src/models/approaches.py` | the one place where the approach is chosen (`--method`): loads the saved models of app1 to app6; without `--method` the hat's own model |
| `src/models/backbone.py` | DINOv2 ViT-S/14: the same preprocessing for training and live; frame -> 384 numbers |
| `src/models/heads.py` | which model each head uses (from cross-validation) and the two SVM heads of the app |
| `src/models/features.py` | ResNet-18 (ImageNet): features and the fine-tuned model, for the comparison of the models |
| `src/models/train.py` | the training code shared by the cross-validation and the real training (SVM, fine-tuning) |
| `src/models/version_c.py` | Version C: our hand-made features (HOG, line features, HSV histograms), no deep learning |
| `src/models/lighting.py` | the lighting test: a photo at another light level, like a low-light camera (not used by the app) |
| `src/dataset.py` | where the photos come from, how a photo is opened and cleaned, the label and review CSV files |
| `src/scratch/*.py` | our from-scratch lecture functions in plain NumPy (section 3) |

### `scripts/`: four folders, numbered in the order they are run

The number is the run order over all four folders; inside a folder the scripts are in that order too.

**`scripts/1_data/`**: the dataset

| script | what it does | output |
|---|---|---|
| `01_mit_full.py` | downloads MIT Indoor 67 (2.6 GB) and checks every image | `data/raw/mit_indoor67/` |
| `02_places365.py` | downloads the Places365 validation set (small) and checks it | `data/raw/places365/` |
| `04_capture_qu.py` | takes QU photos with the hat camera (a photo every few seconds) | `data/qu_photos/` |
| `05_frames_from_video.py` | QU photos from the team's hat-camera videos (no frame with a person) | `data/qu_photos/` |
| `06_label_stairs.py` | label stair photos without a direction by hand: u / d / n | `data/raw/stairs_manual_labels.csv` |
| `07_build_dataset.py` | clean every photo, find copies and near-copies, apply the reviews, caps per class | `data/processed/<head>/<class>/` |
| `08_make_splits.py` | train / val / test, grouped (copies, series, QU places never in two splits) | `data/processed/<head>_manifest.csv` |
| `09_review.py` | click wrong photos away, class by class | `data/processed/rejected.csv`, `reviewed.csv` |
| `10_team_review.py` | zips for the team review on other laptops, and reading them back | `..\SmartHat_extras\photo_packages\review\`, `rejected.csv` |
| `11_dataset_report.py` | counts, class weights, the leak check below the near-copy rule | `results/dataset_report.md` |
| `12_dataset_grids.py` | sample photos per class for the report (photos with a person skipped) | `results/dataset_*.jpg` |
| `28_lighting_copies.py` | copies of the training photos at 6 other light levels (for the candidate v1.2) | `data/processed/lighting_train/` |

**`scripts/2_training/`**: the models

| script | what it does | output |
|---|---|---|
| `13_export_models.py` | YOLO11n, DINOv2 (and ResNet-18 for a speed comparison) as ONNX | `models/*.onnx` |
| `14_choose_model.py` | 5-fold cross-validation on train + val: QU weight, model, speak thresholds | `results/<head>_choice.json` |
| `15_train_svm.py` | trains the SVM heads (DINOv2 = the app's model; ResNet-18 for comparison) | `models/<head>_svm_dinov2.joblib` |
| `16_finetune.py` | fine-tunes ResNet-18 (the model until 2026-11-16, for comparison; long on the CPU) | `models/<head>_resnet18.pt` |
| `21_version_c.py` | Version C (no deep learning, our hand-made features), chosen, trained and tested like the others | `results/<head>_version_c.json` |
| `29_lighting_train.py` | the candidate v1.2: the DINOv2 SVMs trained with the lighting copies (not kept) | `models/v1.2_candidate_not_kept/` |
| `32_dinov2_finetune.py` | app6: DINOv2's last 2 blocks + our new softmax layer, trained together (comparison only) | `models/<head>_dinov2_finetuned.onnx`, `results/<head>_dinov2_finetune.json` |

**`scripts/3_evaluation/`**: the numbers and figures of the report

| script | what it does | output |
|---|---|---|
| `17_evaluate.py` | the three models on the test photos: accuracy, confusion matrices, what the voice says | `results/<head>_metrics.json`, `_confusion.png` |
| `18_qu_mistakes.py` | the worst mistakes on our QU test photos (failure cases) | `results/qu_mistakes.jpg` |
| `19_eval_stair_lines.py` | the classic stair-line detector (from scratch, no learning) against the trained models | `results/stair_lines.json` |
| `22_version_c_figure.py` | one photo through Version C's features | `results/version_c_features.png` |
| `23_overfitting.py` | train / CV / test, learning curves, shuffled labels, leak check | `results/overfitting.json` |
| `24_overfitting_figure.py` | the "no overfitting" figure | `results/overfitting_proof.png` |
| `30_lighting_test.py` | the test photos at 7 light levels: accuracy, stairs going down, the "too dark" check | `results/lighting_<version>.json` |
| `31_lighting_figure.py` | the lighting figure and table | `results/lighting_test.png`, `results/lighting.md` |

**`scripts/4_demo_and_tools/`**: the laptop, the camera and the demo

| script | what it does | output |
|---|---|---|
| `00_setup_check.py` | checks a laptop: packages, configs, YOLO, camera, voice, datasets, disk | `results/setup_check.md` (not in git) |
| `03_camera_test.py` | which camera index opens, the real picture size, the FPS; saves one frame | `results/camera_test.jpg` |
| `20_scratch_demo.py` | one photo through our lecture functions, as a 2 x 4 grid | `results/scratch_demo.jpg` |
| `25_camera_fps.py` | what the hat camera really gives (FPS, exposure) | `results/camera_fps_<label>.json` |
| `26_demo_video.py` | the demo video: 12 test photos (stairs and rooms), 4 s each; `--public`: the version in the GitHub Release (only photos we may share, no person) | `data/demo/demo_walk.mp4` (not in git); `--public`: `data/demo/public/` |
| `27_measure_speed.py` | the app's speed and reaction time on the demo video | `results/speed_<device>_<power>.json` |
| `download_assets.py` | downloads the models, the demo video and the dataset from the GitHub Release "assets" (README.md) | `models/`, `data/demo/`, `data/processed/`, `data/qu_photos/` |

### Other folders

| folder | what is in it |
|---|---|
| `tests/` | `test_scratch.py`: every from-scratch function against OpenCV / scikit-image (25 checks); `test_app.py`: the app's own code (9 checks: YOLO, speed, voice, "hat slow", start-up, camera, heads, GPU, ignored objects) |
| `config/` | `app.yaml` (the live app: camera, models, decision rules, screen), `data.yaml` (sources, caps, split), `train.yaml` (training, cross-validation, Version C), `qu_split.yaml` (each QU place: train or test) |
| `results/` | `FINAL_RESULTS.md` (every number of the report) and the files it uses; the details: `accuracy.md` (the models), `live_test.md` (speed, walks, camera), `from_scratch.md` (lecture functions) |
| `docs/` | `datasets.md` (where every photo comes from), `what_the_hat_detects.md`, `gpu_options.md`, the proposal |
| `data/` | the dataset (section 4); not in git, except the human label files (the photos we may share: `download_assets.py --dataset`) |
| `models/` | the downloaded and trained models (not in git: `scripts/4_demo_and_tools/download_assets.py`, copy the folder from a team laptop, or make it with scripts 13 to 16) |
| `..\SmartHat_extras\photo_packages\` | next to the project folder, not in it: the team-review zips and the returned ones, and `qu_photos_ready.zip` (photos, never in git) |

## 3. The lecture topics in our code

Every function below is our own plain NumPy code in `src/scratch/`, and `tests/test_scratch.py` checks it against
OpenCV or scikit-image (or known answers): 25 of 25 checks pass (`results/from_scratch.md`).

| lecture topic | our function (file) | where it is used |
|---|---|---|
| image types, image formation | `to_gray` (color.py); `pixel_to_angle`, `angle_to_zone` (geometry.py) | live: left / ahead / right of every obstacle |
| colour models | `rgb_to_hsv`, `light_level` (color.py); `hsv_histograms` (histograms.py) | live: the light check; Version C: colour histograms |
| image arithmetic + rotation | `normalize_brightness`, `rotate` (geometry.py) | tested only (training uses torchvision's rotation) |
| convolution filters | `conv2d`, `gaussian_blur`, `sobel` (filters.py); `hog` (hog.py) | the classic stair detector; Version C: HOG from our Sobel |
| noise | `median_filter` (filters.py) | tested only |
| binary images | `otsu_threshold` (binary.py) | the classic stair detector |
| morphology | `erode`, `dilate`, `opening`, `closing` (binary.py) | the classic stair detector (opening with a horizontal line) |
| Hough transform | `hough_lines` (hough.py); `main_lines`, `line_features` (line_features.py) | the classic stair detector (`stair_lines.py`); Version C: line features |

The **classic stair-line detector** (`src/scratch/stair_lines.py`) chains them: gray -> Gaussian blur -> Sobel ->
Otsu -> opening with a horizontal line -> Hough -> "stairs" when there are several roughly parallel, evenly spaced
lines. It is the baseline the trained models are compared with (55 % right on stairs / no stairs, against 98.6 %
for DINOv2 + SVM). **Version C** (`src/models/version_c.py`, the instructor's idea) uses only our hand-made features
and an SVM: 79.6 % on stairs, 65.6 % on rooms (`results/FINAL_RESULTS.md`, section 2).

## 4. The dataset: where it is and how it was labelled

**Where it is** (on the team's laptops; the photos are never in git; the photos we may share are in the GitHub Release: `download_assets.py --dataset`, README.md):

| what | where |
|---|---|
| the cleaned photos the models learn from | `data/processed/stairs/<up, down, none>/`, `data/processed/place/<class>/` (1 254 + 1 605 photos) |
| every photo with its label, source, place and split | `data/processed/<head>_manifest.csv` (train / val / test, and "final" for QU places kept for the end) |
| our own QU photos (hat camera, Qatar University) | `data/qu_photos/<head>/<class>/<place>_<nnn>.jpg` (370 photos), `qu_photos_map.csv` |
| which QU place is train or test | `config/qu_split.yaml` |
| the human work (in git) | `data/raw/stairs_manual_labels.csv`, `data/processed/rejected.csv`, `reviewed.csv`, `suspect_review.csv` |
| the public downloads, as received | `data/raw/` (MIT Indoor 67 and Places365 are on D:, reached through the junctions `data/raw/mit_indoor67` and `data/raw/places365`: never delete those recursively, see `data/raw/README.md`) |
| a backup of all of the above (not the downloads) | `..\SmartHat_dataset.zip`, next to the project folder |
| the team-review packages | `..\SmartHat_extras\photo_packages\`, next to the project folder |

Sources (`docs/datasets.md` has the URLs, licences and dates): MIT Indoor 67 and Places365 (rooms, "no stairs"),
the Mendeley Staircase Dataset and Roboflow "Stairs" (stairs up / down), and our QU photos of 11 staircases and
15 rooms.

**How it was labelled:**
1. **The datasets' own labels** where they exist (MIT and Places365 categories, Mendeley and Roboflow up / down).
2. **AI-suggested, human-checked**: 577 stair photos had no direction. Claude (Anthropic's AI assistant) suggested
   up / down / not usable (`decided_by = claude_suggested` in `stairs_manual_labels.csv`); a suggestion counts only
   after a person confirmed it (`human_confirmed`), and photos can also be labelled by hand with
   `06_label_stairs.py` (`human_labelled`).
3. **The team review** (2026-11-07, `10_team_review.py`): the team looked at every one of the 2 985 photos in the
   class folders and removed 483 wrong or doubtful ones (with their copies). Since then only photos a person
   checked are used (`only_checked_photos` in `config/data.yaml`); new public photos go through `09_review.py`.
4. **Cleaning** (`07_build_dataset.py`): broken files and tiny photos dropped; copies and near-copies (same
   picture cropped, recoloured or mirrored: same file stem, picture hash within 4 bits, or ResNet-18 features with
   cosine >= 0.95) form one group, one copy is kept, and a group with two different labels is dropped completely;
   at most 450 photos per stairs class and 350 per room class.
5. **Splits** (`08_make_splits.py`): public photos 90 % train / 10 % test (and 10 % of train for validation),
   stratified, seed 42. Copies, the Mendeley WhatsApp series (shots of one staircase) and every QU place always
   stay in one split, so no photo of the test set has a twin in training. The QU photos are split **by place**.
6. **Privacy**: no recognisable faces (photos with people are skipped in every figure), bathrooms only empty and
   with permission, QU photos never on GitHub.

The classes stay unbalanced, so every training uses class weights. Choices (model, settings, thresholds) are made
by 5-fold cross-validation on train + val, **never on the test set**.

## 5. How to retrain

Everything runs on the CPU (PyTorch's CUDA build is blocked by Windows Smart App Control, `docs/gpu_options.md`).
Run from the project folder with the project's Python (`.venv\Scripts\python` on Windows, `.venv/bin/python` on
Linux). The models are not in git: `scripts/4_demo_and_tools/download_assets.py` downloads them (README.md), or
copy the `models/` folder from a team laptop (at least `yolo11n.pt`, the ready
YOLO11n weights, also on Ultralytics' GitHub releases page).

**Only the app's two heads, on the current dataset** (a few minutes; DINOv2 features of all photos about 5 min):

    python scripts/2_training/13_export_models.py                     (once: YOLO11n, DINOv2, ResNet-18 as ONNX)
    python scripts/2_training/14_choose_model.py --head stairs --reuse-finetuned
    python scripts/2_training/14_choose_model.py --head place --reuse-finetuned
    python scripts/2_training/15_train_svm.py --head stairs
    python scripts/2_training/15_train_svm.py --head place
    python scripts/3_evaluation/17_evaluate.py --head stairs          (and --head place: the test numbers)
    python tests/test_app.py                                          (every row must say PASS)

`14_choose_model.py` prints the speak thresholds of the kept model: put them into `speak_min_prob` in
`config/app.yaml` (now all 0 = the top class is said). `--reuse-finetuned` scores the saved fine-tuned ResNet-18
versions again instead of training them for hours; it works only when the train + val photos did not change.

**After new photos or a new review** (the whole chain; every `--head stairs` line also with `--head place`):

    python scripts/1_data/07_build_dataset.py
    python scripts/1_data/08_make_splits.py
    python scripts/1_data/11_dataset_report.py                        (counts, leak check)
    python scripts/2_training/14_choose_model.py --head stairs        (no --reuse-finetuned: the photos changed; hours)
    python scripts/2_training/15_train_svm.py --head stairs
    python scripts/2_training/16_finetune.py --head stairs            (only for the comparison of the models)
    python scripts/3_evaluation/17_evaluate.py --head stairs
    python scripts/3_evaluation/18_qu_mistakes.py
    python scripts/3_evaluation/19_eval_stair_lines.py
    python scripts/2_training/21_version_c.py --head stairs
    python scripts/3_evaluation/23_overfitting.py
    python scripts/3_evaluation/24_overfitting_figure.py

New QU photos: put the place into `config/qu_split.yaml` first (train or test; a place is never in both). Every
script prints what it did; most of them write their numbers into `results/`, which `results/FINAL_RESULTS.md`
collects (its section 10 says which file each number comes from).

## 6. Script numbers before v1.0

The scripts were renumbered in the order they are run at the v1.0 cleanup (2026-11-20), and since v1.1 they are in
the four folders of section 2 (the numbers did not change). The older notes and commits use the old numbers:

| old | new | old | new | old | new |
|---|---|---|---|---|---|
| 00_mit_full | 01_mit_full | 07_review | 09_review | 25_qu_mistakes | 18_qu_mistakes |
| 00_places365 | 02_places365 | 08_team_review | 10_team_review | 30_eval_stair_lines | 19_eval_stair_lines |
| 01_camera_test | 03_camera_test | 09_dataset_report | 11_dataset_report | 31_scratch_demo | 20_scratch_demo |
| 10_capture_qu | 04_capture_qu | 29_dataset_grids | 12_dataset_grids | 26_version_c | 21_version_c |
| 11_frames_from_video | 05_frames_from_video | 19_export_models | 13_export_models | 32_version_c_figure | 22_version_c_figure |
| 06_label_stairs | 06_label_stairs | 22_choose_model | 14_choose_model | 27_overfitting | 23_overfitting |
| 04_build_dataset | 07_build_dataset | 20_train_svm | 15_train_svm | 28_overfitting_figure | 24_overfitting_figure |
| 05_make_splits | 08_make_splits | 21_finetune | 16_finetune | 12_camera_fps | 25_camera_fps |
| 00_setup_check | 00_setup_check | 23_evaluate | 17_evaluate | 33_demo_video, 34_measure_speed | 26_demo_video, 27_measure_speed |

Removed at v1.0 (still in git history before the tag): `00_check_datasets.py` (the first check before the
downloads), `02_yolo_live.py` (the first YOLO demo, replaced by `app.py`), `03_resnet_speed.py` (the first speed
test), `24_compare_first_run.py` (the first-run comparison) and `scripts/bench/` (the investigation of 2026-11-16).
