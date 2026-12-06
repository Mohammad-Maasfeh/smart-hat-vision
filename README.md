# Smart Hat: the camera part (computer vision, Python)

A hard hat for blind users. A USB webcam on the forehead streams to a laptop, and the laptop says what is in front
of the wearer, by voice and on the screen:

- **stairs**: "stairs going up", "stairs going down"
- **where you are**: "corridor", "elevator", "classroom", "office", "bathroom" (other places are not said)
- **obstacles** straight ahead and close: "chair ahead", "person ahead" (YOLO11n)

The voice speaks only when it is almost sure, only when something changes, and "stairs going down" comes first.
The hat's ring of 8 ultrasonic sensors and vibration motors (Arduino UNO R4, a separate part) tells the wearer
*where* something is close; this repository is the camera part, which tells *what* it is.

Qatar University, Computer Vision course, team of 5.

- How it works, file by file, the dataset and how to retrain: [HOW_IT_WORKS.md](HOW_IT_WORKS.md)
- Every number of the report (accuracy, speed, overfitting, dataset): [results/FINAL_RESULTS.md](results/FINAL_RESULTS.md)
- What the hat says, in plain words: [docs/what_the_hat_detects.md](docs/what_the_hat_detects.md)

## Results

The kept model is **DINOv2 + SVM**: the frozen DINOv2 ViT-S/14 network turns a camera picture into 384 numbers, and
our own SVM per question (stairs, rooms) decides. Test photos were never used for training or for choosing settings.
"QU" = our own hat-camera photos of Qatar University, from places that are not in the training photos at all.

| | public test photos | QU test photos (new places) | all test photos |
|---|---|---|---|
| **stairs** (up / down / none) | 98.0 % (102 photos) | 97.5 % (119) | **97.7 %** (221) |
| **rooms** (6 classes) | 93.9 % (148) | 91.5 % (82) | **93.0 %** (230) |

A spoken "stairs going down" was right 36 of 39 times, and no staircase going down was ever called "up".
Speed: **21 ms per frame (14 ms for the model alone)** on the laptop's GPU (NVIDIA RTX 3050 Ti through DirectML),
so the hat answers for every frame of the 30 FPS camera; on the CPU about 13 answers per second, which is enough
(the hat needs at least 3.3). Details: [results/FINAL_RESULTS.md](results/FINAL_RESULTS.md).

**The six approaches we compared**, on the QU test photos (119 stairs photos, 23 of them going down, and 82 room
photos; [results/dinov2_finetune_comparison.md](results/dinov2_finetune_comparison.md)):

| file | approach | QU stairs | going down found (of 23) | QU rooms | GPU time per frame (model alone) |
|---|---|---|---|---|---|
| `approaches/app1.py` | classic stair detector: our own lecture functions (Sobel, Otsu, morphology, Hough), no learning | 52.9 % (only "stairs" / "no stairs") | 10 as "stairs" (no direction) | no rooms | 18 ms on the CPU (stairs only) |
| `approaches/app2.py` | ResNet-18 features + SVM | 86.6 % | 8 | 70.7 % | 18 ms (11 ms) |
| `approaches/app3.py` | fine-tuned ResNet-18 | 85.7 % | 6 | 69.5 % | 18 ms (11 ms) |
| `approaches/app4.py` | Version C: hand-made features (HOG, line features, HSV histograms) + SVM, no deep learning | 79.8 % | 11 | 68.3 % | 68 ms (45 ms) |
| `approaches/app5.py` | **DINOv2 + SVM (the hat's model, the same as `app.py`)** | **97.5 %** | **21** | 91.5 % | **21 ms (14 ms)** |
| `approaches/app6.py` | DINOv2 fine-tuned + softmax layer | 97.5 % | 20 | 95.1 % | 24 ms (17 ms) |

## Install (once)

You need **Python 3.12** (we use 3.12.10). In the project folder:

**Windows** (PowerShell):

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python scripts\4_demo_and_tools\download_assets.py

**Linux / Raspberry Pi** (terminal):

    sudo apt install python3-venv python3-tk espeak-ng alsa-utils
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python scripts/4_demo_and_tools/download_assets.py

`download_assets.py` downloads the trained models (637 MB) and the demo video (11 MB) from this repository's
GitHub Release [`assets`](https://github.com/Mohammad-Maasfeh/smart-hat-vision/releases/tag/assets) and unzips
them into `models/` and `data/demo/` (they are too big for git). `--dataset` also downloads the dataset (354 MB,
only needed to train or evaluate again), `--all` also the older training rounds. It checks every file
(size and SHA-256) and never overwrites a file that is already there.

One `requirements.txt` serves both systems: Windows gets `onnxruntime-directml` (CPU, and optionally the GPU),
Linux the normal `onnxruntime` (CPU). PyTorch is the CPU build (only the training scripts use it).

## Run

Open the project folder in VS Code, open **`app.py`** and press **Run**. No options are needed: it starts the hat
with the hat camera and the voice (with any Python VS Code picks, it starts itself again with the project's
`.venv`). The window opens after a few seconds and the hat says **"hat ready"**. Close the window to stop.

**Without the hat camera:** set `USE_VIDEO = True` at the top of `app.py` and press Run: the same app on a 48 s
demo video (stairs going up and down, rooms) instead of the camera. Set it back to `False` for the camera.

**The six approaches:** open `approaches/app1.py` ... `app6.py` and press Run, the same way (each has its own
`USE_VIDEO` switch; [approaches/README.md](approaches/README.md)).

In the window: the picture with boxes and every answer with its %, a side panel, the list of spoken messages and
switches (voice, obstacles, stairs, place, and "show ignored objects": the other objects YOLO sees, never spoken).
From a terminal, with the project's Python (`.venv\Scripts\python` on Windows, `.venv/bin/python` on Linux):
`python app.py` (the camera), `python app.py --video <file>`, `python app.py --images <folder>`; all options:
`python app.py -h`. An option given in a terminal wins over `USE_VIDEO`.

The demo video you download is a public version: 12 test photos we may share (9 of our QU photos and 3 stair
photos from the CC BY 4.0 sets below, 4 s each), no person in any of them. On our laptop the hat says "hat ready",
then: corridor, stairs going up, classroom, stairs going down, corridor, stairs going up, stairs going down,
classroom, corridor, stairs going down. The photos were picked by a fixed "random" order, not by whether the model
gets them right, so the video also shows mistakes: the elevator photo is called "corridor", the bathroom photo is
taken for a corridor (nothing new is said), and the last staircase going up is taken for one going down (nothing
new is said; the safe mistake). Our own demo video also uses MIT Indoor 67 photos, which may not be shared, so it
is not published.

## The camera

**Camera mode needs our hat camera, a Thronmax Stream Go Pro**, or two changes for another camera:

1. `camera_index` in [config/app.yaml](config/app.yaml): the camera's number (0 on our laptop = the hat camera).
   `python scripts/4_demo_and_tools/03_camera_test.py` lists the cameras that open and shows a preview.
2. The camera's name in [src/app/checks.py](src/app/checks.py): `def hat_camera_plugged_in(name="Thronmax")`.
   On Windows, before any camera is opened, the app asks Windows whether a camera with this name is plugged in; if
   not, it stops with **"hat not ready"** (so the laptop's own camera is never used by mistake). Put (part of) your
   camera's name there, as Device Manager shows it under "Cameras".

The app asks the camera for 1280 x 720 at 30 FPS (MJPG). At the start it also checks that the camera can give
1920 x 1080 (`hat_camera_size` in `config/app.yaml`), as the hat camera can and a laptop's own camera usually
cannot; if not, it says **"wrong camera"** and goes on. If the cable comes loose while running, the hat says
**"camera lost"** once and reconnects by itself.

## Folder map

    app.py                      the hat: open it, press Run (USE_VIDEO = True: the demo video)
    approaches/                 app1.py ... app6.py: the six approaches (the same app with another model)
    src/app/                    the live app: camera, checks, pipeline, decisions, voice, window
    src/models/                 the models: DINOv2 backbone, SVM heads, ResNet-18, Version C, lighting
    src/scratch/                our from-scratch lecture functions (NumPy): filters, Sobel, Otsu, Hough, ...
    src/dataset.py              the dataset: manifests, splits, file names
    config/                     settings: app.yaml (camera, GPU, voice, thresholds), data.yaml, train.yaml, qu_split.yaml
    scripts/1_data/             01-12, 28: download, label, build and check the dataset
    scripts/2_training/         13-16, 21, 29, 32: export the networks, train and choose the models
    scripts/3_evaluation/       17-19, 22-24, 30, 31: accuracy, mistakes, overfitting, lighting
    scripts/4_demo_and_tools/   00 setup check, 03 camera test, 26 demo video, 27 speed test, download_assets.py
    tests/                      test_scratch.py, test_app.py
    results/                    every number and figure of the report (start with FINAL_RESULTS.md)
    docs/                       the datasets, GPU options, what the hat detects
    models/                     the trained models (download_assets.py)
    data/raw/                   the public datasets, as downloaded (data/raw/README.md)
    data/processed/             our dataset: photos resized to 640 px, manifests, features (download_assets.py --dataset)
    data/qu_photos/             our own hat-camera photos of Qatar University (download_assets.py --dataset)
    data/demo/                  the demo video (download_assets.py)
    HOW_IT_WORKS.md             how everything works, file by file

In VS Code, `.vscode/settings.json` hides some folders from the file tree (`files.exclude`) so that the demo shows
only what matters; they are still there.

## Dataset: sources and licences

| photos | from | licence | in the dataset zip? |
|---|---|---|---|
| our QU photos | taken by the team at Qatar University with the hat camera, November 2026 | ours | yes, except the 18 photos in which a person can be seen ([data/qu_photos/not_shared.csv](data/qu_photos/not_shared.csv)) |
| Staircase Dataset (stairs) | Gaikwad, Gohokar, Kute (2023), Mendeley Data, V2, https://doi.org/10.17632/7m97gp4yz9.2 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | yes |
| "Stairs" by katti (stairs) | Roboflow Universe, v1, https://universe.roboflow.com/katti/stairs-5yily | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | yes |
| MIT Indoor 67 (rooms, no stairs) | Quattoni and Torralba, "Recognizing Indoor Scenes", CVPR 2009, http://web.mit.edu/torralba/www/indoor.html | no licence: "for research purposes only" | **no**: download with `scripts/1_data/01_mit_full.py` |
| Places365 (rooms) | Zhou et al., "Places: A 10 Million Image Database for Scene Recognition", TPAMI 2017, http://places2.csail.mit.edu/ | terms of use: "You will NOT distribute the above images" | **no**: download with `scripts/1_data/02_places365.py` |

Changes we made to the CC BY 4.0 photos: a subset was selected, the Roboflow photos without a direction were
labelled up / down by hand, all were resized so the long side is 640 px, saved again as JPEG and renamed; the
lighting copies are darker and brighter versions. Some photos in these two sets may come from other web sources (the Mendeley
page lists Open Images, Google Images and the MICA stair dataset; a few photos show a stock-photo watermark); their
copyright stays with their owners. If you own one and want it
removed, please open an issue. The manifests (`data/processed/*_manifest.csv`, in the dataset zip) list every photo
we used, also the MIT Indoor 67 and Places365 ones. The datasets in detail: [docs/datasets.md](docs/datasets.md).

## Models and their licences

| model | licence |
|---|---|
| YOLO11n (Ultralytics, COCO): the obstacles | AGPL-3.0, https://ultralytics.com/license |
| DINOv2 ViT-S/14 (Meta): the hat's backbone, and fine-tuned in app6 | Apache-2.0 |
| ResNet-18 (torchvision, ImageNet weights): app2, app3 | BSD-3-Clause |
| our SVMs and fine-tuned heads | trained by the team on the dataset above |

`models/THIRD_PARTY_LICENSES.md` (in the models zip) says which file comes from which network.

## Tests

`python tests/test_scratch.py` checks our from-scratch lecture functions against OpenCV / scikit-image (25 checks).
`python tests/test_app.py` checks the app (YOLO, speed, voice, start-up, heads, CPU against GPU, ...); its checks on
photos need the test photos of the dataset, also the MIT Indoor 67 and Places365 ones, so on a new copy they work
only after those downloads (HOW_IT_WORKS.md, section 4). `python scripts/4_demo_and_tools/00_setup_check.py`
checks a new laptop more widely (packages, datasets, disk).

## The GPU (optional, Windows)

- `device: auto` in `config/app.yaml` uses the GPU when there is one (DirectML, works with Windows Smart App
  Control on), else the CPU. `gpu_index: 1` is the NVIDIA GPU on our laptop (0 = the AMD graphics in the CPU); on
  another laptop the number can differ.
- A GPU that fails is replaced by the CPU automatically ("GPU FAILED" on the screen). To force the CPU for one run:
  `python app.py --device cpu`.
- Training runs on the CPU: PyTorch's CUDA build is blocked by Smart App Control on our laptop (`docs/gpu_options.md`).

## Common problems

| what you see | what to do |
|---|---|
| "Cannot start: the project's Python environment .venv is missing" | do the install above |
| "hat not ready", a model "does not work (missing ...)" | run `scripts/4_demo_and_tools/download_assets.py` (install above) |
| "the hat camera is not plugged in" | plug it in, or set `USE_VIDEO = True` at the top of `app.py` (or of `approaches/appN.py`) for the demo video; another camera: see "The camera" |
| "the demo video data/demo/demo_walk.mp4 is missing" (`USE_VIDEO = True`) | run `scripts/4_demo_and_tools/download_assets.py` |
| "hat not ready", and a message that Windows Smart App Control blocked a file (WinError 4551) | start it again: it usually loads the next time |
| "wrong camera" | plug in the hat camera, or set `camera_index` in `config/app.yaml` (find it with `scripts/4_demo_and_tools/03_camera_test.py`) |
| the camera does not open | close other programs that use it (Camera app, Teams, Zoom), unplug and plug it in again |
| "HAT SLOW" / "hat slow" | plug in the charger, close heavy programs; the GPU path is about 2 times faster |
| "VOICE FAILED" and a beep | check the sound output; on Linux install `espeak-ng`; the app keeps trying by itself |
| the picture is darker than usual after `25_camera_fps.py` | that test changes the exposure and puts auto exposure back at its end; if it was stopped early, run it again to the end |

## Privacy

Our QU photos were taken in empty places where possible (bathrooms only when empty and with permission). We
checked every QU photo for people (YOLO11n and a face detector, then by eye): the 18 photos in which a person can be
seen are not in the dataset zip ([data/qu_photos/not_shared.csv](data/qu_photos/not_shared.csv)), and the public demo
video shows no person. Where one of the 18 is in a figure at a size at which the person can be seen, its tile is
grey ("not shared"); three of them are still in `results/dataset_qu.jpg` and `results/samples_stairs.jpg`, too small
to show the person. Some figures in `results/` show small thumbnails of MIT Indoor 67 and Places365 photos, as a
results report does.
