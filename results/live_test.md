# Step 5: live app test (before the hat camera)

Date: 2026-11-08. App: `app.py` (Tkinter) with `src/app/pipeline.py`, `decide.py`, `speech.py`, `source.py`;
settings in `config/app.yaml`. CPU only (no GPU, see docs/gpu_options.md).
The hat camera arrives tomorrow, so today the app ran on **test photos, a video made from them, and a 30-second
check that the laptop camera path opens**. The walking test is the last section, still empty.

```
python app.py                      the hat webcam (camera_index in config/app.yaml), same as --camera
python app.py --video walk.mp4     a video file, every frame once
python app.py --images <folder>    photos, each held image_hold_frames (40) frames, so "3 of the last 5" can work
```

![the app window during the photo run](live_gui.png)

## Models loaded (printed at startup)

```
obstacles: YOLO11n models/yolo11n.pt (COCO, 15 classes kept)
stairs head: SVM, models/stairs_svm.joblib (trained 2026-11-07 19:39); chosen by results/stairs_metrics.json
             (round 2, val accuracy), because no results/stairs_choice.json (run 22_choose_model.py --head stairs)
place head:  SVM, models/place_svm.joblib (trained 2026-11-07 19:44); chosen by results/place_metrics.json
             (round 2, val accuracy), because no results/place_choice.json (run 22_choose_model.py --head place)
```

- The app reads the same model choice as `23_evaluate.py` (`src/models/heads.py`). After tomorrow's
  `22_choose_model.py` it takes the cross-validated choice; until then, the round-2 models (SVM for both heads).
- Every head runs with **onnxruntime**: about twice as fast as PyTorch on our CPU (12.7 ms against 27.4 ms per
  ResNet-18 pass). The SVM heads use an ONNX copy of the frozen ImageNet ResNet-18 (`models/resnet18_features.onnx`,
  made automatically the first time). Check against the PyTorch path on all test photos: same answer for 148 of
  148 place photos and 102 of 103 stairs photos (one borderline photo flips; accuracy unchanged, 0.922 / 0.858).

## What was tested today

| test | how | result |
|---|---|---|
| photos | `--images`: all 251 test photos (103 stairs, 148 place) in a fixed random order, plus one darkened copy; 40 frames each = 10 080 frames, voice off | runs to the end; 489 messages; see below |
| video | `--video`: 72 s, 1280x720, 10 FPS, made from 24 test photos (corridor, elevator, stairs, rooms; cropped to fill the frame like a camera), 3 s per photo; the switches turned off and on during the run | 13.3 FPS; 22 messages |
| laptop camera | `--camera`, 30 s, voice off, nothing saved | opens, 289 frames, 9.6 FPS |
| voice | 3 messages sent quickly through the background speaker | see "Voice" |
| Save frame / Record | pressed during the photo run | `frame_*.jpg` (960x540) and `record_*.mp4` (150 frames, 10 FPS) both readable; the privacy reminder is printed ("check that no face is recognisable ... before committing it") |

Example of a saved frame (boxes with confidence and zone, stable stairs / place / light at the top):
![saved frame](live_frame.jpg)

## Speed (CPU)

| source | frame size | FPS with the window | pipeline per frame (median / 90 %) |
|---|---|---|---|
| video | 1280x720 | **13.3** | 52 / 79 ms |
| laptop camera | 1280x720 | **9.6** | 67 ms |
| photos | 227 to 640 px, mostly square | 8.3 (10.4 without the stalls, see below) | 77 / 117 ms |

Per frame type in the photo run: YOLO only 70 ms (6 096 frames), + stairs head 82 ms (2 988), + place head
89 ms (664), both heads 106 ms (332). The step-1 estimate was 10.5 FPS; the camera-size frames reach 10 to 13.
Square photos are slower because YOLO pads them to 640x640 (a 1280x720 frame only to 640x384).
During the photo run 192 frames took over 0.5 s each (198 s in total), in two blocks while the window was
hidden (the screenshots taken then show a minimized window); without them the median loop is 96 ms.

## The decision rules, seen working

- **Stable in 3 of the last 5 checks**: after a change, the old value stays for a moment: stairs (checked every
  3rd frame) about 1 s, place (every 10th frame) 2 to 3 s. The saved frame above is an office photo 20 frames
  in, and the place shown is still the previous photo's "bathroom". When the photo changes, a stable "stairs
  going ..." was carried into the first frames of the next photo 9 times (in a real walk the scene changes
  slowly, so this matters less).
- **Priority** stairs > obstacle ahead > obstacle left / right > place: with stairs and a chair both stable,
  "stairs going up" comes first and the chair only in the gaps when stairs is blocked by the 3-second rule
  (photo 059: stairs going up 0.0 s, chair ahead 0.1 s, office 1.9 s, chair ahead 3.2 s).
- **Never the same message within 3 s**: 0 of 489 messages broke it; a stable staircase is repeated about every
  3 s ("stairs going up" at 09:28:10, :13, :18, :21 in the screenshot).
- **Place only when it changes**: of the 118 place photos (not "other"), 26 correctly got no place message
  because the place was already the current one. "other" is never spoken (0 times).
- **"too dark" once, heads skipped**: the darkened copy and two very dark test photos: "too dark" was said once
  each, and the heads did not run on those 120 frames.
- **Switches** (video run): no obstacle message while obstacles were off (frames 90 to 180), no stairs message
  while stairs was off (300 to 390), no place message while place was off (500 to 590). A switched-off part
  forgets its old checks, so it needs 3 fresh checks after switching on (stairs: 7 frames later).

## End to end on the test photos (what was said while each photo was on screen)

| photos | right | wrong | nothing |
|---|---|---|---|
| stairs up (44) | 41 "stairs going up" | 2 only "going down" | 1 |
| stairs down (15) | 11 "stairs going down" | 3 only "going up" | 1 |
| place, not "other" (118) | 107: 81 said + 26 already the current place | 6 another place said | 5 |
| no up / down stairs (192: 148 place + 44 none) | 169 no stairs message | 14 false "stairs going ..." | (+ 9 carried over from the photo before) |

The wrong answers come from the models (the stairs SVM finds 11 of 15 down photos on the test set too), not from
the decision rules. 489 messages in 20 minutes is about 24 per minute, with a new photo every 5 s; a real walk
changes more slowly, but whether this is too chatty can only be judged in the walking test.

## Voice

pyttsx3 with a **fresh engine for every message** in the background thread (`src/app/speech.py`; the shared engine
goes silent on Windows from the second message on). Three messages sent quickly: `say()` returned at once;
"test one" spoken (2.5 s, includes starting the engine), "test two" dropped (still waiting when "test three"
came: the newest replaces the old unspoken one), "test three" spoken (1.6 s, so not silent).

## Problems found today

1. **"too dark" on a video with black bars**: the first test video had the photos letterboxed in black; the light
   check averages the whole frame, so dim photos fell under the "dark" limit (0.20) and the heads were skipped (a
   "down" staircase got "too dark" instead). Made again cropped to fill the frame: no "too dark", both down
   staircases found. The hat camera has no black bars, but the limit 0.20 must be checked in a real dim corridor.
2. **Overlay text was garbled**: OpenCV draws thick text wider than thin text, so the black outline drifted away
   from the white letters. Now white text on a black box.
3. **Messages lag a scene change** by about 1 s (stairs) and 2 to 3 s (place): the price of "3 of the last 5".

## Walking test (hat camera)

<!-- tomorrow: python app.py with the hat camera; FPS, what worked, failure cases with saved frames
     (results/snapshots/, check for faces before committing) -->
