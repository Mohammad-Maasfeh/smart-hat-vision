# Improvement plan: speed, reliability and accuracy (investigation 2026-11-16 / 17)

**Status 2026-11-17: decided and implemented** (one commit per step, each tested): step 1 free speed (YOLO ONNX
416, spinning off), step 2 no silent failures, step 3 DINOv2 + 2 SVMs with speak thresholds at precision 0.90 /
down 0.85, step 4 optional DirectML GPU with fallback to the CPU, step 5 (plan step 4) threaded pipeline, YOLO on
every 2nd frame. Not done (decided: later): the stairs window 0.3 s + blur check (to test on the team's walking
videos first), the QU videos, the camera tests. Results: `results/accuracy.md` (v4), `results/live_test.md`
("Final version before the camera test"). The text below is the plan as written before the decisions.

**At the time of writing nothing was implemented.** Everything below was measured with test scripts (`scripts/bench/`) in a separate
test environment (`.venv_bench`); the app, the models, config/ and the data are unchanged. All raw numbers, the
conditions of every run and how to repeat them: `results/benchmark_v2.md`. Goal: a hat a blind user can trust
(reliable, fast, says what matters), as close to 30 FPS as is realistic, and simple enough to explain and change
live in the oral exam.

How to read the numbers: "answers per second" = how often the models give a new stairs answer (what the voice
decides on); "display FPS" = how smooth the video in the window is; "reaction" = seconds from a staircase
appearing in front of the camera to the message being decided (the voice then needs 0.06 s to start speaking).
Speed tests used the test video played as a live 30 FPS camera ("virtual camera"), because the live camera tests
were skipped; camera numbers are from walk 2.

## (a) Current numbers (today's app)

| | charger | battery |
|---|---|---|
| time per frame (test video, both heads every frame) | 136 ms = 7.4 FPS (about 8.9 with the place head once per second) | 188 ms = 5.3 FPS (6.2) |
| where that time goes (charger) | YOLO 58 ms, place head 28, stairs head 18, **putting the picture in the window 15**, head input 9, the rest 8 | |
| on a 30 FPS camera: stairs answers per second / display FPS | 10.3 / 10.3 | 6.6 / 6.6 |
| reaction "stairs going up" / "stairs going down" | 0.58 s / 0.66 s | 0.68 s / **1.01 s** |
| camera (Thronmax, 1280x720 MJPG, walk 2) | 15.2 FPS in good light, 8.9 FPS in dim light | |
| voice | first message 0.87 s to start (engine start), later ones 0.06 s; a message takes 1.3 to 1.9 s to say | |
| the stairs answer disappears | below about 1.7 answers per second (walk 3: 0 messages in 2 minutes at about 1 FPS) | |
| battery use under full load | 100 % -> 87 % in 16 minutes (about 2 hours) | |
| accuracy, QU test (hat-camera photos) | stairs 85.7 %; down: 6 of 23 recognised, **the voice says "stairs going down" for 1 of 23**; place 69.5 %: classroom 66 %, bathroom 6 of 16, elevator only 2 photos, no office / other photos | |

## (b) The main bottlenecks and weaknesses

1. **YOLO runs through PyTorch** at 640: 52 to 58 ms, about 40 % of every frame.
2. **The two heads slow each other down.** ONNX Runtime's threads keep spinning after each run; with two models
   taking turns they compete: both heads 50 ms instead of 27 ms; the app's YOLO -> stairs -> place 128 ms instead
   of 89 ms (charger).
3. **Everything happens one after the other.** The window shows a new picture only when all models are done (10
   FPS), and putting the picture in the window (15 ms) is taken from the models' time.
4. **Two full ResNet-18 networks** although their first three quarters (conv1 .. layer3) are identical (checked
   tensor by tensor: only layer4 and the last layer were trained).
5. **The reaction time is set by the 0.6 s stairs window, not by the speed**: every faster version still reacted
   in about 0.5 to 0.65 s. Faster models only help the reaction if the window gets shorter.
6. **The models' features miss what matters most.** Stairs down seen from the top and public restrooms fail
   because the ImageNet ResNet-18 features do not separate them: with stronger frozen features (DINOv2) and a
   simple SVM, the same photos give 21 of 23 QU down staircases right (today 6). So "down" is mainly a feature
   problem, not only a data problem.
7. **Silent failures** (the user cannot see the screen):
   - below about 1.7 answers per second there is no stairs answer at all, and nothing tells the user;
   - the voice thread stops for good on its first error and every later message is lost silently
     (`src/app/speech.py` has no error handling);
   - Windows Smart App Control blocked a needed file once on two days: torchvision (the start-up error of walk 1)
     and pywin32's `pythoncom312.dll`, which the voice needs;
   - with the hat camera unplugged, the laptop camera becomes camera 0 and the app opens it without a warning;
   - Ultralytics tried to install a package by itself during the tests (it broke the test environment's
     onnxruntime until it was reinstalled);
   - "stairs going down" waits until a message being spoken is finished (up to 1.9 s).
8. **Data gaps that no model can fix:** elevator has 2 QU photos (no test possible), bathroom photos come from one
   restroom, office and other have no QU photos.

## (c) Options per area

Complexity ratings: **setup** = what a fresh install needs in addition; **code** = how much the team must
understand and explain. "Same answers" = the outputs do not change.

### 1. Speed on the CPU

| option | measured | accuracy cost | setup | code | verdict |
|---|---|---|---|---|---|
| ONNX Runtime spinning off (`allow_spinning = 0`) | YOLO -> stairs -> place 128 -> 89 ms (charger), 82 -> 61 ms (battery) | none (same answers) | none | 1 line per model | **do** |
| YOLO11n as ONNX at 416x256 (Ultralytics loads the exported file with the same call) | YOLO 52 -> 19 ms (charger), 51 -> 17 ms (battery) | COCO, the app's 15 classes: large (= close) objects AP 0.601 -> 0.595, found at confidence 0.6: 60.1 % -> 57.8 %; small, far objects drop (the voice ignores them) | export once (1 command) | path + size in config | **do** |
| ... at 320x192 | 9 to 10 ms | large objects AP 0.574, found 54.2 % | same | same | only if more speed is needed |
| shared trunk for the two heads | both heads 26.2 -> 17.6 ms (battery, spinning off) | none (identical outputs, checked) | export once | 2-step call | do if we keep today's heads (not needed with option 4.1) |
| faster head input (OpenCV resize instead of PIL + torchvision) | 8 to 10 -> 4 to 5 ms | 120 of 120 answers the same, probabilities change by at most 0.045 | none | small | optional (training must use the same) |
| OpenVINO instead of ONNX Runtime | YOLO 640: 26 ms vs 36 ms (ONNX), but 416: 23 vs 19 ms and unstable (p90 up to 112 ms) | none | extra package; Intel: "AMD Ryzen CPUs are not validated or supported" [1] | small | **no**: no clear gain over ONNX here |
| all of the first four together, still one after the other | 14.3 answers/s (charger, today 10.3) | as above | | | |

### 2. How the work is organised (threads)

| option | measured | setup | code | verdict |
|---|---|---|---|---|
| **threaded**: one loop reads the camera (always the newest frame), one runs the models on the newest frame, the window shows every camera frame with the newest answers | with the faster CPU models: display 30 FPS, 19.7 answers/s (charger), 15.7 (battery); with today's slow models it got worse (8.3 answers/s: drawing 30 pictures per second competes with the models) | none | medium (3 loops + a lock; the camera reconnect moves into the camera loop) | **do, after the faster models** |
| YOLO on every 3rd frame only | stairs 25.6 answers/s, YOLO 8.6/s | none | small | option |
| no YOLO at all | stairs 28.7 answers/s; reaction unchanged (0.49 / 0.63 s) | none | removes code | see area 6 |

### 3. GPU (the app must still work on the CPU, on Linux and on a Raspberry Pi)

| option | measured (charger / battery) | setup | code | verdict |
|---|---|---|---|---|
| **DirectML** (`onnxruntime-directml`, the NVIDIA GPU is device 1) | YOLO 640: 15.3 / 13.6 ms; both heads (shared): 4.7 / 3.1 ms; DINOv2: 8.2 / 9.4 ms; whole pipeline with every model on every frame: 26 to 30 answers/s, also on battery | Windows only, replaces `onnxruntime` there (same code); works with Smart App Control on (Microsoft-signed). Microsoft has put DirectML in "sustained engineering" and recommends Windows ML instead [2]; the last release is 1.24.4 [3] | small: a provider list with a CPU fallback | **optional**, only if we choose DINOv2 (area 4) and the CPU is too slow |
| CUDA (`onnxruntime-gpu` 1.26.0) | YOLO 640: 8.7 / 11.1 ms; one head: 3.4 / 2.8 ms | works with Smart App Control on, but only with cuDNN pinned to 9.1 (with the newer cuDNN 9.28 every convolution fails and it silently falls back to the CPU); 2.2 GB of NVIDIA packages; newer onnxruntime-gpu needs driver >= 580 [4] | small | **no**: fragile; a driver update would be cleaner but is a system change |
| TensorRT | not tested (another 2.25 GB, slow first build) | high | medium | no |
| PyTorch CUDA | blocked by Smart App Control (unsigned `torch_cuda.dll`) | needs Smart App Control off | none | only matters for training, not for the app |
| GStreamer | the pip OpenCV has none (`GStreamer: NO`); needs a self-built OpenCV [5] | very high | medium | **no**: the camera is not the bottleneck; a camera thread is simpler |

### 4. Accuracy: better features (choose by cross-validation, the QU test only judges)

Frozen backbone + SVM, the same 5 folds and scores as `22_choose_model.py` (the harness reproduces 22's own SVM
result exactly), then judged once on the test sets:

| model | CV stairs: accuracy / QU down said (of 32) | CV place: macro F1 | QU test stairs / voice says "down" (of 23) | QU test place / bathroom (of 16) | CPU ms per frame (both heads) | GPU ms (DirectML) | licence |
|---|---|---|---|---|---|---|---|
| today: two fine-tuned ResNet-18 (ImageNet) | 0.913 / 16 | 0.856 | 85.7 % / **1** | 69.5 % / 6 | 2 x 11 to 12 | 3 to 8 | BSD |
| ResNet-18 trained on Places365 + 2 SVMs | 0.942 / 19 | 0.917 | 95.8 % / 11 | 87.8 % / 10 | 11.6 (one network) | 6.3 to 8.1 | weights CC BY [6] |
| **DINOv2 ViT-S/14 + 2 SVMs** | **0.965 / 32** | 0.949 | **97.5 % / 21** (1 false "down") | 91.5 % / 11 | 63 | 8.2 to 9.4 | Apache-2.0 [7] |
| CLIP ViT-B/32 + 2 SVMs | 0.943 / 20 | **0.959** | 96.6 % / 14 | **93.9 % / 13** | 49 to 63 | 8.2 to 9.3 | MIT, but the model card calls deployed use "out of scope" |
| EfficientNet-B0 + 2 SVMs | 0.925 / 13 | 0.887 | | | 8 to 12 | 2.8 to 3.1 | BSD |
| MobileNetV3-Large + 2 SVMs | 0.900 / 4 | 0.855 | | | 4 to 4.4 | 1.8 to 2.8 | BSD |

- **On the test video, only DINOv2 gets the first down staircase right** ("stairs going down"; today's model and
  the Places365 model say "stairs going up" there).
- One backbone + two SVMs is **simpler** than today: no fine-tuning, no GPU for training (features once, then an
  SVM in seconds), one network per frame for both heads.
- In the live pipeline (battery, threaded): DINOv2 on the CPU 9.1 answers/s, reaction 0.51 / 0.75 s; DINOv2 on the
  GPU 25.4 answers/s, reaction 0.34 / 0.58 s; Places365 ResNet-18 on the CPU 17.9 answers/s, 0.40 / 0.64 s.
- The SVM's "probabilities" are flatter than a fine-tuned network's: a new model needs its own speak thresholds
  (from its cross-validation; with DINOv2 most are 0 at 95 % precision, down 0.687).
- Not tested: fine-tuning DINOv2 (needs a GPU for training; the frozen version is already far better).
- CLAUDE.md allows "torchvision ResNet-18"; DINOv2, CLIP and the Places365 weights need an OK (decision 1).

### 5. Data (a few minutes of QU video are still needed)

| need | public data | verdict |
|---|---|---|
| stairs down seen from the top by a head camera | ExoNet (chest camera, CC BY, 140 GB, IEEE account) [8]; StairNet has no descending stairs; others are paid or tiny | **own QU video**: with DINOv2 the model is already good; more QU staircases are needed to *prove* it (21 of 23 comes from 5 staircases) |
| public restrooms (rows of sinks, cubicles) | Open Images V7 "Restroom" / "Urinal" (CC BY, per-class download, no login, noisy labels); ADE20K restroom_indoor; Places365 has no restroom class | 2 to 3 more QU restrooms (today's 16 photos are one room) + optionally Open Images |
| university classrooms | Places365 classroom / lecture_room (up to 5,000 each; the training set is 26 GB and now behind a form) | with DINOv2 QU classroom is 38 of 38 already: no new data needed first |
| elevator doors / lobbies | Places365 elevator/door, elevator_lobby (only 22 of its 199 validation photos survived our review: mostly front doors, close-ups, lobbies without an elevator; docs/datasets.md) | **own QU video of 5 to 10 elevators**: with 2 photos there is no test at all |

### 6. YOLO or the ultrasonic sensors for obstacles?

- Measured: YOLO through PyTorch is 40 % of today's frame. Without YOLO the stairs answers go from 10.3 to 28.2
  per second, but **the stairs reaction does not change** (0.58 / 0.66 -> 0.50 / 0.62 s): the window decides it.
- In all walk logs YOLO said 34 obstacle messages; **30 were "person"**. Under the new rules (ahead, close,
  confidence >= 0.6) walk 3 had 2.
- The ultrasonic sensors give WHERE and HOW FAR (8 directions, at head height) but not WHAT; low obstacles below
  their beams (chairs, tables, bins) may be missed. YOLO gives WHAT (person or wall) and sees low objects within
  about 2.5 m ahead.
- **Recommendation: keep YOLO, but cheap**: ONNX at 416 (17 to 19 ms instead of 52 to 58), only close obstacles
  ahead (as now), on every frame or every 2nd; later add the sensor distance to the message ("person ahead,
  80 cm", prompts/06). Dropping YOLO saves 17 to 19 ms but loses "person" and low obstacles.

### 7. Speak thresholds (precision targets 0.85 / 0.90 / 0.95)

Today's models, held-out photos of the 5-fold CV (full table in `benchmark_v2.md`):

| class | target | threshold | QU held-out: said right / missed / false alarms | all held-out: false alarms |
|---|---|---|---|---|
| down | 0.95 (now) | 0.96 | 16 of 32 / 16 / 4 | 5 |
| down | 0.90 | 0.929 | 18 / 14 / 5 | 10 |
| down | 0.85 | 0.762 | 24 / 8 / 9 | 22 |
| up | 0.95 (now) | 0.758 | 20 of 37 / 17 / 2 | 18 |
| up | 0.85 or 0.90 | 0 | 24 / 13 / 2 | 28 |
| corridor | 0.95 / 0.90 / 0.85 | 0.893 / 0.577 / 0 | 13 / 19 / 21 of 24, 0 false | 13 / 30 / 40 |
| classroom | 0.95 / 0.90 / 0.85 | 0.805 / 0.283 / 0 | 14 of 24 at every target, 0 false | 9 / 23 / 24 |

- Test video (72 s): all classes at 0.95: 10.8 messages per minute; at 0.90: 15.8; at 0.85: 17.5 (mostly more
  place messages). **Only down lower (0.85 or 0.90), the rest at 0.95: still 10.8 per minute**, and "down" comes
  0.1 s earlier.
- With DINOv2 the targets hardly matter: at 0.95 all 32 QU down photos are said, and the 0.85 target adds 2 of 166
  held-out down photos.
- **Recommendation:** fix the model first (area 4). If we keep today's model: down at 0.90 (catches 2 more of 32
  QU down photos for 1 more false "down"); 0.85 doubles the false "down" messages on the hat photos (precision
  0.73 there). Everything else at 0.95.

### 8. Reliability

| problem | measured / found | fix | code |
|---|---|---|---|
| too slow = silent | no stairs answer below about 1.7 answers/s; walk 3 run 2: 0 messages in 2 minutes | "hat slow" on the screen and once by voice when no stairs answer for 1 s; on start, warn when another heavy program uses the CPU | small |
| voice dies silently | no error handling in the speech thread; Smart App Control blocked `pythoncom312.dll` once (the voice needs it) | catch the error, show "VOICE FAILED" in red, try to restart the speech engine; speak one word at start (warm-up: first message 0.87 s -> 0.06 s); let "stairs going down" stop a message being spoken (`engine.stop()`) | small |
| wrong camera | laptop camera = index 0 when the hat camera is unplugged | at start, check the camera gives 1920x1080 (the hat camera does, the laptop camera stops at 1280x720) or ask Windows for the name; else a clear warning | small |
| start-up error | Smart App Control blocked torchvision's `_C_stable.pyd` once (2026-11-11) | catch it at start: "Windows blocked a file, start again" (it loads on the next start) | small |
| packages installed by Ultralytics | seen during the tests | `YOLO_AUTOINSTALL=False` at the top of app.py; pin versions (already done) | 1 line |
| camera unplugged | reconnect already works (walk 1) | keep; in the threaded version it moves into the camera loop | none |
| battery | about 2 hours under full load; the app gets slower on battery (5.3 vs 7.4 FPS today) | warn at 20 % and 10 % (psutil, works on Windows and Linux) | small |
| dim light | the camera drops to 8.9 FPS (auto-exposure priority, "low-light compensation"); OpenCV cannot switch it off, only the driver's settings dialog can [9] | turn "low-light compensation" off once in the camera settings (to test; not re-measured) | none |
| blurred frames | walk 3: both wrong "stairs going up" came on frames with no detail (sharpness 0 and 9; frames with stairs 43 to 354) | skip the heads on very blurred frames: our own Laplacian / Sobel filter from src/scratch/ (a lecture topic) | small |
| pyttsx3 2.99 | known: on Windows only the first message is heard [10]; our "new engine per message" works around it | keep the work-around; if it breaks: pyttsx3 2.98 | none |

Raspberry Pi 5 and the ultrasonic sensors: the Pi has no DirectML / CUDA, so **the CPU path must stay the
default**. Published Pi 5 numbers for YOLO11n at 640: ONNX 191 ms, OpenVINO 85 ms, NCNN 94 ms [11]; ResNet-18 about
20 ms with NCNN [12]. DINOv2 (on our CPU 5 times slower than ResNet-18: 63 vs 11.6 ms) would probably be too
slow there (not measured): on a Pi,
the Places365 ResNet-18 or today's heads, YOLO at 320 and on fewer frames. The ultrasonic distances fit the
threaded version as one more small loop that reads the serial port and keeps the newest distances (prompts/06).

## (d) Prioritised plan

| # | what | expected gain (measured unless "est.") | effort | risk |
|---|---|---|---|---|
| 1 | **Free speed, same answers:** spinning off; YOLO as ONNX 416; (shared trunk while we keep today's heads) | 10.3 -> 14.3 answers/s (charger), est. 6.6 -> 10 on battery; YOLO 55 -> 18 ms | small (about 20 lines, 1 export) | low |
| 2 | **No silent failures:** "hat slow", voice error + warm-up + "down" interrupts, camera check, start-up check, `YOLO_AUTOINSTALL=False`, battery warning | the user always knows when the hat cannot be trusted; first message 0.87 -> 0.06 s; "down" up to 1.9 s earlier | small to medium | low |
| 3 | **DINOv2 + 2 SVMs** for both heads (after decision 1), chosen by 22's cross-validation, new speak thresholds | QU test: stairs 85.7 -> 97.5 %, "down" said 1 -> 21 of 23; place 69.5 -> 91.5 %; training simpler (no fine-tuning) | medium (features, 20 / 22 / 23, app loads one backbone + 2 SVMs) | medium (new model to explain; needs the OK) |
| 4 | **Threaded pipeline** | display 10 -> 30 FPS; with step 1: 14 -> 20 answers/s (charger); with step 3 on the CPU: about 9 answers/s (DINOv2 is the slow part) | medium | medium (threads) |
| 5 | **GPU, only if step 3 is too slow on the CPU:** optional DirectML on Windows, CPU everywhere else | with DINOv2: 9 -> 25 answers/s, reaction 0.51 / 0.75 -> 0.34 / 0.58 s | small | low to medium (Windows only, DirectML in maintenance) |
| 6 | **Shorter stairs window** 0.6 -> 0.3 s + blur check, once there are >= 15 answers/s | reaction 0.6 -> 0.2 s (replay of the test video); must be checked on the team's walking videos | small | medium (false alarms) |
| 7 | **QU video:** 5 to 10 elevators, 2 to 3 restrooms, more down staircases; then a planned walk test | a real test for elevator; a credible QU test for down and bathroom | the team's time | low |
| 8 | **Camera tests** (skipped today): good / dim light FPS, low-light compensation off | est. dim light 8.9 -> 15 FPS (not measured) | 10 minutes | low |

Steps 1 and 2 are worth doing whatever is decided below. A realistic target: about 30 FPS on the screen and 15
to 25 stairs answers per second on the laptop (CPU or GPU), reaction about 0.3 s after step 6. A full 30 model
answers per second on the CPU is not realistic with DINOv2; it is with the GPU.

## (e) Decisions for you

1. **Model for the heads:** DINOv2 ViT-S/14 (best everywhere, Apache-2.0; needs the GPU for more than about 9
   answers/s) / ResNet-18 Places365 (as fast as today, much better than today, but still says "up" on the test
   video's first down staircase) / keep today's. DINOv2 and the Places365 weights are not on the CLAUDE.md model
   list: ask the course instructor.
2. **GPU:** stay CPU-only (simplest, same on the Raspberry Pi) or an optional DirectML path on Windows (needed only
   for DINOv2 at full speed). **Smart App Control can stay on for every recommended option.** (Microsoft now
   writes that it can be turned back on after being turned off [13], but the exact Windows update that changed this
   was found in one source only, and nothing here needs it off.) A newer NVIDIA driver (a system change) would only
   matter for CUDA, which is not recommended.
3. **YOLO:** keep it at ONNX 416 (recommended) / on every 2nd or 3rd frame / drop it and leave obstacles to the
   ultrasonic sensors.
4. **Threaded pipeline:** yes (recommended after step 1) or keep the simpler one-after-the-other loop.
5. **Stairs window 0.3 s + blur check:** test it on the team's walking videos first?
6. **Data:** can the team film 5 to 10 elevators, 2 to 3 restrooms and more down staircases?
7. **Down threshold:** only if we keep today's model (0.90 recommended then).
8. **Camera tests:** when should they be done (the hat camera and about 10 minutes)?

## Sources

[1] https://www.intel.com/content/www/us/en/support/articles/000093369/software/development-software.html ,
https://docs.ultralytics.com/integrations/openvino/ ;
[2] https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html , https://github.com/microsoft/DirectML ;
[3] https://pypi.org/project/onnxruntime-directml/ ;
[4] https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html ,
https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html ;
[5] https://github.com/opencv/opencv-python (Building with GStreamer on Windows) ;
[6] https://github.com/CSAILVision/places365 ;
[7] https://github.com/facebookresearch/dinov2 ;
[8] https://ieee-dataport.org/open-access/exonet-database-wearable-camera-images-human-locomotion-environments ;
[9] https://learn.microsoft.com/en-us/windows-hardware/drivers/stream/ksproperty-cameracontrol-auto-exposure-priority ;
[10] https://github.com/nateshmbhat/pyttsx3/issues/419 ;
[11] https://github.com/ultralytics/ultralytics/blob/v8.3.200/docs/en/guides/raspberry-pi.md (an older version of the page) ;
[12] https://github.com/Tencent/ncnn/blob/master/benchmark/README.md ;
[13] https://support.microsoft.com/en-us/windows/what-is-smart-app-control-285ea03d-fa88-4d56-882e-6698afdb7003 ,
https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/overview .
Full research notes (with every URL and the facts found only once): `.venv_bench/data/research/` (not in git).
