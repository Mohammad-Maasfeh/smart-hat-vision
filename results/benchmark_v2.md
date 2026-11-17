# Benchmark v2: raw measurements of the investigation (2026-11-16 / 17)

**Note (2026-11-17):** the scripts in `scripts/bench/` use the app code of the investigation (commit d424088: e.g. `src.models.heads.to_input`, the ResNet-18 heads); to repeat a measurement, check out that commit. The implemented version is measured in `results/live_test.md`.

The numbers behind `results/improvement_plan.md`. **Nothing in the app, the models, config/ or the data was
changed**: everything ran from `scripts/bench/` in a separate test environment (`.venv_bench`, git-ignored) and
reads the app's own code and models. Step 1's benchmark (`results/benchmark.md`, 2026-11-03) stays as it was.

## Setup

| | |
|---|---|
| Laptop | Lenovo Legion 5 15ACH6: Ryzen 7 5800H (8 cores / 16 threads), 16 GB, RTX 3050 Ti Laptop 4 GB (driver 546.30 = CUDA 12.3), AMD Radeon iGPU |
| Windows | 11 Home 10.0.26200 (25H2), power plan Balanced, **Smart App Control ON (Enforce)**: registry `VerifiedAndReputablePolicyState = 1` |
| App environment `.venv` | untouched: torch 2.14.1 CPU, onnxruntime 1.31.1, ultralytics 8.4.199, opencv-python 5.0.0.93, pyttsx3 2.99 |
| `.venv_bench` | the app's pinned packages, except **onnxruntime-directml 1.24.4** instead of onnxruntime (the two cannot share an environment; it also has the CPU provider), plus openvino 2026.4.1, pycocotools, open_clip_torch |
| `.venv_bench/cuda_env` | onnxruntime-gpu 1.26.0 (the last CUDA 12 build; 1.27+ need CUDA 13 = driver >= 580) + NVIDIA's CUDA 12.9 pip libraries + **cuDNN 9.1.0.70** (see the CUDA check below). No CUDA toolkit installed. |
| Test frames | `walk_test_fill.mp4`: the test video of the earlier tests (72 s, 1280x720, 10 FPS, 24 test photos x 3 s: corridor, elevator, stairs down at 15-21 s and 63-66 s, stairs up at 36-42 s, ...). The "virtual camera" plays it **in real time at 30 FPS** and skips the frames that pass while the models work, like a camera. |
| Not re-measured | the live hat camera (the camera tests were skipped at the user's choice): camera numbers are the walk-2 ones (15.2 FPS bright, 8.9 FPS dim, `results/live_test.md`); the voice was timed at volume 0 (no sound) |

**Conditions.** Other projects were running heavy jobs on 2026-11-16 evening (a video render, image renders); the
speed runs waited until the render had finished. Every run records the CPU load of the whole laptop for 2 s before
it starts, the busy programs and the GPU state ("Conditions of every run" below). Charger runs: 2026-11-16
22:06-22:25. Battery runs: 2026-11-17 08:03-08:11 (100 % -> 87 % in 16 minutes of full load). Runs on the same
question were repeated or interleaved when the load changed (the first spinning test ran with 75 % load from other
programs; the interleaved one is the reference).

**Reproduce** (from the project folder; `YOLO_AUTOINSTALL=False` is set by the scripts):

    .venv_bench\Scripts\python scripts/bench/export_models.py           # YOLO ONNX / OpenVINO, shared-trunk heads
    .venv_bench\Scripts\python scripts/bench/variants_speed.py --label charger
    .venv_bench\Scripts\python scripts/bench/spin_test.py --label charger
    .venv_bench\Scripts\python scripts/bench/stage_times.py --label charger --source video
    .venv_bench\Scripts\python scripts/bench/threaded_pipeline.py --label x --mode threaded --yolo raw-onnx:416:cpu --heads shared --place-every-s 0 --pre fast --no-spin
    .venv_bench\cuda_env\Scripts\python scripts/bench/cuda_check.py --label charger
    .venv_bench\Scripts\python scripts/bench/coco_eval.py               # needs COCO val2017 in .venv_bench/data/coco
    .venv_bench\Scripts\python scripts/bench/backbones_cv.py            # then judge_test.py, thresholds_table.py
    .venv_bench\Scripts\python scripts/bench/report_tables.py           # the tables below

## Checks (not timings)

| check | result |
|---|---|
| Smart App Control blocks in the app's `.venv` (Code Integrity log, events 3077) | `torch\lib\torch_cuda.dll` (2026-11-03, the known CUDA block); **`torchvision\_C_stable.pyd` (2026-11-11 18:02:06)** = the one-off start-up error "operator torchvision::nms does not exist" of walk 1; **`pywin32_system32\pythoncom312.dll` (2026-11-15 15:04:56)**: pyttsx3's SAPI driver imports `pythoncom` (`pyttsx3/drivers/sapi5.py` line 20), so a block there stops the voice. Both were blocked once and loaded on later starts. |
| What the voice thread does on an error | `src/app/speech.py` `_speech_worker` has no try/except: one exception ends the thread, every later message is dropped silently (the screen keeps working) |
| Ultralytics auto-install | exporting a model made Ultralytics try to `pip install onnxruntime==1.32.0` into `.venv_bench` on its own (it failed half way and replaced `onnxruntime.dll`; repaired by reinstalling). All runs then used `YOLO_AUTOINSTALL=False`. |
| DirectML adapters | **device 1 = NVIDIA** (NVIDIA busy up to 100 % only with device 1), device 0 = AMD Radeon iGPU. Loads with Smart App Control on (Microsoft-signed). |
| CUDA (onnxruntime-gpu 1.26.0) | the CUDA provider and its DLLs load with Smart App Control on (no new Code Integrity block). With cuDNN 9.28 (what `pip install onnxruntime-gpu[cuda,cudnn]` picks) every convolution fails (`CUDNN_BACKEND_API_FAILED`) and ONNX Runtime **silently falls back to the CPU**; with **cuDNN 9.1.0.70** it works (outputs within 0.0006 of the CPU for the heads, within about 1 px for YOLO boxes). |
| PyTorch CUDA | not installed again: still blocked by design (unsigned `torch_cuda.dll`, Code Integrity 2026-11-03, Smart App Control still Enforce) |
| TensorRT | not tested: another 2.25 GB, slow first engine build, and CUDA already brings YOLO to about 9 ms |
| OpenCV build | `GStreamer: NO`, `DirectShow: YES` (the pip wheel; GStreamer needs a self-built OpenCV) |
| Camera index | with the hat camera unplugged, the laptop camera becomes index 0 (`config/app.yaml` camera_index 0) and the app would open it without a warning |
| Shared trunk of the heads | the two fine-tuned heads are identical in conv1..layer3 (all 90 tensors, BatchNorm statistics included); only layer4 + fc differ. Trunk + branch vs the app's ONNX: largest logit difference **0.0** for both heads. |
| Exports | DINOv2 ONNX vs PyTorch 3.3e-5; every backbone CPU vs DirectML <= 1.1e-5 |
| Faster pre-processing (OpenCV resize instead of PIL + torchvision) | the same top class for 120 of 120 head answers; largest probability change 0.045 |
| What YOLO said in all walk logs | 34 obstacle messages, **30 of them "person"** (the others: potted plant 3, chair 2, couch 1, all in walk 1 at home); walk 3 under the new rules: 2, both "person ahead" |
| Voice timing (volume 0, nothing heard) | first message: 874 ms until the speech starts (engine start); later ones 62-74 ms; speaking takes 1.3-1.9 s ("stairs going down" 1.9 s). A new message waits until the current one is finished. |

**Shorter stairs window** (the app's `decide()` replayed on the test video's cached results, 10 frames per second;
all other settings as in `config/app.yaml`):

| stairs_window_s | "stairs going up" after the up staircase appears | "stairs going down" after the down staircase appears | stairs messages | all messages |
|---|---|---|---|---|
| 0.6 (now) | 0.5 s | 0.6 s | 3 (one wrong "up" on a down photo, as before) | 13 |
| 0.4 | 0.3 s | 0.4 s | 3 (same) | 13 |
| 0.3 | 0.2 s | 0.2 s | 3 (same) | 13 |
| 0.2 | 0.2 s | 0.2 s | 3 (same) | 13 |

Photos, not walking: a shorter window must be checked on a walking video (blur, in-between views) before use.

**Candidate heads in the live pipeline** (`threaded_pipeline.py --heads svm:<backbone>`, SVMs from
`make_svm_heads.py`: trained on the train split, kernel / C chosen on val). An SVM's "probabilities" are a softmax
of its decision scores, much flatter than a fine-tuned network's, so the thresholds in `config/app.yaml` (made for
today's fine-tuned heads) never let them speak: each candidate uses its own speak thresholds from its 5-fold CV
(same 95 % precision rule; DINOv2: up 0, down 0.687, corridor / elevator / classroom / bathroom 0, office 0.663).
The first down staircase of the test video (two down photos at 15-21 s, which today's model calls "up"):

| model | said |
|---|---|
| today's app | "stairs going up" at 18.7 s (wrong) |
| ResNet-18 Places365 + SVM | "stairs going up" at 16.4 s (wrong) |
| DINOv2 ViT-S/14 + SVM | "stairs going down" at 18.6 s (right; silent on the first of the two photos) |

# Tables (generated by scripts/bench/report_tables.py from .venv_bench/data)

## Conditions of every run

| run | conditions at the start |
|---|---|
| heads_shared_vs_separate_battery_081843 | 08:18, battery 74%, CPU load before 29.0% (System Idle Process 64%, python.exe 4%); GPU P3, 15.76 W, 6 %, 1485 MHz |
| pipeline_bat_seq_app_080728 | 08:06, battery 94%, CPU load before 21.5% (System Idle Process 75%, System 5%); GPU P8, 7.80 W, 1 %, 210 MHz |
| pipeline_bat_thr_cpu_dinov2_082013 | 08:19, battery 73%, CPU load before 28.4% (System Idle Process 70%, python.exe 3%); GPU P3, 19.83 W, 7 %, 1485 MHz |
| pipeline_bat_thr_cpu_noyolo_080933 | 08:08, battery 91%, CPU load before 19.6% (System Idle Process 73%); GPU P8, 8.13 W, 0 %, 210 MHz |
| pipeline_bat_thr_cpu_opt416_080833 | 08:07, battery 93%, CPU load before 52.4% (System Idle Process 48%, python.exe 3%); GPU P8, 6.33 W, 0 %, 210 MHz |
| pipeline_bat_thr_cpu_places365_082225 | 08:21, battery 67%, CPU load before 29.5% (System Idle Process 70%, arduino-cli.exe 3%); GPU P8, 8.86 W, 0 %, 210 MHz |
| pipeline_bat_thr_dml640_081039 | 08:09, battery 89%, CPU load before 42.6% (System Idle Process 54%, python.exe 3%); GPU P8, 8.12 W, 0 %, 210 MHz |
| pipeline_bat_thr_dml_dinov2_082123 | 08:20, battery 70%, CPU load before 76.9% (System Idle Process 27%, System 8%, MemCompression 3%, python.exe 3%); GPU P8, 6.63 W, 0 %, 210 MHz |
| pipeline_first_down_app_082316 | 08:22, battery 65%, CPU load before 14.9% (System Idle Process 82%, node.exe 4%); GPU P8, 8.47 W, 0 %, 210 MHz |
| pipeline_first_down_dinov2_dml_082355 | 08:23, battery 64%, CPU load before 34.2% (System Idle Process 60%, chrome.exe 6%, python.exe 3%); GPU P3, 39.92 W, 100 %, 1312 MHz |
| pipeline_first_down_places365_cpu_082431 | 08:24, battery 62%, CPU load before 24.3% (System Idle Process 74%, chrome.exe 6%); GPU P3, 39.94 W, 100 %, 1305 MHz |
| pipeline_seq_app_221701 | 22:16, charger, CPU load before 43.9% (System Idle Process 58%, System 3%, Code.exe 5%, python.exe 3%); GPU P0, 12.78 W, 2 %, 1485 MHz |
| pipeline_seq_app_noyolo_221758 | 22:17, charger, CPU load before 30.9% (System Idle Process 66%); GPU P8, 6.17 W, 0 %, 210 MHz |
| pipeline_seq_cpu_opt416_221954 | 22:19, charger, CPU load before 37.0% (System Idle Process 59%, System 4%); GPU P0, 17.61 W, 1 %, 1485 MHz |
| pipeline_thr_app_221854 | 22:18, charger, CPU load before 16.8% (System Idle Process 81%); GPU P8, 6.14 W, 0 %, 210 MHz |
| pipeline_thr_cpu_416_every3_222249 | 22:22, charger, CPU load before 35.5% (System Idle Process 58%, System 6%); GPU P5, 6.29 W, 1 %, 607 MHz |
| pipeline_thr_cpu_noyolo_222348 | 22:23, charger, CPU load before 24.1% (System Idle Process 75%, node.exe 4%); GPU P8, 6.22 W, 0 %, 210 MHz |
| pipeline_thr_cpu_opt320_222149 | 22:21, charger, CPU load before 9.6% (System Idle Process 86%); GPU P8, 6.18 W, 0 %, 210 MHz |
| pipeline_thr_cpu_opt416_222052 | 22:20, charger, CPU load before 13.1% (System Idle Process 80%, node.exe 4%); GPU P8, 6.22 W, 3 %, 210 MHz |
| pipeline_thr_dml640_222455 | 22:24, charger, CPU load before 44.1% (System Idle Process 50%, System 6%, MsMpEng.exe 3%, node.exe 5%); GPU P0, 20.26 W, 3 %, 1980 MHz |
| spin_battery_080343 | 08:03, battery 100%, CPU load before 12.7% (System Idle Process 83%, python.exe 3%); GPU P8, 6.26 W, 0 %, 210 MHz |
| spin_charger-interleaved_221349 | 22:12, charger, CPU load before 39.5% (System Idle Process 56%, System 5%, python.exe 3%, Code.exe 3%); GPU P8, 6.20 W, 0 %, 210 MHz |
| spin_charger_221153 | 22:10, charger, CPU load before 75.1% (System Idle Process 15%, System 5%, du.exe 4%, Code.exe 4%); GPU P3, 17.68 W, 0 %, 367 MHz |
| stages_battery_video_080627 | 08:05, battery 95%, CPU load before 17.1% (System Idle Process 83%); GPU P8, 7.61 W, 1 %, 210 MHz |
| stages_charger_video_221525 | 22:14, charger, CPU load before 25.7% (System Idle Process 67%); GPU P8, 6.15 W, 0 %, 210 MHz |
| variants_battery_080508 | 08:03, battery 98%, CPU load before 35.1% (System Idle Process 63%, explorer.exe 3%, python.exe 3%); GPU P8, 6.36 W, 14 %, 210 MHz |
| variants_charger_220930 | 22:06, charger, CPU load before 16.2% (System Idle Process 80%); GPU P8, 6.15 W, 0 %, 210 MHz |
| voice_silent_081206 | 08:11, battery 86%, CPU load before 47.5% (System Idle Process 47%); GPU P8, 8.17 W, 0 %, 210 MHz |

## Model variants alone (variants_battery_080508): ms per frame, one frame at a time

| group | variant | device | median ms | p90 ms | NVIDIA busy (max %) | note |
|---|---|---|---|---|---|---|
| pre | light_level (scratch, every 8th px) | cpu | 2.08 | 2.26 |  |  |
| pre | to_input (app: PIL + torchvision) | cpu | 9.63 | 10.67 |  |  |
| pre | fast_input (cv2.resize + NumPy) | cpu | 4.62 | 5.86 |  |  |
| pre | MJPG decode estimate (imdecode 720p q90) | cpu | 4.81 | 6.0 |  |  |
| pre | fast_input vs to_input: same top class | cpu | None | - |  | 120 of 120 head answers the same; largest probability change 0.045 |
| yolo | ultralytics-pt 640 (app = 640) | cpu | 51.01 | 84.74 |  |  |
| yolo | ultralytics-onnx 640 | cpu | 30.99 | 36.49 |  |  |
| yolo | ultralytics-openvino 640 | cpu | 24.36 | 32.44 |  |  |
| yolo | raw-onnx 640 | cpu | 33.47 | 40.07 |  |  |
| yolo | raw-onnx 640 | dml1 | 13.6 | 15.32 | 30 |  |
| yolo | ultralytics-pt 416 (app = 640) | cpu | 26.86 | 35.79 |  |  |
| yolo | ultralytics-onnx 416 | cpu | 16.97 | 26.91 |  |  |
| yolo | ultralytics-openvino 416 | cpu | 13.93 | 17.41 |  |  |
| yolo | raw-onnx 416 | cpu | 14.56 | 16.39 |  |  |
| yolo | raw-onnx 416 | dml1 | 7.22 | 8.22 | 79 |  |
| yolo | ultralytics-pt 320 (app = 640) | cpu | 20.37 | 22.01 |  |  |
| yolo | ultralytics-onnx 320 | cpu | 8.85 | 9.7 |  |  |
| yolo | ultralytics-openvino 320 | cpu | 9.7 | 12.24 |  |  |
| yolo | raw-onnx 320 | cpu | 8.47 | 9.26 |  |  |
| yolo | raw-onnx 320 | dml1 | 4.76 | 8.13 | 41 |  |
| heads | both heads, separate | cpu | 26.97 | 41.84 |  |  |
| heads | both heads, separate | dml1 | 6.71 | 12.57 | 92 |  |
| heads | both heads, shared | cpu | 37.18 | 59.24 |  |  |
| heads | both heads, shared | dml1 | 3.12 | 4.88 | 39 |  |
| heads | one head (stairs, full ResNet-18) | cpu | 10.29 | 10.87 |  |  |
| backbone | resnet18_imagenet | cpu | 10.49 | 10.93 |  |  |
| backbone | resnet18_imagenet | dml1 | 6.27 | 6.68 | 55 |  |
| backbone | mobilenet_v3_small | cpu | 2.49 | 5.46 |  |  |
| backbone | mobilenet_v3_small | dml1 | 1.41 | 1.49 | 1 |  |
| backbone | mobilenet_v3_large | cpu | 4.11 | 5.47 |  |  |
| backbone | mobilenet_v3_large | dml1 | 1.81 | 1.94 | 1 |  |
| backbone | efficientnet_b0 | cpu | 8.11 | 11.32 |  |  |
| backbone | efficientnet_b0 | dml1 | 2.83 | 7.92 | 0 |  |
| backbone | dinov2_vits14 | cpu | 63.45 | 71.0 |  |  |
| backbone | dinov2_vits14 | dml1 | 9.42 | 20.19 | 90 |  |
| backbone | clip_vitb32 | cpu | 48.84 | 80.36 |  |  |
| backbone | clip_vitb32 | dml1 | 9.34 | 9.52 | 98 |  |

## Model variants alone (variants_charger_220930): ms per frame, one frame at a time

| group | variant | device | median ms | p90 ms | NVIDIA busy (max %) | note |
|---|---|---|---|---|---|---|
| pre | light_level (scratch, every 8th px) | cpu | 1.83 | 1.96 |  |  |
| pre | to_input (app: PIL + torchvision) | cpu | 8.14 | 11.31 |  |  |
| pre | fast_input (cv2.resize + NumPy) | cpu | 4.27 | 5.47 |  |  |
| pre | MJPG decode estimate (imdecode 720p q90) | cpu | 3.81 | 4.71 |  |  |
| pre | fast_input vs to_input: same top class | cpu | None | - |  | 120 of 120 head answers the same; largest probability change 0.045 |
| yolo | ultralytics-pt 640 (app = 640) | cpu | 52.4 | 79.65 |  |  |
| yolo | ultralytics-onnx 640 | cpu | 36.46 | 45.06 |  |  |
| yolo | ultralytics-openvino 640 | cpu | 26.08 | 36.87 |  |  |
| yolo | raw-onnx 640 | cpu | 45.17 | 58.0 |  |  |
| yolo | raw-onnx 640 | openvino | 41.46 | 57.65 |  |  |
| yolo | raw-onnx 640 | dml0 | 27.41 | 35.96 | 1 |  |
| yolo | raw-onnx 640 | dml1 | 15.28 | 17.65 | 38 |  |
| yolo | ultralytics-pt 416 (app = 640) | cpu | 39.34 | 89.72 |  |  |
| yolo | ultralytics-onnx 416 | cpu | 19.1 | 27.12 |  |  |
| yolo | ultralytics-openvino 416 | cpu | 23.21 | 111.81 |  |  |
| yolo | raw-onnx 416 | cpu | 21.07 | 32.9 |  |  |
| yolo | raw-onnx 416 | openvino | 25.11 | 54.07 |  |  |
| yolo | raw-onnx 416 | dml0 | 12.39 | 15.13 | 4 |  |
| yolo | raw-onnx 416 | dml1 | 8.65 | 10.77 | 41 |  |
| yolo | ultralytics-pt 320 (app = 640) | cpu | 28.5 | 72.38 |  |  |
| yolo | ultralytics-onnx 320 | cpu | 9.86 | 11.76 |  |  |
| yolo | ultralytics-openvino 320 | cpu | 14.37 | 30.42 |  |  |
| yolo | raw-onnx 320 | cpu | 15.24 | 26.78 |  |  |
| yolo | raw-onnx 320 | openvino | 17.17 | 118.0 |  |  |
| yolo | raw-onnx 320 | dml0 | 16.35 | 40.96 | 10 |  |
| yolo | raw-onnx 320 | dml1 | 12.74 | 18.46 | 93 |  |
| heads | both heads, separate | cpu | 59.9 | 97.54 |  |  |
| heads | both heads, separate | openvino | 29.95 | 59.16 |  |  |
| heads | both heads, separate | dml0 | 17.79 | 21.19 | 18 |  |
| heads | both heads, separate | dml1 | 7.58 | 10.06 | 41 |  |
| heads | both heads, shared | cpu | 59.06 | 89.39 |  |  |
| heads | both heads, shared | openvino | 46.74 | 123.05 |  |  |
| heads | both heads, shared | dml0 | 10.71 | 13.41 | 65 |  |
| heads | both heads, shared | dml1 | 4.7 | 22.74 | 100 |  |
| heads | one head (stairs, full ResNet-18) | cpu | 12.05 | 14.21 |  |  |
| backbone | resnet18_imagenet | cpu | 11.59 | 13.19 |  |  |
| backbone | resnet18_imagenet | openvino | 12.04 | 16.56 |  |  |
| backbone | resnet18_imagenet | dml0 | 6.04 | 7.57 | 7 |  |
| backbone | resnet18_imagenet | dml1 | 8.09 | 10.3 | 98 |  |
| backbone | mobilenet_v3_small | cpu | 3.78 | 8.89 |  |  |
| backbone | mobilenet_v3_small | openvino | 4.11 | 10.72 |  |  |
| backbone | mobilenet_v3_small | dml0 | 3.42 | 3.97 | 0 |  |
| backbone | mobilenet_v3_small | dml1 | 1.83 | 2.3 | 11 |  |
| backbone | mobilenet_v3_large | cpu | 4.39 | 4.95 |  |  |
| backbone | mobilenet_v3_large | openvino | 3.99 | 5.74 |  |  |
| backbone | mobilenet_v3_large | dml0 | 6.1 | 7.57 | 39 |  |
| backbone | mobilenet_v3_large | dml1 | 2.76 | 8.47 | 78 |  |
| backbone | efficientnet_b0 | cpu | 12.21 | 15.33 |  |  |
| backbone | efficientnet_b0 | openvino | 9.22 | 14.66 |  |  |
| backbone | efficientnet_b0 | dml0 | 10.71 | 13.29 | 6 |  |
| backbone | efficientnet_b0 | dml1 | 3.12 | 5.37 | 76 |  |
| backbone | dinov2_vits14 | cpu | 62.91 | 77.93 |  |  |
| backbone | dinov2_vits14 | openvino | 78.14 | 185.16 |  |  |
| backbone | dinov2_vits14 | dml0 | 42.81 | 54.56 | 67 |  |
| backbone | dinov2_vits14 | dml1 | 8.17 | 9.75 | 85 |  |
| backbone | clip_vitb32 | cpu | 63.02 | 79.62 |  |  |
| backbone | clip_vitb32 | openvino | 62.61 | 137.19 |  |  |
| backbone | clip_vitb32 | dml0 | 29.64 | 34.92 | 2 |  |
| backbone | clip_vitb32 | dml1 | 8.24 | 9.38 | 97 |  |

## ONNX Runtime thread spinning (spin_battery_080343; 08:03, battery 100%, CPU load before 12.7% (System Idle Process 83%, python.exe 3%); GPU P8, 6.26 W, 0 %, 210 MHz)

| sequence | median ms | p90 ms | n |
|---|---|---|---|
| one head alone (default) | 9.72 | 11.91 | 60 |
| both heads in turn (default) | 20.24 | 26.3 | 60 |
| both heads in turn (spinning off) | 23.32 | 25.58 | 60 |
| both heads in turn (4 threads each) | 32.03 | 35.38 | 60 |
| both heads in turn (spinning off, 4 threads each) | 39.19 | 41.02 | 60 |
| YOLO PyTorch 640 alone | 38.18 | 50.19 | 60 |
| app sequence YOLO -> stairs -> place (default) | 81.99 | 101.1 | 60 |
| app sequence YOLO -> stairs only (default) | 56.96 | 69.41 | 60 |
| app sequence YOLO -> stairs -> place (ORT spinning off) | 60.67 | 67.37 | 60 |
| app sequence YOLO -> stairs only (ORT spinning off) | 48.33 | 51.41 | 60 |

## ONNX Runtime thread spinning (spin_charger-interleaved_221349; 22:12, charger, CPU load before 39.5% (System Idle Process 56%, System 5%, python.exe 3%, Code.exe 3%); GPU P8, 6.20 W, 0 %, 210 MHz)

| sequence | median ms | p90 ms | n |
|---|---|---|---|
| one head alone (default) | 15.21 | 31.93 | 60 |
| both heads in turn (default) | 50.44 | 74.15 | 60 |
| both heads in turn (spinning off) | 26.6 | 30.53 | 60 |
| both heads in turn (4 threads each) | 36.14 | 46.91 | 60 |
| both heads in turn (spinning off, 4 threads each) | 34.99 | 40.62 | 60 |
| YOLO PyTorch 640 alone | 62.46 | 95.42 | 60 |
| app sequence YOLO -> stairs -> place (default) | 127.76 | 177.84 | 60 |
| app sequence YOLO -> stairs only (default) | 101.42 | 134.33 | 60 |
| app sequence YOLO -> stairs -> place (ORT spinning off) | 89.45 | 133.78 | 60 |
| app sequence YOLO -> stairs only (ORT spinning off) | 69.37 | 117.69 | 60 |

## ONNX Runtime thread spinning (spin_charger_221153; 22:10, charger, CPU load before 75.1% (System Idle Process 15%, System 5%, du.exe 4%, Code.exe 4%); GPU P3, 17.68 W, 0 %, 367 MHz)

| sequence | median ms | p90 ms | n |
|---|---|---|---|
| one head alone (default) | 11.69 | 13.55 | 60 |
| both heads in turn (default) | 54.74 | 80.47 | 60 |
| both heads in turn (spinning off) | 31.46 | 38.22 | 60 |
| both heads in turn (4 threads each) | 42.07 | 48.15 | 60 |
| both heads in turn (spinning off, 4 threads each) | 39.77 | 48.66 | 60 |
| YOLO PyTorch 640 alone | 67.87 | 205.9 | 60 |
| app sequence YOLO -> stairs -> place (default) | 187.9 | 370.33 | 60 |
| app sequence YOLO -> stairs only (default) | 226.48 | 499.37 | 60 |
| app sequence YOLO -> stairs -> place (ORT spinning off) | 110.86 | 194.4 | 60 |
| app sequence YOLO -> stairs only (ORT spinning off) | 119.11 | 196.88 | 60 |

## Both heads on the CPU, separate vs shared trunk, spinning off (heads_shared_vs_separate_battery_081843; 08:18, battery 74%, CPU load before 29.0% (System Idle Process 64%, python.exe 4%); GPU P3, 15.76 W, 6 %, 1485 MHz)

| heads | median ms | p90 ms | n |
|---|---|---|---|
| separate (spinning off) | 26.21 | 29.09 | 60 |
| shared (spinning off) | 17.57 | 22.76 | 60 |

## ONNX Runtime CUDA provider (cuda_battery_080526, onnxruntime-gpu 1.26.0, preload: ok; GPU after: P3, 24.15 W, 1987 MHz)

| model | CPU median ms | CUDA median ms | CUDA p90 ms | largest difference vs CPU | note |
|---|---|---|---|---|---|
| yolo11n 640x384 | 23.69 | 11.12 | 15.54 | 1.2139892578125 |  |
| yolo11n 320x192 | 7.15 | 11.43 | 14.91 | 0.3302764892578125 |  |
| one head (stairs full ResNet-18) | 11.92 | 2.75 | 3.17 | 0.0005539655685424805 |  |
| shared trunk (conv1..layer3) | 9.16 | 1.8 | 2.05 | 0.0010603666305541992 |  |

## ONNX Runtime CUDA provider (cuda_busy-check_213131, onnxruntime-gpu 1.26.0, preload: ok; GPU after: P0, 60.05 W, 1725 MHz)

| model | CPU median ms | CUDA median ms | CUDA p90 ms | largest difference vs CPU | note |
|---|---|---|---|---|---|
| yolo11n 640x384 | 51.21 | 198.71 | 272.48 | 0.0 |  |
| yolo11n 320x192 | 51.78 | 66.88 | 112.69 | 0.0 |  |
| one head (stairs full ResNet-18) | 64.56 | 128.14 | 210.0 | 0.0 |  |
| shared trunk (conv1..layer3) | 48.83 | 48.0 | 78.86 | 0.0 |  |

## ONNX Runtime CUDA provider (cuda_busy-cudnn91_213451, onnxruntime-gpu 1.26.0, preload: ok; GPU after: P0, 58.06 W, 1792 MHz)

| model | CPU median ms | CUDA median ms | CUDA p90 ms | largest difference vs CPU | note |
|---|---|---|---|---|---|
| yolo11n 640x384 | 70.45 | 20.52 | 28.72 | 1.2139892578125 |  |
| yolo11n 320x192 | 27.17 | 18.57 | 27.69 | 0.3302764892578125 |  |
| one head (stairs full ResNet-18) | 35.02 | 6.54 | 17.48 | 0.0005539655685424805 |  |
| shared trunk (conv1..layer3) | 33.9 | 1.93 | 11.58 | 0.0010603666305541992 |  |

## ONNX Runtime CUDA provider (cuda_charger_221417, onnxruntime-gpu 1.26.0, preload: ok; GPU after: P0, 26.70 W, 1987 MHz)

| model | CPU median ms | CUDA median ms | CUDA p90 ms | largest difference vs CPU | note |
|---|---|---|---|---|---|
| yolo11n 640x384 | 26.73 | 8.71 | 10.92 | 1.2139892578125 |  |
| yolo11n 320x192 | 7.74 | 9.77 | 11.37 | 0.3302764892578125 |  |
| one head (stairs full ResNet-18) | 11.31 | 3.41 | 3.82 | 0.0005539655685424805 |  |
| shared trunk (conv1..layer3) | 9.86 | 2.38 | 3.0 | 0.0010603666305541992 |  |

## Today's app, per stage (stages_battery_video_080627, source video, 211 frames)

| stage | mean ms | median ms | p90 ms |
|---|---|---|---|
| grab | 0.07 | 0.05 | 0.09 |
| retrieve | 2.75 | 2.61 | 3.63 |
| light | 2.57 | 2.46 | 2.91 |
| yolo | 82.18 | 61.37 | 118.75 |
| yolo_pre | 10.53 | 7.57 | 26.2 |
| yolo_infer | 69.69 | 50.82 | 94.92 |
| yolo_post | 1.04 | 0.78 | 1.59 |
| objects | 0.1 | 0.08 | 0.16 |
| heads_input | 10.98 | 10.24 | 12.0 |
| stairs | 33.59 | 16.4 | 81.23 |
| place | 33.61 | 24.66 | 58.44 |
| decide | 0.24 | 0.19 | 0.25 |
| draw | 3.88 | 3.54 | 4.99 |
| show | 17.61 | 16.69 | 20.57 |
| total | 187.58 | 147.07 | 298.31 |

FPS with both heads on every frame: **5.33**; with the app's place schedule (about once per second): **6.24**

## Today's app, per stage (stages_charger_video_221525, source video, 293 frames)

| stage | mean ms | median ms | p90 ms |
|---|---|---|---|
| grab | 0.07 | 0.05 | 0.09 |
| retrieve | 2.65 | 2.39 | 3.61 |
| light | 2.18 | 2.09 | 2.58 |
| yolo | 57.57 | 50.12 | 74.73 |
| yolo_pre | 2.74 | 1.8 | 4.6 |
| yolo_infer | 52.97 | 46.55 | 69.38 |
| yolo_post | 1.0 | 0.87 | 1.45 |
| objects | 0.13 | 0.09 | 0.3 |
| heads_input | 8.75 | 8.37 | 10.27 |
| stairs | 18.14 | 15.42 | 26.44 |
| place | 27.5 | 24.46 | 41.94 |
| decide | 0.21 | 0.18 | 0.24 |
| draw | 3.32 | 3.13 | 4.27 |
| show | 15.09 | 14.74 | 17.55 |
| total | 135.62 | 124.58 | 179.35 |

FPS with both heads on every frame: **7.37**; with the app's place schedule (about once per second): **8.94**

## Pipelines: camera FPS, display FPS, model answers per second, reaction

| run | mode | source | YOLO | heads | place every | camera FPS | display FPS | answers/s (yolo / stairs / place) | model pass ms (median) | frame age at answer ms (median) | reaction up / down (s) | CPU % | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bat_seq_app (video 30.0-70 s) | sequential | virtual | ultralytics-pt:640:cpu every 1 | separate cpu (app) | 1.0 s | 30.13 | 6.61 | 6.61 / 6.61 / 0.92 | 122.17 | 141.01 | 0.68 / 1.01 | 95.5 | battery |
| bat_thr_cpu_dinov2 (video 30.0-70 s) | threaded | virtual | raw-onnx:416:cpu every 1 | svm:dinov2_vits14 cpu (fast) | 0.0 s | 30.15 | 29.8 | 9.05 / 9.05 / 9.05 | 109.28 | 129.84 | 0.51 / 0.75 | 93.9 | battery |
| bat_thr_cpu_noyolo (video 30.0-70 s) | threaded | virtual | none every 1 | shared cpu (fast) | 0.0 s | 30.14 | 29.97 | 0.0 / 29.89 / 29.87 | 26.69 | 28.29 | 0.46 / 0.59 | 65.4 | battery |
| bat_thr_cpu_opt416 (video 30.0-70 s) | threaded | virtual | raw-onnx:416:cpu every 1 | shared cpu (fast) | 0.0 s | 30.54 | 29.59 | 15.77 / 15.74 / 15.74 | 60.8 | 80.54 | 0.52 / 0.71 | 97.1 | battery |
| bat_thr_cpu_places365 (video 30.0-70 s) | threaded | virtual | raw-onnx:416:cpu every 1 | svm:resnet18_places365 cpu (fast) | 0.0 s | 30.12 | 29.9 | 17.85 / 17.85 / 17.85 | 55.08 | 74.63 | 0.4 / 0.64 | 96.9 | battery |
| bat_thr_dml640 (video 30.0-70 s) | threaded | virtual | raw-onnx:640:dml1 every 1 | shared dml1 (fast) | 0.0 s | 30.42 | 29.85 | 29.57 / 29.55 / 29.55 | 31.01 | 33.0 | 0.48 / 0.6 | 77.3 | battery |
| bat_thr_dml_dinov2 (video 30.0-70 s) | threaded | virtual | raw-onnx:640:dml1 every 1 | svm:dinov2_vits14 dml1 (fast) | 0.0 s | 30.16 | 29.28 | 25.43 / 25.43 / 25.43 | 33.43 | 45.41 | 0.34 / 0.58 | 84.6 | battery |
| first_down_app (video 12.0-24 s) | sequential | virtual | ultralytics-pt:640:cpu every 1 | separate cpu (app) | 1.0 s | 30.38 | 10.24 | 10.24 / 10.24 / 1.0 | 74.11 | 95.59 | None / None | 87.8 | battery |
| first_down_dinov2_dml (video 12.0-24 s) | threaded | virtual | raw-onnx:640:dml1 every 1 | svm:dinov2_vits14 dml1 (fast) | 0.0 s | 30.5 | 27.5 | 18.0 / 17.92 / 17.92 | 42.73 | 64.98 | None / None | 85.8 | battery |
| first_down_places365_cpu (video 12.0-24 s) | threaded | virtual | raw-onnx:416:cpu every 1 | svm:resnet18_places365 cpu (fast) | 0.0 s | 30.41 | 28.33 | 16.67 / 16.58 / 16.58 | 54.18 | 75.29 | None / None | 93.0 | battery |
| seq_app (video 30.0-70 s) | sequential | virtual | ultralytics-pt:640:cpu every 1 | separate cpu (app) | 1.0 s | 30.16 | 10.32 | 10.32 / 10.32 / 0.95 | 80.85 | 96.27 | 0.58 / 0.66 | 91.9 | charger |
| seq_app_noyolo (video 30.0-70 s) | sequential | virtual | none every 1 | separate cpu (app) | 1.0 s | 30.11 | 28.23 | 0.0 / 28.23 / 1.0 | 21.02 | 36.45 | 0.5 / 0.62 | 99.5 | charger |
| seq_cpu_opt416 (video 30.0-70 s) | sequential | virtual | raw-onnx:416:cpu every 1 | shared cpu (fast) | 0.0 s | 30.16 | 14.26 | 14.26 / 14.26 / 14.26 | 49.39 | 69.22 | 0.51 / 0.62 | 89.5 | charger |
| thr_app (video 30.0-70 s) | threaded | virtual | ultralytics-pt:640:cpu every 1 | separate cpu (app) | 1.0 s | 30.07 | 29.7 | 8.32 / 8.32 / 0.92 | 87.17 | 106.59 | 0.53 / 0.93 | 92.3 | charger |
| thr_cpu_416_every3 (video 30.0-70 s) | threaded | virtual | raw-onnx:416:cpu every 3 | shared cpu (fast) | 0.0 s | 30.12 | 29.62 | 8.57 / 25.65 / 25.65 | 30.12 | 50.66 | 0.63 / 0.65 | 94.9 | charger |
| thr_cpu_noyolo (video 30.0-70 s) | threaded | virtual | none every 1 | shared cpu (fast) | 0.0 s | 30.12 | 29.42 | 0.0 / 28.67 / 28.67 | 26.68 | 29.09 | 0.49 / 0.63 | 71.5 | charger |
| thr_cpu_opt320 (video 30.0-70 s) | threaded | virtual | raw-onnx:320:cpu every 1 | shared cpu (fast) | 0.0 s | 30.12 | 29.79 | 23.6 / 23.6 / 23.6 | 40.41 | 59.7 | 0.47 / 0.61 | 90.1 | charger |
| thr_cpu_opt416 (video 30.0-70 s) | threaded | virtual | raw-onnx:416:cpu every 1 | shared cpu (fast) | 0.0 s | 30.15 | 29.85 | 19.75 / 19.72 / 19.72 | 48.62 | 68.1 | 0.49 / 0.65 | 89.1 | charger |
| thr_dml640 (video 30.0-70 s) | threaded | virtual | raw-onnx:640:dml1 every 1 | shared dml1 (fast) | 0.0 s | 30.3 | 29.72 | 26.07 / 26.07 / 26.07 | 29.43 | 33.08 | 0.49 / 0.63 | 93.5 | charger |

What each run said (video time in s: message; candidates `svm:<backbone>` use their own speak thresholds from their 5-fold CV):

- bat_seq_app: 30.58 chair ahead; 36.68 stairs going up; 46.38 bathroom; 64.01 stairs going down; 66.77 person ahead
- bat_thr_cpu_dinov2: 30.51 chair ahead; 32.56 office; 36.51 stairs going up; 38.59 corridor; 45.3 bathroom; 57.35 elevator; 63.3 corridor; 63.75 stairs going down; 66.64 person ahead; 69.19 elevator
- bat_thr_cpu_noyolo: 32.23 office; 36.46 stairs going up; 44.76 bathroom; 63.59 stairs going down
- bat_thr_cpu_opt416: 30.92 chair ahead; 32.96 office; 36.52 stairs going up; 44.87 bathroom; 63.71 stairs going down; 66.51 person ahead
- bat_thr_cpu_places365: 30.3 chair ahead; 36.4 stairs going up; 45.19 bathroom; 63.64 stairs going down; 65.7 corridor; 67.71 person ahead
- bat_thr_dml640: 30.8 chair ahead; 32.83 office; 36.48 stairs going up; 44.83 bathroom; 63.6 stairs going down; 66.44 person ahead
- bat_thr_dml_dinov2: 30.54 chair ahead; 32.57 office; 36.34 stairs going up; 38.38 corridor; 45.04 bathroom; 57.28 elevator; 63.26 corridor; 63.58 stairs going down; 66.5 person ahead; 69.37 elevator
- first_down_app: 15.68 corridor; 18.73 stairs going up; 21.63 chair ahead
- first_down_dinov2_dml: 14.66 corridor; 18.62 stairs going down; 21.56 chair ahead
- first_down_places365_cpu: 14.36 corridor; 16.38 stairs going up; 21.14 bathroom; 23.88 classroom
- seq_app: 31.11 chair ahead; 36.58 stairs going up; 44.51 bathroom; 63.27 corridor; 63.66 stairs going down; 66.53 person ahead
- seq_app_noyolo: 36.5 stairs going up; 44.39 bathroom; 63.62 stairs going down
- seq_cpu_opt416: 30.63 chair ahead; 32.69 office; 36.51 stairs going up; 44.84 bathroom; 63.62 stairs going down; 66.47 person ahead
- thr_app: 30.5 chair ahead; 36.53 stairs going up; 44.97 bathroom; 63.93 stairs going down; 66.54 person ahead
- thr_cpu_416_every3: 30.33 chair ahead; 32.36 office; 36.63 stairs going up; 44.81 bathroom; 63.65 stairs going down; 66.52 person ahead
- thr_cpu_noyolo: 32.23 office; 36.49 stairs going up; 44.79 bathroom; 63.63 stairs going down
- thr_cpu_opt320: 30.25 chair ahead; 32.28 office; 36.47 stairs going up; 44.81 bathroom; 63.61 stairs going down; 66.47 person ahead
- thr_cpu_opt416: 30.29 chair ahead; 32.31 office; 36.49 stairs going up; 44.87 bathroom; 63.65 stairs going down; 66.51 person ahead
- thr_dml640: 30.6 chair ahead; 32.6 office; 36.49 stairs going up; 44.81 bathroom; 63.63 stairs going down; 66.43 person ahead

## Voice (voice_silent_081206)

| message | engine start ms | until speech starts ms | whole message ms |
|---|---|---|---|
| stairs going down | 874.4 | 874.4 | 3195.7 |
| stairs going up | 74.2 | 74.2 | 1799.8 |
| chair ahead | 65.4 | 65.5 | 1481.5 |
| corridor | 64.6 | 64.6 | 1331.1 |
| stairs going down | 61.9 | 61.9 | 1882.4 |

## YOLO11n input size vs accuracy (COCO val2017, 5000 photos, the app's 15 classes)

| imgsz | AP 50-95 | AP50 | AP small | AP medium | AP large | AR100 | recall of LARGE objects at conf 0.6 |
|---|---|---|---|---|---|---|---|
| 640 | 0.3986 | 0.5584 | 0.1613 | 0.4139 | 0.6012 | 0.5773 | 0.6013 |
| 416 | 0.3503 | 0.4931 | 0.0852 | 0.3512 | 0.595 | 0.5076 | 0.5781 |
| 320 | 0.3098 | 0.436 | 0.045 | 0.2857 | 0.5738 | 0.4543 | 0.5423 |

## Frozen backbone + SVM, 5-fold cross-validation (stairs; the folds of 22_choose_model.py)

| backbone | features | accuracy | macro F1 | QU accuracy | QU macro F1 | QU recall per class | QU said right (at its own 0.95 thresholds) / real |
|---|---|---|---|---|---|---|---|
| resnet18_imagenet | 512 | 0.88 | 0.8367 | 0.7281 | 0.7043 | {'up': 0.7027, 'down': 0.5, 'none': 0.9111} | up 13/37, down 0/32 |
| resnet18_places365 | 512 | 0.9419 | 0.922 | 0.886 | 0.876 | {'up': 0.7297, 'down': 0.9375, 'none': 0.9778} | up 27/37, down 19/32 |
| mobilenet_v3_small | 576 | 0.91 | 0.886 | 0.7719 | 0.7552 | {'up': 0.6486, 'down': 0.6875, 'none': 0.9333} | up 13/37, down 4/32 |
| mobilenet_v3_large | 960 | 0.9003 | 0.8708 | 0.8158 | 0.8065 | {'up': 0.8378, 'down': 0.6875, 'none': 0.8889} | up 14/37, down 4/32 |
| efficientnet_b0 | 1280 | 0.9245 | 0.9002 | 0.8596 | 0.8464 | {'up': 0.8919, 'down': 0.6875, 'none': 0.9556} | up 19/37, down 13/32 |
| dinov2_vits14 | 384 | 0.9652 | 0.9537 | 1.0 | 1.0 | {'up': 1.0, 'down': 1.0, 'none': 1.0} | up 37/37, down 32/32 |
| clip_vitb32 | 512 | 0.9429 | 0.92 | 0.9298 | 0.9226 | {'up': 0.8649, 'down': 0.9062, 'none': 1.0} | up 30/37, down 20/32 |

## Frozen backbone + SVM, 5-fold cross-validation (place; the folds of 22_choose_model.py)

| backbone | features | accuracy | macro F1 | QU accuracy | QU macro F1 | QU recall per class | QU said right (at its own 0.95 thresholds) / real |
|---|---|---|---|---|---|---|---|
| resnet18_imagenet | 512 | 0.8385 | 0.8336 | 0.625 | 0.7283 | {'corridor': 0.9167, 'elevator': 0.0, 'classroom': 0.3333, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 14/24, elevator 0/0, classroom 4/24, office 0/0, bathroom 0/0 |
| resnet18_places365 | 512 | 0.9229 | 0.9165 | 0.7292 | 0.8296 | {'corridor': 0.9167, 'elevator': 0.0, 'classroom': 0.5417, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 22/24, elevator 0/0, classroom 13/24, office 0/0, bathroom 0/0 |
| mobilenet_v3_small | 576 | 0.8465 | 0.8354 | 0.7083 | 0.8014 | {'corridor': 0.9167, 'elevator': 0.0, 'classroom': 0.5, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 13/24, elevator 0/0, classroom 0/24, office 0/0, bathroom 0/0 |
| mobilenet_v3_large | 960 | 0.8575 | 0.8553 | 0.7292 | 0.8419 | {'corridor': 0.7917, 'elevator': 0.0, 'classroom': 0.6667, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 8/24, elevator 0/0, classroom 2/24, office 0/0, bathroom 0/0 |
| efficientnet_b0 | 1280 | 0.8887 | 0.8866 | 0.7083 | 0.818 | {'corridor': 0.875, 'elevator': 0.0, 'classroom': 0.5417, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 17/24, elevator 0/0, classroom 0/24, office 0/0, bathroom 0/0 |
| dinov2_vits14 | 384 | 0.9513 | 0.9492 | 0.8542 | 0.9179 | {'corridor': 0.9583, 'elevator': 0.0, 'classroom': 0.75, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 23/24, elevator 0/0, classroom 18/24, office 0/0, bathroom 0/0 |
| clip_vitb32 | 512 | 0.9593 | 0.9587 | 0.8542 | 0.9146 | {'corridor': 1.0, 'elevator': 0.0, 'classroom': 0.7083, 'office': 0.0, 'bathroom': 0.0, 'other': 0.0} | corridor 24/24, elevator 0/0, classroom 17/24, office 0/0, bathroom 0/0 |

## Speak thresholds at precision 0.85 / 0.90 / 0.95 (today's models, held-out photos of the 5-fold CV)

| class | target | threshold | all: real / said right / missed (silent + as other) / false alarms / precision | QU: real / said right / missed / false alarms / precision |
|---|---|---|---|---|
| stairs/up | 0.85 | 0.0 | 431 / 379 / 52 (31 + 21) / 28 / 0.9312 | 37 / 24 / 13 (4 + 9) / 2 / 0.9231 |
| stairs/up | 0.9 | 0.0 | 431 / 379 / 52 (42 + 10) / 28 / 0.9312 | 37 / 24 / 13 (8 + 5) / 2 / 0.9231 |
| stairs/up | 0.95 | 0.758 | 431 / 347 / 84 (79 + 5) / 18 / 0.9507 | 37 / 20 / 17 (13 + 4) / 2 / 0.9091 |
| stairs/down | 0.85 | 0.762 | 166 / 127 / 39 (17 + 22) / 22 / 0.8523 | 32 / 24 / 8 (6 + 2) / 9 / 0.7273 |
| stairs/down | 0.9 | 0.929 | 166 / 106 / 60 (38 + 22) / 10 / 0.9138 | 32 / 18 / 14 (12 + 2) / 5 / 0.7826 |
| stairs/down | 0.95 | 0.96 | 166 / 100 / 66 (52 + 14) / 5 / 0.9524 | 32 / 16 / 16 (14 + 2) / 4 / 0.8 |
| place/corridor | 0.85 | 0.0 | 303 / 279 / 24 (14 + 10) / 40 / 0.8746 | 24 / 21 / 3 (1 + 2) / 0 / 1.0 |
| place/corridor | 0.9 | 0.577 | 303 / 275 / 28 (20 + 8) / 30 / 0.9016 | 24 / 19 / 5 (4 + 1) / 0 / 1.0 |
| place/corridor | 0.95 | 0.893 | 303 / 251 / 52 (47 + 5) / 13 / 0.9508 | 24 / 13 / 11 (11 + 0) / 0 / 1.0 |
| place/elevator | 0.85 | 0.0 | 83 / 69 / 14 (3 + 11) / 11 / 0.8625 | 0 / 0 / 0 (0 + 0) / 2 / 0.0 |
| place/elevator | 0.9 | 0.536 | 83 / 68 / 15 (5 + 10) / 7 / 0.9067 | 0 / 0 / 0 (0 + 0) / 1 / 0.0 |
| place/elevator | 0.95 | 0.886 | 83 / 57 / 26 (21 + 5) / 3 / 0.95 | 0 / 0 / 0 (0 + 0) / 0 / None |
| place/classroom | 0.85 | 0.0 | 251 / 207 / 44 (25 + 19) / 24 / 0.8961 | 24 / 14 / 10 (0 + 10) / 0 / 1.0 |
| place/classroom | 0.9 | 0.283 | 251 / 207 / 44 (33 + 11) / 23 / 0.9 | 24 / 14 / 10 (3 + 7) / 0 / 1.0 |
| place/classroom | 0.95 | 0.805 | 251 / 185 / 66 (62 + 4) / 9 / 0.9536 | 24 / 14 / 10 (6 + 4) / 0 / 1.0 |
| place/office | 0.85 | 0.643 | 217 / 155 / 62 (39 + 23) / 27 / 0.8516 | 0 / 0 / 0 (0 + 0) / 10 / 0.0 |
| place/office | 0.9 | 0.908 | 217 / 114 / 103 (82 + 21) / 12 / 0.9048 | 0 / 0 / 0 (0 + 0) / 7 / 0.0 |
| place/office | 0.95 | 0.974 | 217 / 79 / 138 (124 + 14) / 4 / 0.9518 | 0 / 0 / 0 (0 + 0) / 4 / 0.0 |
| place/bathroom | 0.85 | 0.0 | 247 / 227 / 20 (9 + 11) / 12 / 0.9498 | 0 / 0 / 0 (0 + 0) / 0 / None |
| place/bathroom | 0.9 | 0.0 | 247 / 227 / 20 (14 + 6) / 12 / 0.9498 | 0 / 0 / 0 (0 + 0) / 0 / None |
| place/bathroom | 0.95 | 0.345 | 247 / 226 / 21 (19 + 2) / 11 / 0.9536 | 0 / 0 / 0 (0 + 0) / 0 / None |

Test video (72 s), the app's decide() replayed with these thresholds:

| thresholds | messages | per minute | kinds | when (frame: message) |
|---|---|---|---|---|
| target 0.85 | 21 | 17.5 | {'place': 14, 'stairs going up': 2, 'obstacle': 4, 'stairs going down': 1} | 23: elevator; 60: corridor; 91: elevator; 151: corridor; 184: stairs going up; 210: bathroom; 230: chair ahead; 250: classroom; 276: person ahead; 304: office; 330: chair ahead; 361: corridor; 381: stairs going up; 401: office; 448: bathroom; 570: elevator; 629: corridor; 636: stairs going down; 665: person ahead; 689: elevator; 720: corridor |
| target 0.9 | 19 | 15.8 | {'place': 12, 'stairs going up': 2, 'obstacle': 4, 'stairs going down': 1} | 23: elevator; 62: corridor; 91: elevator; 152: corridor; 184: stairs going up; 210: bathroom; 230: chair ahead; 250: classroom; 276: person ahead; 309: office; 330: chair ahead; 362: corridor; 382: stairs going up; 448: bathroom; 571: elevator; 632: corridor; 637: stairs going down; 665: person ahead; 691: elevator |
| target 0.95 | 13 | 10.8 | {'place': 6, 'stairs going up': 2, 'obstacle': 4, 'stairs going down': 1} | 23: elevator; 158: corridor; 187: stairs going up; 210: bathroom; 230: chair ahead; 250: classroom; 276: person ahead; 310: office; 330: chair ahead; 366: stairs going up; 448: bathroom; 637: stairs going down; 665: person ahead |
| config/app.yaml now | 13 | 10.8 | {'place': 6, 'stairs going up': 2, 'obstacle': 4, 'stairs going down': 1} | 23: elevator; 158: corridor; 187: stairs going up; 210: bathroom; 230: chair ahead; 250: classroom; 276: person ahead; 310: office; 330: chair ahead; 366: stairs going up; 448: bathroom; 637: stairs going down; 665: person ahead |
| down at 0.85, the rest at 0.95 | 13 | 10.8 | {'place': 6, 'stairs going up': 2, 'obstacle': 4, 'stairs going down': 1} | 23: elevator; 158: corridor; 187: stairs going up; 210: bathroom; 230: chair ahead; 250: classroom; 276: person ahead; 310: office; 330: chair ahead; 366: stairs going up; 448: bathroom; 636: stairs going down; 665: person ahead |
| down at 0.9, the rest at 0.95 | 13 | 10.8 | {'place': 6, 'stairs going up': 2, 'obstacle': 4, 'stairs going down': 1} | 23: elevator; 158: corridor; 187: stairs going up; 210: bathroom; 230: chair ahead; 250: classroom; 276: person ahead; 310: office; 330: chair ahead; 366: stairs going up; 448: bathroom; 637: stairs going down; 665: person ahead |

## Speak thresholds for the candidate dinov2_vits14 + SVM (held-out photos of the 5-fold CV)

| class / target | threshold | all: real / said right / false alarms / precision | QU: real / said right / false alarms |
|---|---|---|---|
| stairs/up/0.85 | 0.0 | 431 / 414 / 14 / 0.9673 | 37 / 37 / 0 |
| stairs/up/0.9 | 0.0 | 431 / 414 / 14 / 0.9673 | 37 / 37 / 0 |
| stairs/up/0.95 | 0.0 | 431 / 414 / 14 / 0.9673 | 37 / 37 / 0 |
| stairs/down/0.85 | 0.0 | 166 / 148 / 11 / 0.9308 | 32 / 32 / 0 |
| stairs/down/0.9 | 0.0 | 166 / 148 / 11 / 0.9308 | 32 / 32 / 0 |
| stairs/down/0.95 | 0.687 | 166 / 146 / 7 / 0.9542 | 32 / 32 / 0 |
| place/corridor/0.85 | 0.0 | 303 / 295 / 13 / 0.9578 | 24 / 23 / 0 |
| place/corridor/0.9 | 0.0 | 303 / 295 / 13 / 0.9578 | 24 / 23 / 0 |
| place/corridor/0.95 | 0.0 | 303 / 295 / 13 / 0.9578 | 24 / 23 / 0 |
| place/elevator/0.85 | 0.0 | 83 / 75 / 2 / 0.974 | 0 / 0 / 0 |
| place/elevator/0.9 | 0.0 | 83 / 75 / 2 / 0.974 | 0 / 0 / 0 |
| place/elevator/0.95 | 0.0 | 83 / 75 / 2 / 0.974 | 0 / 0 / 0 |
| place/classroom/0.85 | 0.0 | 251 / 240 / 11 / 0.9562 | 24 / 18 / 0 |
| place/classroom/0.9 | 0.0 | 251 / 240 / 11 / 0.9562 | 24 / 18 / 0 |
| place/classroom/0.95 | 0.0 | 251 / 240 / 11 / 0.9562 | 24 / 18 / 0 |
| place/office/0.85 | 0.0 | 217 / 201 / 17 / 0.922 | 0 / 0 / 6 |
| place/office/0.9 | 0.0 | 217 / 201 / 17 / 0.922 | 0 / 0 / 6 |
| place/office/0.95 | 0.663 | 217 / 160 / 8 / 0.9524 | 0 / 0 / 4 |
| place/bathroom/0.85 | 0.0 | 247 / 243 / 1 / 0.9959 | 0 / 0 / 0 |
| place/bathroom/0.9 | 0.0 | 247 / 243 / 1 / 0.9959 | 0 / 0 / 0 |
| place/bathroom/0.95 | 0.0 | 247 / 243 / 1 / 0.9959 | 0 / 0 / 0 |

## Frozen backbone + SVM judged on the test sets (NOT used for choosing; SVM trained on train, kernel / C chosen on val, speak thresholds from the 5-fold CV)

| head | backbone | test set | photos | accuracy | recall per class | voice: said right | voice: false |
|---|---|---|---|---|---|---|---|
| stairs | resnet18_imagenet | public test | 102 | 0.951 | up 39 of 43, down 14 of 15, none 44 of 44 | up 22 of 43, down 0 of 15 | up 0, down 0 |
| stairs | resnet18_imagenet | QU test | 119 | 0.882 | up 21 of 22, down 10 of 23, none 74 of 74 | up 8 of 22, down 0 of 23 | up 2, down 0 |
| stairs | resnet18_places365 | public test | 102 | 0.941 | up 39 of 43, down 14 of 15, none 43 of 44 | up 39 of 43, down 14 of 15 | up 1, down 1 |
| stairs | resnet18_places365 | QU test | 119 | 0.958 | up 20 of 22, down 20 of 23, none 74 of 74 | up 20 of 22, down 11 of 23 | up 2, down 1 |
| stairs | dinov2_vits14 | public test | 102 | 0.980 | up 42 of 43, down 15 of 15, none 43 of 44 | up 42 of 43, down 15 of 15 | up 0, down 2 |
| stairs | dinov2_vits14 | QU test | 119 | 0.975 | up 21 of 22, down 21 of 23, none 74 of 74 | up 21 of 22, down 21 of 23 | up 0, down 1 |
| stairs | clip_vitb32 | public test | 102 | 0.961 | up 42 of 43, down 13 of 15, none 43 of 44 | up 39 of 43, down 12 of 15 | up 2, down 0 |
| stairs | clip_vitb32 | QU test | 119 | 0.966 | up 22 of 22, down 19 of 23, none 74 of 74 | up 21 of 22, down 14 of 23 | up 0, down 0 |
| place | resnet18_imagenet | public test | 148 | 0.858 | corridor 27 of 31, elevator 9 of 9, classroom 21 of 26, office 22 of 24, bathroom 25 of 28, other 23 of 30 | corridor 23 of 31, elevator 4 of 9, classroom 14 of 26, office 1 of 24, bathroom 24 of 28 | corridor 2, elevator 0, classroom 2, office 0, bathroom 0 |
| place | resnet18_imagenet | QU test | 82 | 0.707 | corridor 23 of 26, elevator 0 of 2, classroom 28 of 38, office 0 of 0, bathroom 7 of 16, other 0 of 0 | corridor 19 of 26, elevator 0 of 2, classroom 20 of 38, office 0 of 0, bathroom 6 of 16 | corridor 5, elevator 0, classroom 0, office 0, bathroom 0 |
| place | resnet18_places365 | public test | 148 | 0.892 | corridor 25 of 31, elevator 9 of 9, classroom 25 of 26, office 21 of 24, bathroom 26 of 28, other 26 of 30 | corridor 25 of 31, elevator 6 of 9, classroom 25 of 26, office 4 of 24, bathroom 26 of 28 | corridor 3, elevator 0, classroom 2, office 0, bathroom 1 |
| place | resnet18_places365 | QU test | 82 | 0.878 | corridor 25 of 26, elevator 1 of 2, classroom 36 of 38, office 0 of 0, bathroom 10 of 16, other 0 of 0 | corridor 25 of 26, elevator 0 of 2, classroom 36 of 38, office 0 of 0, bathroom 10 of 16 | corridor 6, elevator 0, classroom 0, office 0, bathroom 0 |
| place | dinov2_vits14 | public test | 148 | 0.939 | corridor 28 of 31, elevator 9 of 9, classroom 26 of 26, office 21 of 24, bathroom 27 of 28, other 28 of 30 | corridor 28 of 31, elevator 9 of 9, classroom 26 of 26, office 19 of 24, bathroom 27 of 28 | corridor 1, elevator 0, classroom 4, office 0, bathroom 0 |
| place | dinov2_vits14 | QU test | 82 | 0.915 | corridor 26 of 26, elevator 0 of 2, classroom 38 of 38, office 0 of 0, bathroom 11 of 16, other 0 of 0 | corridor 26 of 26, elevator 0 of 2, classroom 38 of 38, office 0 of 0, bathroom 11 of 16 | corridor 4, elevator 3, classroom 0, office 0, bathroom 0 |
| place | clip_vitb32 | public test | 148 | 0.960 | corridor 30 of 31, elevator 9 of 9, classroom 26 of 26, office 23 of 24, bathroom 27 of 28, other 27 of 30 | corridor 30 of 31, elevator 9 of 9, classroom 26 of 26, office 23 of 24, bathroom 27 of 28 | corridor 3, elevator 0, classroom 2, office 0, bathroom 0 |
| place | clip_vitb32 | QU test | 82 | 0.939 | corridor 26 of 26, elevator 0 of 2, classroom 38 of 38, office 0 of 0, bathroom 13 of 16, other 0 of 0 | corridor 26 of 26, elevator 0 of 2, classroom 38 of 38, office 0 of 0, bathroom 13 of 16 | corridor 3, elevator 1, classroom 0, office 0, bathroom 0 |
