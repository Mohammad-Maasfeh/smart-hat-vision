# Step 1: setup and benchmark

Goal: everything installed, the camera works, the ready detector runs live, and we know the speed.
Follow CLAUDE.md. Use the laptop's built-in camera until the USB webcam arrives.

1. `git init` if not done. Create a venv in `.venv`. Write `requirements.txt` and install:
   - torch + torchvision **with CUDA** (current CUDA wheel from https://pytorch.org matching the
     driver; check with `nvidia-smi`). Print `torch.cuda.is_available()` and the GPU name
     (should be RTX 3050 Ti Laptop GPU). If CUDA fails, explain why and continue on CPU.
   - ultralytics, opencv-python, numpy, scikit-learn, scikit-image, pillow, imagehash, pyyaml,
     matplotlib, tqdm, pyttsx3, onnx, onnxruntime, huggingface_hub
   Add `.gitignore` for `.venv/`, `models/`, `data/raw/`, `data/processed/`. Print all versions.

2. Create `config/app.yaml` with: camera_index (0), width 1280, height 720, yolo_model (yolo11n.pt),
   yolo_conf 0.5, the list of kept COCO classes (person, bicycle, car, motorcycle, bus, truck, bench,
   chair, couch, dining table, dog, potted plant, traffic light, stop sign, fire hydrant),
   stairs_every_n_frames 3, place_every_n_frames 10, stable_k 3, stable_n 5, repeat_block_s 3.

3. `scripts/01_camera_test.py`: try camera indexes 0 to 4 and report which open. Open the index from
   config, request 1280x720, print the REAL resolution the camera gives, show a live preview, print
   capture FPS over 100 frames, save one frame to `results/camera_test.jpg`. `q` quits.

4. `scripts/02_yolo_live.py`: live webcam + YOLO11n on the GPU (CPU fallback), boxes drawn.
   - keep only the classes from config
   - position from the box centre x: left third "front-left", middle "ahead", right third "front-right"
   - print one line per frame like `chair ahead, person front-left`
   - speak only the nearest object (biggest box), never the same label within 3 s, speech in a
     background thread so the video never freezes
   - FPS on screen; average inference time over 100 frames

5. `scripts/03_resnet_speed.py`: torchvision ResNet-18 (ImageNet weights), 50 webcam frames,
   224x224, ImageNet normalisation, output the 512 global-average-pool features. Report ms per
   frame on GPU and on CPU.

6. `results/benchmark.md`: CPU, GPU, RAM, versions, CUDA status, camera real resolution and FPS,
   YOLO11n ms/frame on GPU and CPU, ResNet-18 ms/frame on GPU and CPU, estimated overall FPS with
   the schedule in config (YOLO every frame, stairs every 3rd, place every 10th). End with a short
   verdict (target: 5 FPS or more overall).

Run the scripts yourself where possible, then show me `results/benchmark.md`.
