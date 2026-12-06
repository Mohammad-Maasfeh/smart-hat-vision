# GPU options

**Decision (2026-11-03): we train on the CPU for now; Smart App Control stays on.**

Why: Windows **Smart App Control** (Windows Security -> App & browser control) only lets unsigned
files run if Microsoft already trusts them. PyTorch's CUDA file `torch_cuda.dll` is unsigned and
blocked (`OSError: [WinError 4551] An Application Control policy has blocked this file`), in both
torch 2.14.1+cu126 and 2.7.1+cu126. The GPU and driver (546.30, CUDA 12.3) are fine. Smart App
Control has no "allow this file" list, so it is all or nothing. Details: the benchmark of 2026-11-03
(removed at the v1.0 cleanup, still in git: `git show 029da42:results/benchmark.md`).

**The live app on the GPU (2026-11-17), optional: DirectML.** The app runs its networks (YOLO11n, DINOv2) with
onnxruntime. On Windows `requirements.txt` installs `onnxruntime-directml`, which can use any DirectX 12 GPU and
works with Smart App Control ON (Microsoft-signed files; no CUDA, no PyTorch). `device` in `config/app.yaml`:
`auto` (the GPU when there is one, else the CPU), `cpu`, or `gpu`; `gpu_index: 1` = the NVIDIA RTX 3050 Ti
(0 = the AMD graphics inside the CPU, about 4 times slower). Measured (`tests/test_app.py device`, charger):
YOLO + DINOv2 + both SVMs 94 ms per frame on the CPU, 19 ms on the GPU, the same answers (difference 5e-7). A GPU
that fails at the start or while running: the app goes on with the CPU and shows "GPU FAILED". Linux and the
Raspberry Pi get the normal `onnxruntime` (CPU only). Training stays on the CPU (PyTorch CUDA is still blocked).
Microsoft keeps DirectML in maintenance only (1.24.4 is the last release); the CPU path always works.

## The 3 options (for training)

| Option | What it means | For | Against |
|---|---|---|---|
| 1. Turn Smart App Control off | GPU training on Windows, everything else unchanged | simplest; fastest training | less protection against unknown programs (Defender antivirus stays on); on some Windows versions it cannot be switched on again without resetting Windows (read the warning on the settings page) |
| 2. CPU (**chosen**) | train with the CPU build of torch that is installed now | nothing to change; the live app already runs at about 10 FPS on the CPU | fine-tuning is slower, so we freeze most of the network (rule below) |
| 3. WSL2 (Linux inside Windows) | train in Ubuntu on the GPU; the live app stays on Windows | GPU without turning anything off (Smart App Control does not check Linux programs) | more setup; a second Python environment; paths differ (`/mnt/d/...`) |

## Switching to the GPU later

Option 1, in PowerShell in the project folder, after turning Smart App Control off:

    .venv\Scripts\python -m pip uninstall -y torch torchvision
    .venv\Scripts\python -m pip install --no-cache-dir torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
    .venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

Expected: `True NVIDIA GeForce RTX 3050 Ti Laptop GPU`. Then change the two torch lines in
`requirements.txt` to the `+cu126` versions and re-run `python scripts/4_demo_and_tools/00_setup_check.py` (it shows the torch
device); the training scripts then use the GPU by themselves.
Why cu126: the driver supports CUDA 12.3; cu12x builds run on any CUDA 12 driver, cu130 builds need a
newer driver. (Not tested here, because Smart App Control blocked it.)

Option 3 (sketch, not tested). Once, in PowerShell: `wsl --install -d Ubuntu-24.04`, restart. Then in Ubuntu:

    cd /mnt/c/<path to>/ComputerVisionProject
    python3 -m venv ~/venv-smarthat && source ~/venv-smarthat/bin/activate
    pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
    grep -v "^torch" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt
    python -c "import torch; print(torch.cuda.is_available())"

Inside WSL, D: is `/mnt/d/`: MIT is at `/mnt/d/<folder>/mit_indoor67` (set `mit_dir` to that when training there).

## Rule for the training (while we are on the CPU)

1. **SVM baseline first** (frozen ResNet-18 features, cached once). It is cheap on the CPU.
2. **Fine-tuning: freeze everything except `layer4` and the last layer (`fc`).** The early layers
   keep their ImageNet weights; only the last block and our new classifier learn.
3. **Time ONE epoch before running the rest.** Run 1 epoch, print how long it took, multiply by the
   planned number of epochs, and only then start the full run (with the laptop plugged in).
