# GPU options

**Decision (2026-11-03): we train on the CPU for now; Smart App Control stays on.**

Why: Windows **Smart App Control** (Windows Security -> App & browser control) only lets unsigned
files run if Microsoft already trusts them. PyTorch's CUDA file `torch_cuda.dll` is unsigned and
blocked (`OSError: [WinError 4551] An Application Control policy has blocked this file`), in both
torch 2.14.1+cu126 and 2.7.1+cu126. The GPU and driver (546.30, CUDA 12.3) are fine. Smart App
Control has no "allow this file" list, so it is all or nothing. Details: results/benchmark.md.

## The 3 options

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
`requirements.txt` to the `+cu126` versions and re-run `python scripts/00_setup_check.py`,
`scripts/02_yolo_live.py` and `scripts/03_resnet_speed.py` for GPU numbers.
Why cu126: the driver supports CUDA 12.3; cu12x builds run on any CUDA 12 driver, cu130 builds need a
newer driver. (Not tested here, because Smart App Control blocked it.)

Option 3 (sketch, not tested). Once, in PowerShell: `wsl --install -d Ubuntu-24.04`, restart. Then in Ubuntu:

    cd /mnt/c/<path to>/ComputerVisionProject
    python3 -m venv ~/venv-smarthat && source ~/venv-smarthat/bin/activate
    pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
    grep -v "^torch" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt
    python -c "import torch; print(torch.cuda.is_available())"

Inside WSL, MIT is at `/mnt/d/<folder>/mit_indoor67` (set `mit_dir` to that when training there).

## Rule for step 3 (while we are on the CPU)

1. **SVM baseline first** (frozen ResNet-18 features, cached once). It is cheap on the CPU.
2. **Fine-tuning: freeze everything except `layer4` and the last layer (`fc`).** The early layers
   keep their ImageNet weights; only the last block and our new classifier learn.
3. **Time ONE epoch before running the rest.** Run 1 epoch, print how long it took, multiply by the
   planned number of epochs, and only then start the full run (with the laptop plugged in).
