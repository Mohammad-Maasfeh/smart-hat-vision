"""Open an ONNX network with onnxruntime, the same way for every network of the live app (YOLO and DINOv2): on the
CPU, or (optional, Windows only) on the GPU with DirectML. The CPU path is the default everywhere else (Linux,
Raspberry Pi): there the normal onnxruntime package has no GPU, and the app simply uses the CPU."""
import onnxruntime as ort


def gpu_available():
    """True when this onnxruntime can use a GPU: the DirectML build (package onnxruntime-directml, Windows,
    any DirectX 12 graphics card). Works with Windows Smart App Control on (Microsoft-signed files)."""
    return "DmlExecutionProvider" in ort.get_available_providers()


def choose_device(setting):
    """device in config/app.yaml (or app.py --device) -> ("gpu" or "cpu", warning or None).
    auto: the GPU when there is one, else the CPU without a warning (Linux, the Pi, a laptop without DirectML);
    gpu:  the same, but a warning when there is no GPU; cpu: always the CPU."""
    if setting == "cpu":
        return "cpu", None
    # why the GPU when there is one: DINOv2 takes about 8 ms on it and about 65 ms on the CPU
    if gpu_available():
        return "gpu", None
    if setting == "gpu":
        return "cpu", "no GPU here (onnxruntime-directml is for Windows only): the CPU is used"
    return "cpu", None


def open_model(path, device="cpu", gpu_index=0):
    """An onnxruntime session for the ONNX file `path`, on the CPU or (device "gpu") on DirectML GPU number gpu_index.
    A GPU that does not open the network raises an error (the app then uses the CPU, src/app/pipeline.py).
    Spinning off: by default onnxruntime's worker threads keep spinning (busy-waiting) for a while after every run,
    so the next run starts a little faster. With several networks taking turns, the spinning threads of one network
    take the CPU away from the next one. Measured 2026-11-16: YOLO -> stairs -> place
    128 ms per frame with spinning, 89 ms without; the answers are exactly the same."""
    options = ort.SessionOptions()
    # why no spinning: our networks take turns, and waiting threads of one would slow the next one down
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if device != "gpu":
        return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    options.enable_mem_pattern = False               # DirectML needs these two off (onnxruntime documentation)
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": gpu_index}), "CPUExecutionProvider"])
    if session.get_providers()[0] != "DmlExecutionProvider":    # onnxruntime fell back to the CPU without a word
        raise RuntimeError(f"DirectML did not start for {path}")
    return session
