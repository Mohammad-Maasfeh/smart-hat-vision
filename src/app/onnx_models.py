"""Open an ONNX network with onnxruntime, the same way for every network of the live app (YOLO and the heads)."""
import onnxruntime as ort


def open_model(path):
    """An onnxruntime session for the ONNX file `path`, on the CPU.
    Spinning off: by default onnxruntime's worker threads keep spinning (busy-waiting) for a while after every run,
    so the next run starts a little faster. With several networks taking turns, the spinning threads of one network
    take the CPU away from the next one. Measured 2026-11-16 (results/benchmark_v2.md): YOLO -> stairs -> place
    128 ms per frame with spinning, 89 ms without; the answers are exactly the same."""
    options = ort.SessionOptions()
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
