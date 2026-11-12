"""Running the live app on other machines: the device, the backend of the pose model, and MotionBERT through ONNX Runtime.

Nothing here changes a model, a setting or a result. Exported files are copies of the frozen models, checked against PyTorch
(``deploy_eval``), and live in .cache/models/exports/, which isn't committed. A missing export falls back to PyTorch with a warning.
"""
import contextlib
import io
import warnings

import numpy as np

from courtvision.pose.shot_index import ROOT

EXPORTS = ROOT / ".cache/models/exports"
DEVICES = ("auto", "cuda", "mps", "cpu")
BACKENDS = ("torch", "onnx", "openvino", "tensorrt")
MOTIONBERT_ONNX = EXPORTS / "motionbert-block1.onnx"
# Scorers whose MotionBERT may run on ONNX Runtime: those that passed the score check fixed before the result (at most 0.5 points from
# PyTorch on 50 old own shots, data/pose/deploy_results.json). v1-upper differed by up to 1.17 points, so it stays on PyTorch.
ONNX_SCORERS = ("V1 upper + A",)


def resolve_device(choice="auto"):
    """"cuda:0", "mps" or "cpu". Auto takes CUDA, then Apple MPS, then CPU; asking for one that isn't there is an error."""
    import torch
    cuda, mps = torch.cuda.is_available(), bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if choice in (None, "auto"):
        return "cuda:0" if cuda else "mps" if mps else "cpu"
    if str(choice).startswith("cuda:") and str(choice)[5:].isdigit():          # already resolved, e.g. "cuda:0"
        if not cuda:
            raise ValueError(f"--device {choice} was asked for, but CUDA isn't available here")
        return str(choice)
    if choice == "cuda" and not cuda or choice == "mps" and not mps:
        raise ValueError(f"--device {choice} was asked for, but it isn't available here")
    if choice not in DEVICES:
        raise ValueError(f"unknown device {choice!r}")
    return "cuda:0" if choice == "cuda" else choice


def export_path(weights, imgsz, backend, int8=False):
    """Where the export of one weights file at one input size lives. OpenVINO exports are folders."""
    stem = f"{weights}-{imgsz}"
    return {"onnx": EXPORTS / f"{stem}.onnx", "openvino": EXPORTS / f"{stem}{'-int8' if int8 else ''}_openvino_model",
            "tensorrt": EXPORTS / f"{stem}.engine"}[backend]


def pose_weights(weights, imgsz, backend, int8=False):
    """(file to load, backend actually used): the export, or None and "torch" with a warning if it isn't on this machine."""
    if backend == "torch":
        return None, "torch"
    path = export_path(weights, imgsz, backend, int8)
    if path.exists():
        return path, backend
    warnings.warn(f"{path.name} isn't in the exports folder ({path.parent.name}), so the pose model runs on PyTorch. "
                  f"Export it with python -m courtvision.pose.export{' or python tools/build_tensorrt.py' if backend == 'tensorrt' else ''}.", stacklevel=3)
    return None, "torch"


def predict_device(backend, device):
    """The device Ultralytics should run an export on: TensorRT needs CUDA; ONNX Runtime and OpenVINO run on the CPU here."""
    if backend == "tensorrt":
        if not str(device).startswith("cuda"):
            raise ValueError("TensorRT needs an NVIDIA GPU: use --device cuda or another backend")
        return device
    return "cpu" if backend in ("onnx", "openvino") else device


# ---------------------------------------------------------------- the frozen fits on any device

@contextlib.contextmanager
def tensors_on(device):
    """Unpickle torch tensors onto ``device``: the frozen fits were saved with CUDA tensors, which a CPU-only machine can't load as they are.
    The file, and so its hash, is unchanged."""
    import torch
    import torch.storage
    original = torch.storage._load_from_bytes
    location = "cpu" if str(device) == "mps" else device                  # MPS tensors are moved after loading
    torch.storage._load_from_bytes = lambda data: torch.load(io.BytesIO(data), map_location=location, weights_only=False)
    try:
        yield
    finally:
        torch.storage._load_from_bytes = original


def motionbert_parts(scorer):
    """Every ``MotionBERTTokens`` inside a scorer: in its tokens, or in either part of a fusion."""
    from courtvision.pose import motionbert
    found, seen, stack = [], set(), [scorer]
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, motionbert.MotionBERTTokens):
            found.append(item)
            continue
        for name in ("pair", "b2", "other", "tokens", "features", "scorer"):
            stack.append(getattr(item, name, None))
    return found


def place(scorer, device, backend="torch", onnx_allowed=True):
    """Move a fitted scorer's MotionBERT to ``device``, or, with an ONNX or OpenVINO backend, the export on this machine and a scorer that
    passed the score check (``onnx_allowed``), run it through ONNX Runtime on the CPU."""
    for tokens in motionbert_parts(scorer):
        if onnx_allowed and backend in ("onnx", "openvino") and MOTIONBERT_ONNX.is_file() and tokens.variant.block == 1:
            tokens.model, tokens.device = OnnxBlock(MOTIONBERT_ONNX), "cpu"
        elif tokens.model is not None and not isinstance(tokens.model, OnnxBlock):
            tokens.model, tokens.device = tokens.model.to(device), device
    return scorer


class OnnxBlock:
    """MotionBERT block 1 through ONNX Runtime, in place of ``Backbone.layer_tokens(x, 1)``."""

    def __init__(self, path):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def layer_tokens(self, batch, block):
        import torch
        if block != 1:
            raise ValueError("only block 1 is exported")
        values = batch.detach().cpu().numpy().astype(np.float32)
        return torch.from_numpy(self.session.run(None, {self.input: values})[0])

    def to(self, device):
        return self
