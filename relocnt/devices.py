"""Select an encoder backend without changing the installed PyTorch build."""

from importlib.metadata import PackageNotFoundError, version
import platform
import re

import torch


def devices():
    """Report devices visible to this process, respecting the backend's device mask."""
    result = {}
    if torch.cuda.is_available():
        backend = "ROCm" if torch.version.hip else "CUDA"
        for i in range(torch.cuda.device_count()):
            result[f"cuda:{i}"] = f"{backend} / {torch.cuda.get_device_name(i)}"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        result["mps"] = "Apple Metal"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        for i in range(torch.xpu.device_count()):
            result[f"xpu:{i}"] = f"Intel / {torch.xpu.get_device_name(i)}"
    result["cpu"] = platform.machine()
    return result


def select_device(request):
    name = request.lower()
    if name == "cpu":
        return torch.device("cpu")
    available = devices()
    if name == "auto":
        name = next(iter(available))
    elif re.fullmatch(r"rocm(:\d+)?", name):
        if not torch.version.hip:
            raise ValueError("ROCm requires a ROCm build of PyTorch. Try --devices or --device cpu.")
        name = name.replace("rocm", "cuda")
    if name in ("cuda", "xpu"):
        name += ":0"
    if name not in available:
        raise ValueError(
            f"Device {request!r} unavailable. Visible devices: {', '.join(available)}. "
            "Run relocnt --devices and check the PyTorch build and driver."
        )
    return torch.device(name)


def describe():
    print(f"Python {platform.python_version()} | {platform.system()} | PyTorch {torch.__version__}")
    try:
        print(f"ESM {version('esm')}")
    except PackageNotFoundError:
        print("ESM absent. Install the embed extra for FASTA input.")
    for i, (device, label) in enumerate(devices().items()):
        print(f"{device:10} {label}" + ("  [auto]" if i == 0 else ""))
    print("HDF5 scoring and the offline example always use the CPU.")
