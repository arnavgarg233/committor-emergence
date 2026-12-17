"""Deterministic CUDA settings for the language-model runs."""

import os
from contextlib import contextmanager

# must be set before CUDA initializes
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch


def _device_type(device):
    if device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if torch.is_tensor(device):
        return device.device.type
    return str(device).split(":", 1)[0]


def configure_determinism(device=None):
    """Enable deterministic kernels and return the settings used."""
    device_type = _device_type(device)
    if device_type in {"cpu", "cuda"}:
        torch.use_deterministic_algorithms(True)
    result = {
        "device": device_type,
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
            if device_type in {"cpu", "cuda"}
            else False
        ),
        "cuda_applied": False,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tf32": False,
        "dropout": 0.0,
        "sdpa_backend": "MATH",
        "embedding_backward": (
            "one_hot_matmul" if device_type in {"cuda", "mps"} else "native_cpu"
        ),
    }
    if device_type != "cuda" or not torch.cuda.is_available():
        return result

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    result["cuda_applied"] = True
    result["cublas_workspace_config"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
    return result


@contextmanager
def math_sdpa(device=None):
    """Force the MATH scaled-dot-product backend when it is available."""
    device_type = _device_type(device)
    if device_type != "cuda" or not torch.cuda.is_available():
        yield
        return
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        yield
        return
    with sdpa_kernel([SDPBackend.MATH]):
        yield


# Descriptive alias used by the cloud scripts and README.
configure_cuda_determinism = configure_determinism
math_sdpa_kernel = math_sdpa
