"""Preload pip-installed CUDA 12 runtime libraries for native extensions."""

from __future__ import annotations

import ctypes
from pathlib import Path
import site


LIBRARIES = (
    "libnvJitLink.so.12",
    "libcudart.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcusparse.so.12",
    "libnvrtc-builtins.so.12",
    "libnvrtc.so.12",
)

_HANDLES: list[ctypes.CDLL] = []


def preload_cuda_runtime() -> tuple[str, ...]:
    """Load NVIDIA wheel libraries globally in dependency order, once."""
    if _HANDLES:
        return tuple(handle._name for handle in _HANDLES)
    roots = [Path(path) / "nvidia" for path in site.getsitepackages()]
    loaded: list[str] = []
    for library in LIBRARIES:
        matches = [
            candidate
            for root in roots
            if root.is_dir()
            for candidate in root.glob(f"*/lib/{library}")
        ]
        if not matches:
            continue
        handle = ctypes.CDLL(str(matches[0]), mode=ctypes.RTLD_GLOBAL)
        _HANDLES.append(handle)
        loaded.append(str(matches[0]))
    return tuple(loaded)
