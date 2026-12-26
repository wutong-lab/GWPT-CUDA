"""CUDA bootstrap shared by the packed-data runner and projection tests."""

from pathlib import Path
import ctypes
import site

from ._backend.gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime

_handles = []


def cuda():
    # Use the same NVRTC preload as the prepared-event runner. A system CUDA
    # installation needs no special setup when these wheel paths are absent.
    preload_cuda_runtime()
    for directory in site.getsitepackages():
        path = Path(directory) / "nvidia/cufft/lib/libcufft.so.11"
        if path.is_file() and not _handles:
            _handles.append(ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))
    import cupy

    if cupy.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA device is visible")
    return cupy
