"""Build the parallel SpinTaylor preparation for portable FP64 XPHM."""

from pathlib import Path

from ..operations.integrator_candidates import transform
from ..operations.parallel_gamma import candidate_source


def optimize_preparation(source):
    """Keep the existing PN equations and integrate gamma in the original order."""
    begin = source.index("__device__ int cuda_natural_spline(")
    end = source.index("__device__ int cuda_spline_interval(", begin)
    solve = Path(__file__).with_name("xphmst_solve.cuh").read_text()
    source = source[:begin] + solve + "\n" + source[end:]
    # Include both the declaration and the definition where present.
    for kind, name, hint in (
        ("int", "xphmst_rkf45_history", "__noinline__"),
        ("INT4", "XLALSimInspiralSpinTaylorT4DerivativesAvg", "__forceinline__"),
        ("INT4", "XLALSimInspiralSpinDerivativesAvg", "__forceinline__"),
        ("int", "XLALSimInspiralVectorCrossProduct", "__forceinline__"),
    ):
        needle = f"__device__ {kind} {name}("
        if needle not in source:
            raise ValueError(f"missing XPHM device function {name}")
        source = source.replace(needle, f"__device__ {hint} {kind} {name}(")
    begin = source.index("struct ParallelGammaState {")
    end = source.index('extern "C" __global__ void parallel_prepare_begin(', begin)
    gamma = Path(__file__).with_name("xphmst_gamma.cuh").read_text()
    source = source[:begin] + gamma + "\n" + source[end:]
    # One RKF history per thread. The block has at most eight orbit threads.
    a = source.index(
        "    double k[7][14],temporary[14],next_y[14];",
        source.index("int xphmst_rkf45_history("),
    )
    b = source.index("    int retries=6;", a)
    source = (
        source[:a]
        + """
    __shared__ double stages[8][7][15];
    __shared__ XLALSimInspiralSpinTaylorTxCoeffs local_coefficients[8];
    if (threadIdx.x>=8) return XLAL_EINVAL;
    auto* k = stages[threadIdx.x];
    local_coefficients[threadIdx.x]=*coefficients;
    coefficients=&local_coefficients[threadIdx.x];
    double temporary[14],next_y[14];
"""
        + source[b:]
    )
    return source


def portable_source(source):
    # Reuse the derivative at an accepted RKF endpoint, never across attempts.
    source, _ = transform(source, "reuse")
    source = candidate_source(source)
    # The split launch replaces the old monolithic preparation entry point.
    i = source.index('extern "C" __global__ void xphmst_prepare(')
    j = source.index('extern "C" __global__ void xphmst_debug', i)
    return optimize_preparation(source[:i] + source[j:])


def orbit_threads(count):
    """Fix the layout by work size only. Each row has one orbit owner."""
    if count < 32:
        return 1
    if count < 112:
        return 2
    return 4


class ParallelPrepare:
    def __init__(self, cp, module, threads=None):
        self.threads = threads
        self.cp = cp
        self.begin = module.get_function("parallel_prepare_begin")
        self.increments = module.get_function("parallel_gamma_increments")
        self.finish = module.get_function("parallel_prepare_finish")
        size = cp.zeros(1, dtype=cp.uint64)
        module.get_function("parallel_gamma_layout")((1,), (1,), (size,))
        self.size = int(size.get()[0])
        self.buffer = cp.empty(0, dtype=cp.uint8)

    def __call__(self, grid, block, args):
        _, storage, n, _, _, _, flags = args
        count = int(n)
        if self.buffer.size < count * self.size:
            self.buffer = self.cp.empty(count * self.size, dtype=self.cp.uint8)
        threads = orbit_threads(count) if self.threads is None else min(8, self.threads)
        self.begin(
            ((count + threads - 1) // threads,), (threads,), args + (self.buffer,)
        )
        self.increments((count,), (256,), (storage, n, flags, self.buffer))
        self.finish(
            ((count + threads - 1) // threads,),
            (threads,),
            (storage, n, flags, self.buffer),
        )
