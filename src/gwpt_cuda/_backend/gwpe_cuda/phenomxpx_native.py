"""Native FP64 IMRPhenomXP (PhenomX precession, 22-mode only) CUDA port.

The kernel reuses the full device-side port of LALSuite's IMRPhenomX precession
machinery that already ships in this package for the accepted IMRPhenomXPHM
SpinTaylor kernel (``xphmst_generated.cuh``): source-frame spin rotations,
Euler-angle offsets, spin-weighted spherical harmonics, the multi-scale-analysis
(MSA) precession-angle system and the precessing remnant update.  The Python
wrapper only selects the LAL ``IMRPhenomXP`` defaults in the embedded
``LALDict`` lookups -- ``PhenomXPrecVersion = 223`` (MSA Euler angles) and
``PhenomXPFinalSpinMod = 4`` (which LAL maps to the MSA spin-averaged final
spin, version 3) -- and appends ``xpx_kernel.cu``, whose ``xpx_twist_up_22`` and
``xpx_evaluate`` are equation-for-equation ports of
``LALSimIMRPhenomX_precession.c::IMRPhenomXPTwistUp22`` and the 22-mode loop of
``LALSimIMRPhenomX.c::IMRPhenomXPGenerateFD``.
"""
from pathlib import Path


class PhenomXPxCuda:
    parameter_names = ('mass1', 'mass2', 'spin1x', 'spin1y', 'spin1z',
                       'spin2x', 'spin2y', 'spin2z', 'distance',
                       'inclination', 'coa_phase')

    def __init__(self, frequency, reference_frequency=20.0):
        from ..gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
        preload_cuda_runtime()
        import cupy as cp
        if not isinstance(frequency, cp.ndarray) or frequency.dtype != cp.float64 or frequency.ndim != 1:
            raise ValueError('frequency must be a one-dimensional device float64 array')
        self.cp = cp
        # The precession workspace contains the full LAL precession struct plus
        # the MSA cubic-root/elliptic-function evaluation on the stack.
        runtime = cp.cuda.runtime
        for kind, minimum in ((runtime.cudaLimitStackSize, 65536),
                              (runtime.cudaLimitMallocHeapSize, 512*1024*1024)):
            if runtime.deviceGetLimit(kind) < minimum:
                runtime.deviceSetLimit(kind, minimum)
        self.frequency = cp.ascontiguousarray(frequency)
        self.reference_frequency = float(reference_frequency)
        directory = Path(__file__).resolve().parent
        source = (directory/'xphmst_generated.cuh').read_text()
        # Select the LAL IMRPhenomXP defaults inside the embedded dictionary.
        old = ('__device__ int XLALSimInspiralWaveformParamsLookupPhenomXPrecVersion'
               '(const LALDict*) { return 320; }')
        assert old in source, 'IMRPhenomXPrecVersion lookup anchor missing'
        source = source.replace(old,
            '__device__ int XLALSimInspiralWaveformParamsLookupPhenomXPrecVersion'
            '(const LALDict*) { return 223; }')
        old = ('__device__ int XLALSimInspiralWaveformParamsLookupPhenomXPFinalSpinMod'
               '(const LALDict*) { return 2; }')
        assert old in source, 'IMRPhenomXPFinalSpinMod lookup anchor missing'
        source = source.replace(old,
            '__device__ int XLALSimInspiralWaveformParamsLookupPhenomXPFinalSpinMod'
            '(const LALDict*) { return 4; }')
        declarations = ('__device__ IMRPhenomX_UsefulPowers powers_of_lalpi;\n'
                        '__device__ IMRPhenomX_UsefulPowers powers_of_lalpiHM;\n')
        marker = '__device__ int IMRPhenomX_Initialize_Powers'
        position = source.index(marker)
        source = source[:position] + declarations + source[position:]
        kernel = (directory/'xpx_kernel.cu').read_text()
        import os as _os
        # Optional A/B knobs (defaults are the validated configuration).
        _options = _os.environ.get('GWPT_XPX_COMPILE_OPTIONS', '--std=c++17,--fmad=false')
        self.module = cp.RawModule(code=source+'\n'+kernel,
                                   options=tuple(o for o in _options.split(',') if o),
                                   backend='nvrtc')
        self.eval_block = int(_os.environ.get('GWPT_XPX_EVAL_BLOCK', '128'))
        layout = self.module.get_function('xpx_layout')
        sizes = cp.zeros(1, dtype=cp.uint64)
        layout((1,), (1,), (sizes,))
        self.state_bytes = int(sizes.get()[0])
        self.prepare_kernel = self.module.get_function('xpx_prepare')
        self.evaluate_kernel = self.module.get_function('xpx_evaluate')
        self.debug_kernel = self.module.get_function('xpx_debug')
        self.fmin = float(frequency[0].get())
        self.fmax = float(frequency[-1].get())
        self.storage = self.output = self.flags = None
        self.count = 0

    def evaluate_device(self, physical):
        cp = self.cp
        if not isinstance(physical, cp.ndarray) or physical.dtype != cp.float64:
            raise ValueError('parameters must already be device float64')
        if physical.ndim != 2 or physical.shape[1] != 11:
            raise ValueError('expected [batch,11] IMRPhenomXP source parameters')
        physical = cp.ascontiguousarray(physical)
        count, frequencies = physical.shape[0], self.frequency.size
        if self.storage is None or self.output.shape[0] != count:
            self.storage = cp.zeros(count*self.state_bytes, dtype=cp.uint8)
            self.output = cp.empty((count, 2, frequencies), dtype=cp.complex128)
            self.flags = cp.zeros(count, dtype=cp.int32)
        self.count = count
        self.flags.fill(0)
        import numpy as np
        # The MSA initialisation is a scalar per-state computation (cubic roots,
        # incomplete elliptic integral, sixty cached coefficients); two threads
        # per block keep the workspace small while spreading 256 states over
        # 128 blocks.
        self.prepare_kernel(((count+1)//2,), (2,),
                            (physical, self.storage, np.int32(count),
                             np.float64(self.fmin), np.float64(self.fmax),
                             np.float64(self.reference_frequency), self.flags))
        eb = int(self.eval_block)
        total = count*frequencies
        self.evaluate_kernel(((total+eb-1)//eb,), (eb,),
                             (self.storage, self.frequency, self.output,
                              np.int32(count), np.int32(frequencies), self.flags))
        return self.output, self.flags

    def debug(self):
        import numpy as np
        values = self.cp.zeros((self.count, 24), dtype=self.cp.float64)
        self.debug_kernel(((self.count+31)//32,), (32,),
                          (self.storage, values, np.int32(self.count)))
        return values.get()

    def close(self):
        self.storage = self.output = self.flags = None
