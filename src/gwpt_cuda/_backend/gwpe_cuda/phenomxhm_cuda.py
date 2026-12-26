"""Native FP64 XHM port candidate; numerical acceptance is recorded separately."""
from pathlib import Path


class PhenomXHMCuda:
    parameter_names = ('mass1', 'mass2', 'chi1z', 'chi2z', 'distance', 'inclination', 'coa_phase')

    def __init__(self, frequency, reference_frequency=20.0):
        from ..gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
        preload_cuda_runtime()
        import cupy as cp
        if not isinstance(frequency, cp.ndarray) or frequency.dtype != cp.float64 or frequency.ndim != 1:
            raise ValueError('frequency must be a one-dimensional device float64 array')
        self.cp = cp
        # The complete coefficient preparation includes indirect device calls
        # and a 20 KiB state; configure the stack explicitly before validation.
        cp.cuda.runtime.deviceSetLimit(cp.cuda.runtime.cudaLimitStackSize, 65536)
        cp.cuda.runtime.deviceSetLimit(cp.cuda.runtime.cudaLimitMallocHeapSize, 64*1024*1024)
        self.frequency = cp.ascontiguousarray(frequency)
        self.reference_frequency = float(reference_frequency)
        directory = Path(__file__).resolve().parent
        text = (directory/'xas_generated.cuh').read_text()
        # Declarations must precede the generated definitions that read them.
        marker = '__device__ int IMRPhenomX_Initialize_Powers'
        declarations = ('__device__ IMRPhenomX_UsefulPowers powers_of_lalpi;\n'
                        '__device__ IMRPhenomX_UsefulPowers powers_of_lalpiHM;\n')
        position = text.index(marker)
        text = text[:position] + declarations + text[position:]
        kernel = (directory/'phenomxhm_kernel.cu').read_text().replace(declarations, '')
        self.module = cp.RawModule(code=text+'\n'+kernel,
                                  options=('--std=c++17', '--fmad=false'), backend='nvrtc')
        self.layout_kernel = self.module.get_function('xhm_layout')
        self.prepare_kernel = self.module.get_function('xhm_prepare')
        self.evaluate_kernel = self.module.get_function('xhm_evaluate')
        sizes = cp.zeros(1, dtype=cp.uint64)
        self.layout_kernel((1,), (1,), (sizes,))
        self.state_bytes = int(sizes.get()[0])
        self.fmin = float(frequency[0].get())
        self.fmax = float(frequency[-1].get())
        self.storage = self.output = self.flags = None

    def evaluate_device(self, physical):
        cp = self.cp
        if not isinstance(physical, cp.ndarray) or physical.dtype != cp.float64:
            raise ValueError('parameters must already be device float64')
        if physical.ndim != 2 or physical.shape[1] != 7:
            raise ValueError('expected [batch,7] XHM physical parameters')
        physical = cp.ascontiguousarray(physical)
        count, frequencies = physical.shape[0], self.frequency.size
        if self.storage is None or self.output.shape[0] != count:
            self.storage = cp.empty(count*self.state_bytes, dtype=cp.uint8)
            self.output = cp.empty((count,2,frequencies), dtype=cp.complex128)
            self.flags = cp.zeros(count, dtype=cp.int32)
        self.flags.fill(0)
        import numpy as np
        self.prepare_kernel(((count+31)//32,), (32,),
                            (physical, self.storage, np.int32(count), np.float64(self.fmin),
                             np.float64(self.fmax), np.float64(self.reference_frequency), self.flags))
        self.evaluate_kernel(((count*frequencies+127)//128,), (128,),
                             (self.storage, self.frequency, self.output, np.int32(count),
                              np.int32(frequencies), self.flags))
        return self.output, self.flags
