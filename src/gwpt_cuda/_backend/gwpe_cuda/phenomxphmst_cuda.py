"""Complete native GR XPHM-SpinTaylor-320 candidate; acceptance is separate."""
from pathlib import Path


class PhenomXPHMSpinTaylorCuda:
    parameter_names=('mass1','mass2','chi1x','chi1y','chi1z','chi2x','chi2y','chi2z',
                     'distance','inclination','coa_phase')

    def __init__(self,frequency,reference_frequency=20.0,waveform_minimum_frequency=None,
                 malloc_heap_bytes=512*1024*1024,stack_bytes=65536,
                 prepare_threads=None,use_specialized=True,use_mixed=True):
        from ..gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
        preload_cuda_runtime()
        import cupy as cp
        if not isinstance(frequency,cp.ndarray) or frequency.dtype!=cp.float64 or frequency.ndim!=1:
            raise ValueError('frequency must be one-dimensional device float64')
        self.cp=cp
        if prepare_threads not in (None,1,2,4,8,32):raise ValueError('unsupported preparation layout')
        self.prepare_threads=prepare_threads;self.use_specialized=bool(use_specialized)
        self.use_mixed=bool(use_mixed)
        runtime = cp.cuda.runtime
        for kind, required in ((runtime.cudaLimitStackSize, int(stack_bytes)),
                               (runtime.cudaLimitMallocHeapSize, int(malloc_heap_bytes))):
            if runtime.deviceGetLimit(kind) < required:
                runtime.deviceSetLimit(kind, required)
        self.frequency=cp.ascontiguousarray(frequency)
        self.reference_frequency=float(reference_frequency)
        self.fmin=float(frequency[0].get()) if waveform_minimum_frequency is None else float(waveform_minimum_frequency)
        self.fmax=float(frequency[-1].get())
        directory=Path(__file__).resolve().parent
        source=(directory/'xphmst_generated.cuh').read_text()
        declarations='__device__ IMRPhenomX_UsefulPowers powers_of_lalpi;\n__device__ IMRPhenomX_UsefulPowers powers_of_lalpiHM;\n'
        position=source.index('__device__ int IMRPhenomX_Initialize_Powers')
        source=source[:position]+declarations+source[position:]
        source+='\n'+(directory/'phenomxhm_kernel.cu').read_text().replace(declarations,'')
        source+='\n'+(directory/'phenomxphmst_kernel.cu').read_text()
        if self.use_specialized:source+='\n'+(directory/'xphmst_twistup320_shared.cuh').read_text()
        if self.use_specialized and self.use_mixed:source+='\n'+(directory/'xphmst_masked_frequency.cuh').read_text()
        from .xphmst_parallel import portable_source, ParallelPrepare
        source=portable_source(source)
        self.module=cp.RawModule(code=source,options=('--std=c++17','--fmad=false'),backend='nvrtc')
        layout=self.module.get_function('xphmst_layout')
        sizes=cp.zeros(1,dtype=cp.uint64); layout((1,),(1,),(sizes,))
        self.state_bytes=int(sizes.get()[0])
        self.prepare=ParallelPrepare(cp,self.module,threads=prepare_threads)
        self.evaluate=self.module.get_function('xphmst_evaluate')
        self.generic_evaluate=self.evaluate
        self.fast_evaluate=self.module.get_function('xphmst_evaluate320_shared') if self.use_specialized else None
        self.check_eligible=self.module.get_function('xphmst_320_eligible') if self.use_specialized else None
        self.fast_masked=self.module.get_function('xphmst_evaluate320_masked') if self.use_specialized and self.use_mixed else None
        self.fallback_masked=self.module.get_function('xphmst_evaluate_fallback_masked') if self.use_specialized and self.use_mixed else None
        self.release=self.module.get_function('xphmst_release')
        self.storage=self.output=self.flags=self.eligible=None
        self.last_specialized_used=False
        self.last_specialized_states=0
        self.last_frequency_dispatch='none'

    def _evaluate_mixed(self,grid,block,args):
        self.fast_masked(grid,block,args)
        self.fallback_masked(grid,block,args)

    def close(self):
        if self.storage is not None:
            import numpy as np
            count=self.output.shape[0]
            self.release(((count+31)//32,),(32,),(self.storage,np.int32(count)))
            self.cp.cuda.get_current_stream().synchronize()
            self.storage=self.output=self.flags=self.eligible=None

    def evaluate_device(self,physical):
        cp=self.cp
        if not isinstance(physical,cp.ndarray) or physical.dtype!=cp.float64 or physical.ndim!=2 or physical.shape[1]!=11:
            raise ValueError('expected device float64 parameters with shape [batch,11]')
        physical=cp.ascontiguousarray(physical)
        count,frequencies=physical.shape[0],self.frequency.size
        if self.storage is None or self.output.shape[0]!=count:
            self.close()
            self.storage=cp.zeros(count*self.state_bytes,dtype=cp.uint8)
            self.output=cp.empty((count,2,frequencies),dtype=cp.complex128)
            self.flags=cp.zeros(count,dtype=cp.int32)
            if self.use_specialized:self.eligible=cp.empty(count,dtype=cp.int32)
        self.flags.fill(0)
        import numpy as np
        self.prepare(None,None,
            (physical,self.storage,np.int32(count),np.float64(self.fmin),np.float64(self.fmax),
             np.float64(self.reference_frequency),self.flags))
        self.last_specialized_used=False
        self.last_specialized_states=0
        self.last_frequency_dispatch='generic'
        if self.use_specialized:
            self.check_eligible(((count+31)//32,),(32,),(self.storage,self.eligible,np.int32(count)))
            self.last_specialized_states=int(cp.count_nonzero(self.eligible).get())
        if self.use_specialized and self.last_specialized_states==count:
            self.evaluate=self.fast_evaluate;self.last_specialized_used=True
            self.last_frequency_dispatch='specialized'
        elif self.use_specialized and self.use_mixed and self.last_specialized_states>0:
            self.evaluate=self._evaluate_mixed;self.last_specialized_used=True
            self.last_frequency_dispatch='per_state_mixed'
        else:self.evaluate=self.generic_evaluate
        self.evaluate(((count*frequencies+127)//128,),(128,),
            (self.storage,self.frequency,self.output,np.int32(count),np.int32(frequencies),self.flags))
        return self.output,self.flags
