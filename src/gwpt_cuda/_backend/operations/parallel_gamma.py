"""Independent candidate: parallel independent gamma increments, serial prefix sum.
The original waveform module and arithmetic remain in the extended module.
"""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]

def candidate_source(code):
 needle='extern "C" __global__ void xphmst_prepare('
 start=code.index(needle);end=code.index('extern "C" __global__ void xphmst_debug',start)
 fn=code[start:end]
 split='    if(!code && prec->precessing_tag==3) {'
 tailmark='    // Precession can update the remnant spin and ringdown frequencies.'
 assert fn.count(split)==1 and fn.count(tailmark)==1
 head=fn[:fn.index(split)].replace('void xphmst_prepare(', 'void parallel_prepare_begin(')
 head=head.replace('double fref,int* flags)', 'double fref,int* flags,unsigned char* scratch)')
 assert 'unsigned char* scratch)' in head
 head+='''    auto* meta=((ParallelGammaState*)scratch)+index;
    *meta=ParallelGammaState{};
    if(!code && prec->precessing_tag==3) {
        whole->stage=3;
        code=parallel_gamma_begin(whole,meta);
    }
    state->status=code; flags[index]=code;
}\n'''
 tail=fn[fn.index(tailmark):]
 finish='''extern "C" __global__ void parallel_prepare_finish(unsigned char* storage,int count,
        int* flags,unsigned char* scratch) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=count) return;
    auto* whole=((XPHMSTState*)storage)+index;
    auto* state=&whole->carrier;
    auto* prec=&whole->prec;
    auto* dictionary=&whole->dictionary;
    auto* meta=((ParallelGammaState*)scratch)+index;
    int code=state->status;
    if(!code && prec->precessing_tag==3) code=parallel_gamma_finish(whole,meta);
    parallel_gamma_free(meta);
'''+tail
 return code+'\n'+(ROOT/'reference/parallel_gamma.cuh').read_text()+'\n'+head+'\n'+finish

class PrepareDispatch:
 def __init__(self,model):
  import numpy as np,cupy as cp
  self.cp=cp;self.np=np;self.model=model;self.buff=None;self.count=0
  mod=model.waveform.module
  self.begin=mod.get_function('parallel_prepare_begin');self.gamma=mod.get_function('parallel_gamma_increments');self.finish=mod.get_function('parallel_prepare_finish')
  sizes=cp.zeros(1,dtype=cp.uint64);mod.get_function('parallel_gamma_layout')((1,),(1,),(sizes,));self.size=int(sizes.get()[0])
 def __call__(self,grid,block,args,**kw):
  physical,storage,n,fmin,fmax,fref,flags=args;count=int(n)
  if count!=self.count:self.buff=self.cp.zeros(count*self.size,dtype=self.cp.uint8);self.count=count
  self.begin(grid,block,args+(self.buff,),**kw)
  self.gamma((count,),(128,),(storage,n,flags,self.buff),**kw)
  self.finish(grid,block,(storage,n,flags,self.buff),**kw)
