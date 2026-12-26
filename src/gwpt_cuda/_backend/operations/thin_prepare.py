"""Split common SpinTaylor-320 path from complete legacy fallback, no physics change."""
from parallel_gamma import candidate_source as previous_source,PrepareDispatch
from advanced_prepare import function
SPECIAL=65123

def candidate_source(code):
 prev=previous_source(code)
 fn=function(code,'IMRPhenomXGetAndSetPrecessionVariables')
 fn=fn.replace('IMRPhenomXGetAndSetPrecessionVariables(', 'thin_precession_320(',1)
 needle='  int pflag = pPrec->IMRPhenomXPrecVersion;';assert fn.count(needle)==1
 fn=fn.replace(needle,'  if(pPrec->IMRPhenomXPrecVersion!=320) return 65123;\n  precversionTag=3;\n  int pflag=320;')
 # Extract the unchanged original prepare head before angle construction.
 original=code[code.index('extern "C" __global__ void xphmst_prepare('):code.index('extern "C" __global__ void xphmst_debug')]
 head=original[:original.index('    if(!code && prec->precessing_tag==3) {')]
 head=head.replace('void xphmst_prepare(', 'void thin_prepare_begin(').replace('double fref,int* flags)', 'double fref,int* flags,unsigned char* scratch,int force_replay)')
 head=head.replace('code=IMRPhenomXGetAndSetPrecessionVariables(', 'code=force_replay?65123:thin_precession_320(')
 head+='''    auto* meta=((ParallelGammaState*)scratch)+index;*meta=ParallelGammaState{};
    state->status=code;flags[index]=code;
}\n'''
 full=prev[prev.index('extern "C" __global__ void parallel_prepare_begin('):prev.index('extern "C" __global__ void parallel_prepare_finish(')]
 # Guard before the identical owning-state release and reset. Only rare states enter.
 full=full.replace('void parallel_prepare_begin(', 'void thin_prepare_replay(')
 needle='    XPHMSTState* whole=((XPHMSTState*)storage)+index;';assert full.count(needle)==1
 full=full.replace(needle,needle+'\n    if(whole->carrier.status!=65123) return;')
 angles='''extern "C" __global__ void thin_prepare_angles(unsigned char* storage,int count,int* flags,unsigned char* scratch) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count)return;
    auto* whole=((XPHMSTState*)storage)+index;
    if(whole->carrier.status || whole->stage!=2 || whole->prec.precessing_tag!=3)return;
    whole->stage=3;auto* meta=((ParallelGammaState*)scratch)+index;
    int code=parallel_gamma_begin(whole,meta);whole->carrier.status=code;flags[index]=code;
}
extern "C" __global__ void thin_get_versions(unsigned char* storage,int count,int* versions) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index<count)versions[index]=(((XPHMSTState*)storage)+index)->prec.IMRPhenomXPrecVersion;
}
'''
 return prev+'\n'+fn+'\n'+head+'\n'+full+'\n'+angles

class ThinDispatch(PrepareDispatch):
 def __init__(self,model):
  super().__init__(model);mod=model.waveform.module;self.begin=mod.get_function('thin_prepare_begin');self.replay=mod.get_function('thin_prepare_replay');self.angles=mod.get_function('thin_prepare_angles');self.versions=mod.get_function('thin_get_versions');self.force_replay=0;self.gamma_threads=256
 def __call__(self,grid,block,args,**kw):
  p,storage,n,fmin,fmax,fref,flags=args;count=int(n)
  if count!=self.count:self.buff=self.cp.zeros(count*self.size,dtype=self.cp.uint8);self.count=count
  self.begin(grid,block,args+(self.buff,self.np.int32(self.force_replay)),**kw)
  self.replay(grid,block,args+(self.buff,),**kw)
  self.angles(grid,block,(storage,n,flags,self.buff),**kw)
  self.gamma((count,),(self.gamma_threads,),(storage,n,flags,self.buff),**kw)
  self.finish(grid,block,(storage,n,flags,self.buff),**kw)
