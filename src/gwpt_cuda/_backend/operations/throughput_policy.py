"""Frozen launch policy based only on workload size, never posterior values."""
from parallel_gamma import candidate_source as stage1_source,PrepareDispatch
from thin_prepare import candidate_source as thin_source,ThinDispatch
from advanced_prepare import candidate_source as advanced_source,AdvancedDispatch

def source_for(code,kind):
 if kind=='stage1':return stage1_source(code)
 if kind=='thin':return thin_source(code)
 result=advanced_source(code)
 if kind=='noinline':
  for name in ('xphmst_rkf45_history','cuda_xphmst_evolve_orbit'):
   needle='__device__ int '+name+'(';assert needle in result
   result=result.replace(needle,'__device__ __noinline__ int '+name+'(')
 elif kind!='advanced':raise ValueError(kind)
 return result

class Stage1Policy(PrepareDispatch):
 def __call__(self,grid,block,args,**kw):
  count=int(args[2]);storage=args[1];n=args[2];flags=args[-1]
  if count!=self.count:self.buff=self.cp.zeros(count*self.size,dtype=self.cp.uint8);self.count=count
  self.begin(grid,block,args+(self.buff,),**kw)
  gamma_threads=128 if 384<=count<768 else 256
  self.gamma((count,),(gamma_threads,),(storage,n,flags,self.buff),**kw)
  self.finish(grid,block,(storage,n,flags,self.buff),**kw)

class PolicyDispatch:
 def __init__(self,model,kind):
  self.model=model;self.impl=Stage1Policy(model) if kind=='stage1' else (ThinDispatch(model) if kind=='thin' else AdvancedDispatch(model));self.kind=kind
  self.gamma=self.impl.gamma
 def __call__(self,grid,block,args,**kw):
  count=int(args[2]);threads=4 if 384<=count<768 else 8
  grid=((count+threads-1)//threads,);block=(threads,)
  if self.kind=='stage1':
   return self.impl(grid,block,args,**kw)
  self.impl.gamma_threads=256;self.impl.node_threads=128
  return self.impl(grid,block,args,**kw)
