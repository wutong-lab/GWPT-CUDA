"""RKF45 source transformation and workload-dependent launches."""
import hashlib
import re

def function(code,name):
 start=code.rindex('__device__ int '+name+'(');b=code.index('{',start);depth=1;i=b+1
 while depth:
  if code[i]=='{':depth+=1
  elif code[i]=='}':depth-=1
  i+=1
 return code[start:i]


def rhs_function(code):
 start=code.rindex('__device__ INT4 XLALSimInspiralSpinTaylorT4DerivativesAvg(');b=code.index('{',start);depth=1;i=b+1
 while depth:
  if code[i]=='{':depth+=1
  elif code[i]=='}':depth-=1
  i+=1
 return code[start:i]


def scalar_components(fn):
 pattern='for(int j=0;j<14;++j)';count=0
 while pattern in fn:
  start=fn.rindex(pattern);body_start=start+len(pattern)
  while fn[body_start].isspace():body_start+=1
  if fn[body_start]=='{':
   depth=1;end=body_start+1
   while depth:
    if fn[end]=='{':depth+=1
    elif fn[end]=='}':depth-=1
    end+=1
   body=fn[body_start+1:end-1]
  else:end=fn.index(';',body_start)+1;body=fn[body_start:end]
  expanded='{\n'+'\n'.join('{'+re.sub(r'\bj\b',str(j),body)+'}' for j in range(14))+'\n}'
  fn=fn[:start]+expanded+fn[end:];count+=1
 assert count>=8,'pinned RKF component loops changed'
 return fn,count


def transform(code,kind):
 assert kind in ('layout','reuse','scalar','reuse_scalar')
 old=function(code,'xphmst_rkf45_history');new=old;rhs=rhs_function(code)
 # This RHS ignores t and does not read the stopping test's only mutable field.
 assert 'UNUSED t' in rhs and 'prev_domega' not in rhs
 assert not re.search(r'params->\w+\s*(?:\+=|-=|\*=|/=|=(?!=))',rhs)
 info=dict(kind=kind,original_integrator_sha256=hashlib.sha256(old.encode()).hexdigest(),rhs_sha256=hashlib.sha256(rhs.encode()).hexdigest(),unchanged_error_tolerance=1e-12,unchanged_RKF_coefficients=True,unchanged_stopping_and_interpolation_order=True,endpoint_rhs_reuse=False,explicit_component_loops=0)
 if kind in ('reuse','reuse_scalar'):
  needle='    int retries=6;';assert new.count(needle)==1
  new=new.replace(needle,needle+'\n    bool endpoint_rhs_valid=false;')
  needle='        int code=XLALSimInspiralSpinTaylorT4DerivativesAvg(time,y,k[0],coefficients);\n        if(code)return code;';assert new.count(needle)==1
  new=new.replace(needle,'        int code=XLAL_SUCCESS;\n        if(!endpoint_rhs_valid) {\n            code=XLALSimInspiralSpinTaylorT4DerivativesAvg(time,y,k[0],coefficients);\n            if(code)return code;\n        }')
  needle='        if(stop)return stop;';assert new.count(needle)==1
  new=new.replace(needle,needle+'\n        for(int j=0;j<14;++j)k[0][j]=k[6][j];\n        endpoint_rhs_valid=true;')
  info['endpoint_rhs_reuse']=True
 if kind in ('scalar','reuse_scalar'):new,info['explicit_component_loops']=scalar_components(new)
 assert old in code;code=code.replace(old,new,1)
 info['candidate_integrator_sha256']=hashlib.sha256(new.encode()).hexdigest()
 return code,info


class IntegratorDispatch:
 def __init__(self,model,threads):
  from throughput_policy import Stage1Policy
  self.impl=Stage1Policy(model);self.model=model;self.threads=threads
 def __call__(self,grid,block,args,**kw):
  n=int(args[2]);label='cold128' if n<384 else ('tempered512' if n<768 else 'tempered1024')
  threads=self.threads[label] if isinstance(self.threads,dict) else self.threads
  if threads=='auto':threads=4 if 384<=n<768 else 8
  return self.impl(((n+threads-1)//threads,),(threads,),args,**kw)


