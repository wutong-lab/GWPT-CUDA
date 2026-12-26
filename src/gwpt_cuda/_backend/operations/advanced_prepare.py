"""Exact arithmetic candidate: PN-node parallelism, independent splines, shared lookup."""
from pathlib import Path
from parallel_gamma import candidate_source as previous_source,PrepareDispatch
ROOT=Path(__file__).resolve().parents[1]
def function(code,name):
 s=code.rindex('__device__ int '+name+'(');b=code.index('{',s);depth=1;i=b+1
 while depth:
  if code[i]=='{':depth+=1
  elif code[i]=='}':depth-=1
  i+=1
 return code[s:i]
def candidate_source(code):
 prev=previous_source(code)
 # Original ABI and equations; only redundant interval searches are removed.
 gamma=function(code,'gamma_from_alpha_cosbeta').replace('gamma_from_alpha_cosbeta(', 'advanced_gamma_from_pair(')
 old='''            status_beta=gsl_spline_eval_e(pPrec->cosbeta_spline, Mf_aux, pPrec->cosbeta_acc,&cosbeta_aux[jdx]);
            status_alpha=gsl_spline_eval_deriv_e(pPrec->alpha_spline, Mf_aux, pPrec->alpha_acc,&alphadoti);'''
 assert gamma.count(old)==1
 gamma=gamma.replace('    if(Mf<=pPrec->ftrans_MRD)', '    unsigned long long lower=0;\n    if(Mf<=pPrec->ftrans_MRD)')
 gamma=gamma.replace(old,'''            status_beta=advanced_pair_eval(pPrec,Mf_aux,jdx,&lower,&cosbeta_aux[jdx],&alphadoti);
            status_alpha=status_beta;''')
 ab=function(code,'IMRPhenomX_InterpolateAlphaBeta_SpinTaylor')
 tail=ab[ab.index('            REAL8 cosbetamax;'):]
 cut=tail.rindex('            if(status != GSL_SUCCESS){');tail=tail[:cut]+'    return status;\n}\n'
 prefix='''__device__ int advanced_ab_tail(XPHMSTState* whole,AdvancedABState* m) {
    auto* pWF=&whole->carrier.wf;auto* pPrec=&whole->prec;auto* LALparams=&whole->dictionary;
    int status=XLAL_SUCCESS;size_t lenPN=m->n;UINT8 i_max=m->first_bad?m->first_bad-1:0;
    REAL8 fmax_inspiral=pPrec->fmax_inspiral;
    auto* fgw=m->fgw;auto* alpha=m->alpha;auto* alphaaux=m->alphaaux;auto* cosbeta=m->cosbeta;
'''
 # Avoid freeing temporary vectors twice: the copied original tail frees them.
 tail=tail.replace('            XLALDestroyREAL8Sequence(fgw);','            XLALDestroyREAL8Sequence(fgw); m->fgw=NULL;').replace('            XLALDestroyREAL8Sequence(alphaaux);','            XLALDestroyREAL8Sequence(alphaaux); m->alphaaux=NULL;').replace('            XLALDestroyREAL8Sequence(cosbeta);','            XLALDestroyREAL8Sequence(cosbeta); m->cosbeta=NULL;').replace('            XLALDestroyREAL8Sequence(alpha);','            XLALDestroyREAL8Sequence(alpha); m->alpha=NULL;')
 original=code[code.index('extern "C" __global__ void xphmst_prepare('):code.index('extern "C" __global__ void xphmst_debug')]
 head=original[:original.index('    if(!code && prec->precessing_tag==3) {')].replace('void xphmst_prepare(', 'void advanced_prepare_begin(')
 head=head.replace('double fref,int* flags)', 'double fref,int* flags,unsigned char* gamma_scratch,unsigned char* ab_scratch)')
 head+='''    auto* gm=((ParallelGammaState*)gamma_scratch)+index;*gm=ParallelGammaState{};
    auto* am=((AdvancedABState*)ab_scratch)+index;*am=AdvancedABState{};
    if(!code && prec->precessing_tag==3) {whole->stage=3;code=advanced_ab_begin(whole,am);}
    state->status=code;flags[index]=code;
}\n'''
 pre=(ROOT/'reference/advanced_prepare.cuh').read_text()
 # The helper is declared before the pair-wise gamma clone is used.
 inc=(ROOT/'reference/parallel_gamma.cuh').read_text();s=inc.index('extern "C" __global__ void parallel_gamma_increments(');e=inc.index('__device__ int parallel_gamma_finish',s)
 inc=inc[s:e].replace('parallel_gamma_increments(', 'advanced_gamma_increments(').replace('gamma_from_alpha_cosbeta(', 'advanced_gamma_from_pair(')
 post=(ROOT/'reference/advanced_prepare_post.cuh').read_text()
 return prev+'\n'+pre+'\n'+gamma+'\n'+prefix+tail+'\n'+head+'\n'+post+'\n'+inc

class AdvancedDispatch(PrepareDispatch):
 def __init__(self,m):
  super().__init__(m);cp=self.cp;mod=m.waveform.module
  self.begin=mod.get_function('advanced_prepare_begin');self.gamma=mod.get_function('advanced_gamma_increments')
  self.nodes=mod.get_function('advanced_pn_nodes');self.unwrap=mod.get_function('advanced_ab_unwrap');self.splines=mod.get_function('advanced_ab_splines');self.continuation=mod.get_function('advanced_ab_continue')
  sizes=cp.zeros(1,dtype=cp.uint64);mod.get_function('advanced_ab_layout')((1,),(1,),(sizes,));self.absize=int(sizes.get()[0]);self.ab=None
  self.gamma_threads=128;self.node_threads=128
 def __call__(self,grid,block,args,**kw):
  p,storage,n,fmin,fmax,fref,flags=args;count=int(n)
  if count!=self.count:self.buff=self.cp.zeros(count*self.size,dtype=self.cp.uint8);self.ab=self.cp.zeros(count*self.absize,dtype=self.cp.uint8);self.count=count
  self.begin(grid,block,args+(self.buff,self.ab),**kw)
  self.nodes((count,),(self.node_threads,),(storage,n,flags,self.ab),**kw)
  self.unwrap(grid,block,(storage,n,flags,self.ab),**kw)
  self.splines(((count*2+7)//8,),(8,),(storage,n,flags,self.ab),**kw)
  self.continuation(grid,block,(storage,n,flags,self.buff,self.ab),**kw)
  self.gamma((count,),(self.gamma_threads,),(storage,n,flags,self.buff),**kw)
  self.finish(grid,block,(storage,n,flags,self.buff),**kw)
