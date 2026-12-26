"""Validated FP64 source transformations."""
import copy
import hashlib
import re

def definition(code,name,kind='int'):
 start=code.rindex('__device__ '+kind+' '+name+'(');b=code.index('{',start);depth=1;i=b+1
 while depth:
  if code[i]=='{':depth+=1
  elif code[i]=='}':depth-=1
  i+=1
 return code[start:i]


def extra_argument(fn,arg):
 body=fn.index('{');close=fn.rfind(')',0,body)
 return fn[:close]+','+arg+fn[close:]


def transform(code,variant):
 original=code;rk=definition(code,'xphmst_rkf45_history');changed=rk;info={'variant':variant,'tolerance':1e-12,'FP64':True}
 if variant=='endpoint_cbrt':
  rhs=definition(code,'XLALSimInspiralSpinTaylorT4DerivativesAvg','INT4')
  cached=extra_argument(rhs.replace('XLALSimInspiralSpinTaylorT4DerivativesAvg(', 'arithmetic_endpoint_rhs(',1),'double* endpoint_v')
  assert cached.count('    v = cbrt(omega);')==1
  cached=cached.replace('    v = cbrt(omega);','    v = cbrt(omega);\n    *endpoint_v=v;')
  stop=definition(code,'XLALSimInspiralSpinTaylorStoppingTest')
  cached_stop=extra_argument(stop.replace('XLALSimInspiralSpinTaylorStoppingTest(', 'arithmetic_endpoint_stop(',1),'double endpoint_v')
  assert cached_stop.count('    v = cbrt(omega);')==1
  cached_stop=cached_stop.replace('    v = cbrt(omega);','    v = endpoint_v;')
  changed=changed.replace('    int retries=6;','    double arithmetic_endpoint_v=0.;\n    int retries=6;',1)
  needle='XLALSimInspiralSpinTaylorT4DerivativesAvg(time+used,next_y,k[6],coefficients)'
  assert changed.count(needle)==1
  changed=changed.replace(needle,'arithmetic_endpoint_rhs(time+used,next_y,k[6],coefficients,&arithmetic_endpoint_v)')
  needle='XLALSimInspiralSpinTaylorStoppingTest(time,y,k[6],coefficients)';assert changed.count(needle)==1
  changed=changed.replace(needle,'arithmetic_endpoint_stop(time,y,k[6],coefficients,arithmetic_endpoint_v)')
  code=code.replace(rk,cached+'\n'+cached_stop+'\n'+changed,1)
  info.update(reuses_identical_accepted_endpoint_cbrt=True,changes_operation_rounding_order=False)
 elif variant=='reciprocal_norm':
  spin=definition(code,'XLALSimInspiralSpinDerivativesAvg','INT4')
  needle='  dLNhatx/=LNmag;\n  dLNhaty/=LNmag;\n  dLNhatz/=LNmag;';assert spin.count(needle)==1
  replacement='  const REAL8 arithmetic_inv_LNmag=1.0/LNmag;\n  dLNhatx*=arithmetic_inv_LNmag;\n  dLNhaty*=arithmetic_inv_LNmag;\n  dLNhatz*=arithmetic_inv_LNmag;'
  code=code.replace(spin,spin.replace(needle,replacement),1)
  info.update(three_divisions_to_one_division_three_products=True,changes_operation_rounding_order=True)
 elif variant=='invariant_mass':
  spin=definition(code,'XLALSimInspiralSpinDerivativesAvg','INT4')
  cached_spin=extra_argument(spin.replace('XLALSimInspiralSpinDerivativesAvg(','arithmetic_spin(',1),'const double* mass_constants')
  exprs=['XLALSimInspiralL_3PNSicoeffAvg(params->m1M)','XLALSimInspiralL_3PNSiLcoeffAvg(params->m1M)','XLALSimInspiralL_3PNSicoeffAvg(params->m2M)','XLALSimInspiralL_3PNSiLcoeffAvg(params->m2M)','XLALSimInspiralL_2PN(eta)','XLALSimInspiralL_4PN(eta)']
  for i,expr in enumerate(exprs):assert cached_spin.count(expr)==1;cached_spin=cached_spin.replace(expr,'mass_constants['+str(i)+']')
  rhs=definition(code,'XLALSimInspiralSpinTaylorT4DerivativesAvg','INT4')
  cached_rhs=extra_argument(rhs.replace('XLALSimInspiralSpinTaylorT4DerivativesAvg(','arithmetic_mass_rhs(',1),'const double* mass_constants')
  assert cached_rhs.count('XLALSimInspiralSpinDerivativesAvg(')==1
  cached_rhs=cached_rhs.replace('XLALSimInspiralSpinDerivativesAvg(','arithmetic_spin(',1)
  assert cached_rhs.count('LNhdotS1,LNhdotS2,params);')==1
  cached_rhs=cached_rhs.replace('LNhdotS1,LNhdotS2,params);','LNhdotS1,LNhdotS2,params,mass_constants);')
  values=[e.replace('params->','coefficients->').replace('(eta)','(coefficients->eta)') for e in exprs]
  changed=changed.replace('    int retries=6;','    const double mass_constants[6]={'+','.join(values)+'};\n    int retries=6;',1)
  assert changed.count('XLALSimInspiralSpinTaylorT4DerivativesAvg(')==7
  changed=changed.replace('XLALSimInspiralSpinTaylorT4DerivativesAvg(','arithmetic_mass_rhs(')
  changed,count=re.subn(r'(arithmetic_mass_rhs\([^;\n]*),coefficients\)',r'\1,coefficients,mass_constants)',changed)
  assert count==7
  code=code.replace(rk,cached_spin+'\n'+cached_rhs+'\n'+changed,1)
  info.update(six_mass_only_coefficients_once_per_orbit=True,changes_operation_rounding_order=False)
 else:raise ValueError(variant)
 assert code!=original
 info.update(base_sha256=hashlib.sha256(original.encode()).hexdigest(),compiled_sha256=hashlib.sha256(code.encode()).hexdigest())
 return code,info


def compile_candidate(m,kw,variant):
 from integrator_candidates import IntegratorDispatch
 cp=m.cp;kwargs=copy.deepcopy(kw);kwargs['code'],info=transform(kwargs['code'],variant)
 module=cp.RawModule(**kwargs);sizes=cp.zeros(1,dtype=cp.uint64);module.get_function('xphmst_layout')((1,),(1,),(sizes,));assert int(sizes.get()[0])==m.waveform.state_bytes
 original=m.waveform.module;m.waveform.module=module
 try:dispatch=IntegratorDispatch(m,copy.deepcopy(m.waveform.prepare.threads))
 finally:m.waveform.module=original
 dispatch.retained_module=module;info['resources']=dispatch.impl.begin.attributes
 return dispatch,info


