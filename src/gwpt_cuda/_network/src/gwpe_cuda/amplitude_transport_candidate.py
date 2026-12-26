"""Unvalidated exact change of the luminosity-distance coordinate.

For h(d)=h0*d0/d, write A=(data|h0), B=(h0|h0),
z=sqrt(B)*d0/d-A/sqrt(B). Then log L=A*A/(2*B)-z*z/2.
The transformed prior includes |dd/dz|=d*d/(d0*sqrt(B)).
No distance marginalization, likelihood approximation, or posterior fitting.
All signal, prior and transport evaluation stays in native FP64 CUDA/CuPy.
"""
import math
from .event_inference import BOUNDS


class AmplitudeTransport:
    def __init__(self,base,reference_distance=500.):
        self.base=base;self.cp=base.cp;self.reference_distance=float(reference_distance)
        self.lo,self.hi=BOUNDS[10]
        if not self.lo<self.reference_distance<self.hi:raise ValueError('reference distance outside prior')
        d=self.reference_distance
        self.reference_internal=math.log((d-self.lo)/(self.hi-d))
        self.reference_jacobian=math.log((d-self.lo)*(self.hi-d)/(self.hi-self.lo))
        self.reference_log_density=float(self.log_distance_density(self.cp.asarray([d]))[0])

    def log_distance_density(self,d):
        return self.cp.log(self.cp.interp(d,self.base.distance_grid,self.base.distance_density))

    def coefficients(self,physical_at_reference,wave_at_reference):
        if getattr(self.base,"use_fused",False): return self.base.fused(physical_at_reference,wave_at_reference)
        cp=self.cp;m=self.base
        fp,fc,dt,_=m.response_and_delay(physical_at_reference)
        h=fp[:,:,None]*wave_at_reference[:,None,0,:]+fc[:,:,None]*wave_at_reference[:,None,1,:]
        h*=cp.exp(-2j*math.pi*dt[:,:,None]*m.frequency[None,None,:])
        h*=m.calibration_factor(physical_at_reference)
        A=m.factor*cp.sum(cp.real(m.weighted_data[None,:,:]*h),axis=(1,2),dtype=cp.float64)
        B=m.factor*cp.sum(m.inverse_psd[None,:,:]*abs(h)**2,axis=(1,2),dtype=cp.float64)
        if bool(cp.any(~cp.isfinite(A)|~cp.isfinite(B)|(B<=0))):raise RuntimeError('invalid amplitude coefficients')
        return A,B

    def evaluate(self,internal,wave_at_reference=None):
        cp=self.cp;m=self.base;x=internal
        ordinary=x.copy();ordinary[:,10]=self.reference_internal
        physical,lp,valid=m.physical_from_internal(ordinary,cp)
        safe=cp.where(valid[:,None],physical,m.safe[None,:])
        if wave_at_reference is None:wave_at_reference=m.waveforms_device(safe)
        A,B=self.coefficients(safe,wave_at_reference)
        sqrtB=cp.sqrt(B);shift=x[:,10]+A/sqrtB
        # Safe arithmetic for proposals outside transformed support; they get -inf.
        distance=self.reference_distance*sqrtB/cp.where(shift>0,shift,1.)
        valid&=(shift>0)&(distance>self.lo)&(distance<self.hi)&cp.isfinite(distance)
        safe_distance=cp.where(valid,distance,self.reference_distance)
        ll=.5*A*A/B-.5*x[:,10]**2
        lp=lp-self.reference_log_density-self.reference_jacobian+self.log_distance_density(safe_distance)
        lp+=2*cp.log(safe_distance)-math.log(self.reference_distance)-.5*cp.log(B)
        physical[:,10]=safe_distance
        return {'physical':physical,'log_prior':cp.where(valid,lp,-cp.inf),
                'log_likelihood':cp.where(valid,ll,-cp.inf),'valid':valid,
                'wave_at_reference':wave_at_reference,'A':A,'B':B}

    def from_ordinary(self,ordinary):
        cp=self.cp;m=self.base
        physical,_,valid=m.physical_from_internal(ordinary,cp)
        if not bool(cp.all(valid)):raise ValueError('ordinary starting state invalid')
        at_reference=ordinary.copy();at_reference[:,10]=self.reference_internal
        reference_physical,_,_=m.physical_from_internal(at_reference,cp)
        waves=m.waveforms_device(reference_physical);A,B=self.coefficients(reference_physical,waves)
        transformed=ordinary.copy();transformed[:,10]=cp.sqrt(B)*self.reference_distance/physical[:,10]-A/cp.sqrt(B)
        result=self.evaluate(transformed,waves)
        return transformed,result

    def signal_at_transformed(self,internal):
        cp=self.cp;m=self.base;result=self.evaluate(internal)
        physical=result['physical'];wave=result['wave_at_reference']*(self.reference_distance/physical[:,10])[:,None,None]
        fp,fc,dt,_=m.response_and_delay(physical)
        h=fp[:,:,None]*wave[:,None,0,:]+fc[:,:,None]*wave[:,None,1,:]
        h*=cp.exp(-2j*math.pi*dt[:,:,None]*m.frequency[None,None,:]);h*=m.calibration_factor(physical)
        return h,result
