"""Network prior and calibration; all hot likelihood math on GPU."""
from pathlib import Path
import math
import numpy as np

SOURCE_NAMES=('chirp_mass','mass_ratio','a_1','a_2','tilt_1','tilt_2','phi_12','phi_jl',
              'theta_jn','phase','luminosity_distance','reference_time_offset','ra','dec','psi')
PERIODS={6:2*math.pi,7:2*math.pi,9:2*math.pi,12:2*math.pi,14:math.pi}
import json
# Set once by the public loader, before importing proposal modules.
BOUNDS=()
class EventPosterior:
    """Network base. Initialized by Network with a per-instance dimension."""
    def physical_from_internal(self,values,xp):
        if values.dtype!=xp.float64 or values.ndim!=2 or values.shape[1]!=self.ndim:raise TypeError('strict FP64 [state,network dimension] required')
        physical=values.copy();logprior=xp.zeros(len(values),dtype=xp.float64)
        valid=xp.all(xp.isfinite(values),axis=1)
        for i,(lo,hi) in enumerate(BOUNDS):
            x=values[:,i]
            if i in PERIODS:
                physical[:,i]=xp.mod(x,PERIODS[i]);logprior-=math.log(hi-lo);continue
            exp=xp.exp(-xp.abs(x));unit=xp.where(x>=0,1/(1+exp),exp/(1+exp))
            p=lo+(hi-lo)*unit;physical[:,i]=p
            valid&=(p>lo)&(p<hi)
            logprior+=math.log(hi-lo)-xp.logaddexp(0.,x)-xp.logaddexp(0.,-x)
            if i==0:logprior+=xp.log(p)+math.log(2/(hi*hi-lo*lo))
            elif i==1:logprior+=.4*xp.log1p(p)-1.2*xp.log(p)-math.log(self.contract['mass_ratio_normalizer'])
            elif i in (4,5,8):logprior+=xp.log(xp.sin(p))-math.log(2.)
            elif i==13:logprior+=xp.log(xp.cos(p))-math.log(2.)
            elif i==10:
                grid=self.distance_grid if xp is self.cp else self.data['distance_grid']
                density=self.distance_density if xp is self.cp else self.data['distance_density']
                logprior+=xp.log(xp.interp(p,grid,density))
            else:logprior-=math.log(hi-lo)
        logprior+=xp.sum(-.5*values[:,15:]**2-.5*math.log(2*math.pi),axis=1)
        valid&=xp.isfinite(logprior)
        return physical,xp.where(valid,logprior,-xp.inf),valid

    @staticmethod
    def internal_from_physical(physical):
        values=np.asarray(physical,dtype=np.float64).copy()
        for i,(lo,hi) in enumerate(BOUNDS):
            if i in PERIODS:values[...,i]=np.mod(values[...,i],PERIODS[i])
            else:
                unit=(values[...,i]-lo)/(hi-lo)
                if np.any((unit<=0)|(unit>=1)):raise ValueError('initial values must be in prior interior')
                values[...,i]=np.log(unit)-np.log1p(-unit)
        return values

    def response_and_delay(self,physical):
        cp=self.cp
        ra,dec,psi=physical[:,12],physical[:,13],physical[:,14]
        arrival=self.trigger+physical[:,11]
        geocentre=arrival.copy()
        # Reference time is the prior coordinate. Fixed-point updates convert to
        # geocentre time; the sidereal polynomial is linear to this accuracy
        # over the released 0.2-second time interval.
        one_step=self.profile=="bilby-site"
        # Evaluate the delay at the site time once, then evaluate all antenna
        # factors and arrival delays at the resulting geocenter time.
        for step in range(2 if one_step else (4 if self.reference_index is not None else 1)):
            gmst=self.gmst_trigger+7.29211585530659e-5*(geocentre-self.trigger)
            gha=gmst-ra;c,s=cp.cos(gha),cp.sin(gha);cd,sd=cp.cos(dec),cp.sin(dec)
            e=cp.stack((cd*c,-cd*s,sd),axis=1)
            delay=cp.einsum('si,di->sd',e,-self.location)/299792458.
            # Bilby computes (trigger + reference_offset) - delay. Reassociation as
            # trigger + (reference_offset - delay) changes GPS time by one FP64 ULP.
            if self.reference_index is not None and (not one_step or step==0): geocentre=arrival-delay[:,self.reference_index]
        cpsi,spsi=cp.cos(psi),cp.sin(psi)
        x=cp.stack((-cpsi*s-spsi*c*sd,-cpsi*c+spsi*s*sd,spsi*cd),axis=1)
        y=cp.stack((spsi*s-cpsi*c*sd,spsi*c+cpsi*s*sd,cpsi*cd),axis=1)
        dx=cp.einsum('sj,dij->sdi',x,self.response);dy=cp.einsum('sj,dij->sdi',y,self.response)
        fp=cp.sum(x[:,None,:]*dx-y[:,None,:]*dy,axis=2)
        fc=cp.sum(x[:,None,:]*dy+y[:,None,:]*dx,axis=2)
        # Match the public CPU floating GPS-time arithmetic explicitly.
        dt=geocentre[:,None]-self.start+delay
        return fp,fc,dt,geocentre

    def calibration_factor(self,physical):
        cp=self.cp
        nodes=self.calibration_mean[None,:]+self.calibration_sigma[None,:]*physical[:,15:]
        factors=[]
        for d in range(self.ndet):
            amplitude=nodes[:,20*d:20*d+10]@self.calibration_basis[d]
            phase=nodes[:,20*d+10:20*d+20]@self.calibration_basis[d]
            factors.append((1+amplitude)*(2+1j*phase)/(2-1j*phase))
        return cp.stack(factors,axis=1)

    def likelihood_from_waveforms_device(self,physical,waveforms):
        cp=self.cp;result=cp.empty(len(physical),dtype=cp.float64)
        for begin in range(0,len(physical),self.chunk_size):
            point=physical[begin:begin+self.chunk_size];wave=waveforms[begin:begin+len(point)]
            fp,fc,dt,_=self.response_and_delay(point)
            projected=(fp[:,:,None]*wave[:,None,0,:]+fc[:,:,None]*wave[:,None,1,:])
            projected*=cp.exp(-2j*math.pi*dt[:,:,None]*self.frequency[None,None,:])
            projected*=self.calibration_factor(point)
            terms=cp.real(self.weighted_data[None,:,:]*projected)-.5*self.inverse_psd[None,:,:]*cp.abs(projected)**2
            result[begin:begin+len(point)]=self.factor*cp.sum(terms,axis=(1,2),dtype=cp.float64)
        if bool(cp.any(~cp.isfinite(result))):raise RuntimeError('nonfinite event likelihood')
        return result

    def log_likelihood_physical(self,physical):
        return self.likelihood_from_waveforms_device(physical,self.waveforms_device(physical))

    def log_likelihood_and_prior_device(self,values):
        cp=self.cp;physical,prior,valid=self.physical_from_internal(values,cp)
        safe=cp.where(valid[:,None],physical,self.safe[None,:])
        ll=self.log_likelihood_physical(safe)
        return cp.where(valid,ll,-cp.inf),prior
    def log_likelihood_device(self,values):return self.log_likelihood_and_prior_device(values)[0]
    def log_prior_device(self,values):return self.physical_from_internal(values,self.cp)[1]
    def normalize_positions_device(self,values):
        result=values.copy()
        for i,period in PERIODS.items():result[...,i]=self.cp.mod(result[...,i],period)
        return result
    def position_difference_device(self,a,b):
        result=a-b
        for i,period in PERIODS.items():result[...,i]=self.cp.mod(result[...,i]+period/2,period)-period/2
        return result
    def close(self):self.pool.close()
