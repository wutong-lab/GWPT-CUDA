"""Single-event released priors and calibration; all hot likelihood math on GPU."""
from pathlib import Path
import math
import numpy as np

SOURCE_NAMES=('chirp_mass','mass_ratio','a_1','a_2','tilt_1','tilt_2','phi_12','phi_jl',
              'theta_jn','phase','luminosity_distance','L1_time_offset','ra','dec','psi')
PERIODS={6:2*math.pi,7:2*math.pi,9:2*math.pi,12:2*math.pi,14:math.pi}
import json
_EVENT_CONTRACT=json.loads((Path(__file__).resolve().parents[2]/'results/EVENT_PREPARATION.json').read_text())
BOUNDS=tuple(tuple(x) for x in _EVENT_CONTRACT['source_bounds'])
SOURCE_NAMES=SOURCE_NAMES[:11]+(_EVENT_CONTRACT['time_reference']+'_time_offset',)+SOURCE_NAMES[12:]
BLOCKS=((0,1),(2,3,4,5,6,7),(8,9,10),(11,12,13,14),
        tuple(range(15,25)),tuple(range(25,35)),tuple(range(35,45)),tuple(range(45,55)))


class EventPosterior:
    def __init__(self,root,chunk_size=384,waveform_heap_bytes=2*1024**3,waveform_stack_bytes=65536):
        from gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
        preload_cuda_runtime()
        import cupy as cp
        from .phenomxphmst_cuda import PhenomXPHMSpinTaylorCuda
        self.cp=cp;self.root=Path(root);self.chunk_size=chunk_size
        import json
        self.contract=json.loads((self.root/'results/EVENT_PREPARATION.json').read_text())
        with np.load(self.root/'inputs/EVENT_PREPARED.npz',allow_pickle=False) as data:
            self.data={key:data[key].copy() for key in data.files if key!='official_posterior'}
        for name in ('frequency','response','location','calibration_basis','calibration_mean',
                     'calibration_sigma','distance_grid','distance_density'):
            setattr(self,name,cp.asarray(self.data[name],dtype=cp.float64))
        self.weighted_data=cp.asarray(self.data['strain'].conj()*self.data['mask']/self.data['psd'],dtype=cp.complex128)
        self.inverse_psd=cp.asarray(self.data['mask']/self.data['psd'],dtype=cp.float64)
        self.time_reference_index=self.contract['detectors'].index(self.contract['time_reference'])
        self.gmst_trigger=float(self.data['gmst_trigger']);self.trigger=float(self.data['trigger_time'])
        self.start=float(self.data['start_time']);self.factor=4./self.contract['duration']
        self.waveform=PhenomXPHMSpinTaylorCuda(self.frequency,self.contract['reference_frequency'],self.contract['waveform_minimum_frequency'],malloc_heap_bytes=waveform_heap_bytes,
                                            stack_bytes=waveform_stack_bytes)
        source=(self.root/'src/gwpe_cuda/event_coordinates_generated.cuh').read_text()
        if not 18.<=self.contract['reference_frequency']<=21.:raise RuntimeError('reference frequency outside validated campaign range')
        self.coordinate_module=cp.RawModule(code=source,options=('--std=c++17','--fmad=false'),backend='nvrtc')
        self.coordinates=self.coordinate_module.get_function('event_coordinates')
        self.names=SOURCE_NAMES+tuple(str(value)+'_standardized' for value in self.data['calibration_names'])
        self.safe=cp.asarray(self.contract['safe_physical_point']+[0.]*40,dtype=cp.float64)
        self._cache_slots={};self._cache=None;self._active_slot=None
        self._pending_wave=None;self._pending_source=False
        self._waveform_states=0;self._reused_waveform_states=0

    def physical_from_internal(self,values,xp):
        if values.dtype!=xp.float64 or values.ndim!=2 or values.shape[1]!=55:raise TypeError('strict FP64 [state,55] required')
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

    def raw_coordinates(self,physical):
        cp=self.cp;raw=cp.empty((len(physical),11),dtype=cp.float64)
        self.coordinates(((len(physical)+127)//128,),(128,),(cp.ascontiguousarray(physical),raw,np.int32(len(physical))))
        return raw

    def response_and_delay(self,physical):
        cp=self.cp
        ra,dec,psi=physical[:,12],physical[:,13],physical[:,14]
        arrival=self.trigger+physical[:,11]
        geocentre=arrival.copy()
        # L1 time is the prior coordinate. Fixed-point updates convert to
        # geocentre time; the sidereal polynomial is linear to this accuracy
        # over the released 0.2-second time interval.
        for _ in range(4):
            gmst=self.gmst_trigger+7.29211585530659e-5*(geocentre-self.trigger)
            gha=gmst-ra;c,s=cp.cos(gha),cp.sin(gha);cd,sd=cp.cos(dec),cp.sin(dec)
            e=cp.stack((cd*c,-cd*s,sd),axis=1)
            delay=cp.einsum('si,di->sd',e,-self.location)/299792458.
            # Bilby computes (trigger + L1_offset) - delay. Reassociation as
            # trigger + (L1_offset - delay) changes GPS time by one FP64 ULP.
            geocentre=arrival-delay[:,self.time_reference_index]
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
        for d in range(2):
            amplitude=nodes[:,20*d:20*d+10]@self.calibration_basis[d]
            phase=nodes[:,20*d+10:20*d+20]@self.calibration_basis[d]
            factors.append((1+amplitude)*(2+1j*phase)/(2-1j*phase))
        return cp.stack(factors,axis=1)

    def waveforms_device(self,physical):
        cp=self.cp;output=cp.empty((len(physical),2,len(self.frequency)),dtype=cp.complex128)
        for begin in range(0,len(physical),self.chunk_size):
            point=physical[begin:begin+self.chunk_size]
            raw=self.raw_coordinates(point)
            wave,status=self.waveform.evaluate_device(raw)
            if bool(cp.any(status!=0)):raise RuntimeError('native full waveform numerical failure; cannot be treated as prior rejection')
            output[begin:begin+len(point)]=wave
        self._waveform_states+=len(physical)
        return output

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

    def activate_cache_slot(self,slot,positions,resume_state=None):
        """Select an independent ensemble's resident cache at a checkpoint."""
        cp=self.cp;self._active_slot=int(slot)
        self._cache=self._cache_slots.get(int(slot))
        if self._cache is None and resume_state is not None:
            values=cp.asarray(positions,dtype=cp.float64)
            physical,prior,valid=self.physical_from_internal(values.reshape(-1,55),cp)
            if not bool(cp.all(valid)):raise RuntimeError('resumed committed positions are outside prior')
            wave=self.waveforms_device(physical).reshape(*values.shape[:2],2,len(self.frequency))
            score=self.likelihood_from_waveforms_device(physical,wave.reshape(-1,2,len(self.frequency)))
            difference=float(cp.max(cp.abs(score.reshape(values.shape[:2])-cp.asarray(resume_state.log_likelihood))).get())
            if difference>.01:raise RuntimeError('new integrator likelihood differs from the saved state by more than .01')
            previous_solver_difference=difference
            refreshed=difference>1e-8
            if refreshed:
                # Numerical integration changed within the paired CPU gate.
                # Positions, RNG, counters and prior are retained; use fresh
                # likelihood values consistently for all resumed proposals.
                from dataclasses import replace
                resume_state=replace(resume_state,log_likelihood=score.reshape(values.shape[:2]).get())
                difference=0.0
            self._cache={'waves':wave,'versions':cp.asarray(resume_state.state_versions,dtype=cp.int64)}
            self._cache['resume_score_maximum_difference']=difference
            self._cache['previous_solver_resume_score_maximum_difference']=previous_solver_difference
            self._cache['resume_log_likelihood_refreshed']=refreshed
            self._cache_slots[int(slot)]=self._cache
        if self._cache is not None and resume_state is not None:
            if not bool(cp.all(self._cache['versions']==cp.asarray(resume_state.state_versions))):
                raise RuntimeError('ensemble waveform cache does not match resumed state versions')
        return resume_state

    def ptde_initialize_device(self,positions):
        cp=self.cp;shape=positions.shape[:2]
        physical,prior,valid=self.physical_from_internal(positions.reshape(-1,55),cp)
        safe=cp.where(valid[:,None],physical,self.safe[None,:])
        wave=self.waveforms_device(safe)
        scores=self.likelihood_from_waveforms_device(safe,wave)
        self._cache={'waves':wave.reshape(*shape,2,len(self.frequency)),
                     'versions':cp.zeros(shape,dtype=cp.int64)}
        self._cache_slots[self._active_slot]=self._cache
        return cp.where(valid,scores,-cp.inf).reshape(shape),prior.reshape(shape)

    def ptde_evaluate_proposal_device(self,proposal,*,active_walkers,active_start,
                                      block_indices_host,state_versions):
        cp=self.cp
        if self._cache is None:raise RuntimeError('proposal requested without an ensemble cache')
        if not bool(cp.all(self._cache['versions']==state_versions)):
            raise RuntimeError('waveform cache state version mismatch before proposal')
        physical,prior,valid=self.physical_from_internal(proposal,cp)
        safe=cp.where(valid[:,None],physical,self.safe[None,:])
        self._pending_source=bool(np.any(np.asarray(block_indices_host)<11))
        temperatures=self._cache['waves'].shape[0];half=len(active_walkers)
        if self._pending_source:wave=self.waveforms_device(safe)
        else:
            wave=self._cache['waves'][:,active_walkers,:,:].reshape(-1,2,len(self.frequency))
            self._reused_waveform_states+=len(proposal)
        self._pending_wave=wave.reshape(temperatures,half,2,len(self.frequency))
        score=self.likelihood_from_waveforms_device(safe,wave)
        return cp.where(valid,score,-cp.inf),prior

    def ptde_state_changed_device(self,*,event,state_versions,accepted=None,**kwargs):
        cp=self.cp
        if event=='initialize':
            if self._cache is None or not bool(cp.all(self._cache['versions']==state_versions)):
                raise RuntimeError('initialized or resumed cache version mismatch')
            return
        if accepted is None:raise RuntimeError('acceptance mask missing from state update')
        if event=='proposal_accept':
            if self._pending_source:
                walkers=kwargs['active_walkers']
                previous=self._cache['waves'][:,walkers,:,:]
                self._cache['waves'][:,walkers,:,:]=cp.where(accepted[:,:,None,None],self._pending_wave,previous)
            self._pending_wave=None
        elif event=='replica_swap':
            lower=kwargs['lower_temperature'];upper=kwargs['upper_temperature']
            first=self._cache['waves'][lower].copy();second=self._cache['waves'][upper].copy()
            self._cache['waves'][lower]=cp.where(accepted[:,None,None],second,first)
            self._cache['waves'][upper]=cp.where(accepted[:,None,None],first,second)
        else:raise RuntimeError('unsupported cache state event '+event)
        self._cache['versions']=state_versions.copy()

    def ptde_cache_diagnostics_device(self,*,state_versions):
        consistent=bool(self.cp.all(self._cache['versions']==state_versions))
        if not consistent:raise RuntimeError('cache versions inconsistent at committed checkpoint')
        return {'state_versions_consistent':consistent,'waveform_states':self._waveform_states,
                'waveform_states_reused':self._reused_waveform_states,'active_ensemble':self._active_slot,
                'cache_scope':'source polarizations; full source update for coordinates 0..10',
                'science_changed':False,'resume_score_maximum_difference':self._cache.get('resume_score_maximum_difference'),
                'previous_solver_resume_score_maximum_difference':self._cache.get('previous_solver_resume_score_maximum_difference'),
                'resume_log_likelihood_refreshed':self._cache.get('resume_log_likelihood_refreshed',False)}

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
    def close(self):self.waveform.close()
