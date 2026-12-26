"""Unvalidated CUDA sampler in the exactly transformed distance coordinate."""
import hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from .amplitude_transport_candidate import AmplitudeTransport
from .repair_random import RandomStream

SOURCE=tuple(j for j in range(15) if j!=10)


def build_metrics(transport,positions,prior_covariances):
    cp=transport.cp;m=transport.base;start=time.perf_counter()
    shape=positions.shape[:2];anchors=np.asarray(positions).reshape(-1,positions.shape[-1])
    priors=np.asarray(prior_covariances).reshape(-1,14,14);output=[];epsilon=1e-4
    for begin in range(0,len(anchors),16):
        a=anchors[begin:begin+16];k=len(a)
        perturb=np.repeat(a[:,None,None,:],14,axis=1).repeat(2,axis=2)
        for j,index in enumerate(SOURCE):perturb[:,j,0,index]+=epsilon;perturb[:,j,1,index]-=epsilon
        h,result=transport.signal_at_transformed(cp.asarray(perturb.reshape(-1,positions.shape[-1])))
        if not bool(cp.all(result['valid'])):raise RuntimeError('invalid transported metric perturbation')
        h=h.reshape(k,14,2,m.ndet,-1);jac=(h[:,:,0]-h[:,:,1])/(2*epsilon)
        fisher=(m.factor*cp.einsum('kicf,kjcf,cf->kij',jac.conj(),jac,m.inverse_psd).real).get()
        del h,jac,result
        for f,prior in zip(fisher,priors[begin:begin+k]):
            chol=np.linalg.cholesky(prior);white=chol.T@f@chol;v,u=np.linalg.eigh((white+white.T)/2);v=np.maximum(v,0)
            a=chol@u;cov=(a/(1+v)[None,:])@a.T;cov=(cov+cov.T)/2
            cov+=np.eye(14)*max(np.diag(cov).max()*1e-13,1e-16)
            np.linalg.cholesky(cov);output.append(cov)
    return np.stack(output).reshape(*shape,14,14),{'seconds':time.perf_counter()-start,'anchors':len(anchors),
        'scope':'Frozen per-walker metric from the actual distance-transported signal, source dimensions exclude z. Target always evaluated exactly.'}


class TransportSampler:
    def __init__(self,model,positions,metric_covariances,seed=731817):
        self.model=model;self.cp=model.cp;cp=self.cp;self.transport=AmplitudeTransport(model)
        self.x=cp.asarray(positions,dtype=cp.float64).copy();self.groups,self.walkers,self.dim=self.x.shape
        if self.dim!=model.ndim or self.walkers%2 or self.walkers<8:raise ValueError('invalid ensemble shape')
        self.half=self.walkers//2;self.groups_device=cp.arange(self.groups)[:,None]
        metric_covariances=np.asarray(metric_covariances,dtype=np.float64)
        if metric_covariances.shape!=(self.groups,self.walkers,14,14):raise ValueError('metric identity shape mismatch')
        self.metric_hash=hashlib.sha256(metric_covariances.tobytes()).hexdigest()
        self.chol=cp.asarray(np.linalg.cholesky(metric_covariances))
        result=self.transport.evaluate(self.x.reshape(-1,self.dim))
        if not bool(cp.all(result['valid'])):raise RuntimeError('initial transported state invalid')
        self.ll=result['log_likelihood'].reshape(self.groups,self.walkers)
        self.lp=result['log_prior'].reshape(self.groups,self.walkers)
        self.physical=result['physical'].reshape(self.x.shape)
        self.waves=result['wave_at_reference'].reshape(self.groups,self.walkers,2,-1)
        self.A=result['A'].reshape(self.groups,self.walkers);self.B=result['B'].reshape(self.groups,self.walkers)
        self.seed=int(seed);self.rng=RandomStream(seed);self.iteration=0;self.scales={};self.counts={}

    def step(self,adapt=False):
        if self.iteration%16 in (3,11):self.move('inclination_mirror',(8,9),'mirror',False)
        elif self.iteration%16==15:self.move('inclination_prior',(8,),'inclination_prior',adapt)
        elif self.iteration%4==3:self.move('joint',SOURCE,'de',adapt)
        else:self.move('transport_metric',SOURCE,'metric',adapt)
        self.move('sky',(11,12,13,14),'de',adapt)
        self.move('calibration',tuple(range(15,self.dim)),'pcn',adapt)
        self.move('amplitude',(10,),'pcn_z',False)
        self.iteration+=1

    def theta_logq(self,x,theta):
        cp=self.cp
        return cp.log(cp.sin(theta))-cp.logaddexp(0,x)-cp.logaddexp(0,-x)

    def mirror_proposal(self,x,physical,sign):
        """Involutive hemisphere/phase jump with unit absolute Jacobian.

        The phase shift is odd in cos(theta_JN), depends only on unchanged
        sky/polarization variables, and not on phase. Each sign is a separate
        involution; the signs are mixed with fixed equal probabilities. The
        quadrupole motivation affects efficiency only: full XPHM-ST evaluates
        the actual target, including precession and higher modes.
        """
        cp=self.cp
        fp,fc,_,_=self.model.response_and_delay(physical.reshape(-1,self.dim))
        channel = min(1, self.model.ndet - 1)
        u=cp.cos(physical[...,8]);angle=cp.arctan2(fc[:,channel].reshape(u.shape)*u,.5*fp[:,channel].reshape(u.shape)*(1+u*u))
        result=x.copy();result[...,8]=-x[...,8];result[...,9]+=sign*angle
        return self.model.normalize_positions_device(result)

    def z_only(self,new,active):
        cp=self.cp;t=self.transport;A=self.A[:,active];B=self.B[:,active]
        root=cp.sqrt(B);denominator=new[:,:,10]+A/root
        d=t.reference_distance*root/cp.where(denominator>0,denominator,1)
        valid=(denominator>0)&(d>t.lo)&(d<t.hi)&cp.isfinite(d)
        d=cp.where(valid,d,t.reference_distance);old_d=self.physical[:,active,10]
        lp=self.lp[:,active]+t.log_distance_density(d.ravel()).reshape(d.shape)-t.log_distance_density(old_d.ravel()).reshape(old_d.shape)+2*cp.log(d/old_d)
        ll=.5*A*A/B-.5*new[:,:,10]**2
        physical=self.physical[:,active].copy();physical[:,:,10]=d
        return {'physical':physical.reshape(-1,self.dim),'log_prior':cp.where(valid,lp,-cp.inf).ravel(),
            'log_likelihood':cp.where(valid,ll,-cp.inf).ravel(),'valid':valid.ravel(),
            'wave_at_reference':self.waves[:,active].reshape(-1,2,len(self.model.frequency)),'A':A.ravel(),'B':B.ravel()}

    def move(self,label,indices,kind,adapt):
        cp=self.cp;m=self.model;d=len(indices)
        if label not in self.scales:
            initial=2.38/math.sqrt(14) if kind=='metric' else (.95 if kind=='pcn_z' else (.5 if kind=='pcn' else .03))
            self.scales[label]=cp.full(self.groups,initial,dtype=cp.float64);self.counts[label]=[0,0]
        accepted=cp.zeros((self.groups,self.walkers),dtype=cp.bool_)
        block=cp.asarray(indices,dtype=cp.int64)
        for side in (0,1):
            key=f'{self.seed}:{self.iteration}:{label}:{side}'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
            active=cp.arange(side*self.half,(side+1)*self.half);old=self.x[:,active];new=old.copy()
            hastings=cp.zeros((self.groups,self.half),dtype=cp.float64)
            if kind=='metric':
                z=self.rng.standard_normal((self.groups,self.half,14))
                new[:,:,block]+=self.scales[label][:,None,None]*cp.einsum('gwij,gwj->gwi',self.chol[:,active],z)
            elif kind=='de':
                a=self.rng.randint(0,self.half,size=(self.groups,self.half),dtype=cp.int64)
                b=self.rng.randint(0,self.half-1,size=(self.groups,self.half),dtype=cp.int64);b+=b>=a
                first=self.x[self.groups_device,a+(1-side)*self.half];second=self.x[self.groups_device,b+(1-side)*self.half]
                diff=m.position_difference_device(first,second)[:,:,block]
                new[:,:,block]+=self.scales[label][:,None,None]*diff+1e-6*self.rng.standard_normal((self.groups,self.half,d))
            elif kind in ('pcn','pcn_z'):
                rho=self.scales[label][:,None,None]
                values=cp.sqrt(1-rho*rho)*old[:,:,block]+rho*self.rng.standard_normal((self.groups,self.half,d))
                new[:,:,block]=values;hastings=.5*cp.sum(values**2-old[:,:,block]**2,axis=2)
            elif kind=='inclination_prior':
                theta=cp.arccos(2*self.rng.random_sample((self.groups,self.half))-1)
                new[:,:,8]=cp.log(theta)-cp.log(math.pi-theta)
                hastings=self.theta_logq(old[:,:,8],self.physical[:,active,8])-self.theta_logq(new[:,:,8],theta)
            elif kind=='mirror':
                sign=cp.where(self.rng.random_sample((self.groups,self.half))<.5,-1.,1.)
                new=self.mirror_proposal(old,self.physical[:,active],sign)
            else:raise ValueError('unsupported transport move')
            new=m.normalize_positions_device(new)
            if kind=='pcn_z':result=self.z_only(new,active)
            else:
                wave=None if min(indices)<10 else self.waves[:,active].reshape(-1,2,len(m.frequency))
                result=self.transport.evaluate(new.reshape(-1,self.dim),wave)
            ll=result['log_likelihood'].reshape(self.groups,self.half);lp=result['log_prior'].reshape(self.groups,self.half)
            take=(cp.log(self.rng.random_sample((self.groups,self.half)))<ll-self.ll[:,active]+lp-self.lp[:,active]+hastings)&result['valid'].reshape(self.groups,self.half)
            self.x[:,active]=cp.where(take[:,:,None],new,old)
            self.ll[:,active]=cp.where(take,ll,self.ll[:,active]);self.lp[:,active]=cp.where(take,lp,self.lp[:,active])
            self.physical[:,active]=cp.where(take[:,:,None],result['physical'].reshape(self.groups,self.half,self.dim),self.physical[:,active])
            self.waves[:,active]=cp.where(take[:,:,None,None],result['wave_at_reference'].reshape(self.groups,self.half,2,-1),self.waves[:,active])
            self.A[:,active]=cp.where(take,result['A'].reshape(self.groups,self.half),self.A[:,active])
            self.B[:,active]=cp.where(take,result['B'].reshape(self.groups,self.half),self.B[:,active]);accepted[:,active]=take
        self.counts[label][0]+=int(accepted.sum());self.counts[label][1]+=self.groups*self.walkers
        if adapt and kind not in ('inclination_prior','pcn_z','mirror'):
            rate=accepted.mean(axis=1);gain=min(.1,1/math.sqrt(self.iteration+10));hi=.95 if kind=='pcn' else 3.
            self.scales[label]=cp.clip(self.scales[label]*cp.exp(gain*(rate-.234)),1e-5,hi)

    def summary(self):
        return {'iteration':self.iteration,'coordinate':'exact distance-amplitude transport','rng_backend':self.rng.backend,
            'acceptance':{k:a/n for k,(a,n) in self.counts.items()},'scales':{k:v.get().tolist() for k,v in self.scales.items()},
            'logL_quantiles_by_ensemble':np.quantile(self.ll.get(),[0,.1,.5,.9,1],axis=1).T.tolist()}

    def audit_cache(self):
        cp=self.cp;fresh=self.transport.evaluate(self.x.reshape(-1,self.dim))
        wave=fresh['wave_at_reference'];stored=self.waves.reshape(wave.shape)
        result={'maximum_logL_error':float(cp.max(abs(fresh['log_likelihood']-self.ll.ravel()))),
            'maximum_logprior_error':float(cp.max(abs(fresh['log_prior']-self.lp.ravel()))),
            'maximum_distance_relative_error':float(cp.max(abs(fresh['physical'][:,10]/self.physical[:,:,10].ravel()-1))),
            'maximum_relative_wave_error':float(cp.max(cp.sqrt(cp.sum(abs(wave-stored)**2,axis=(1,2))/cp.sum(abs(wave)**2,axis=(1,2)))))}
        if result['maximum_logL_error']>1e-8 or result['maximum_logprior_error']>1e-10 or result['maximum_distance_relative_error']>1e-10 or result['maximum_relative_wave_error']>1e-11:raise RuntimeError('transport cache mismatch: '+str(result))
        return result

    def save(self,path):
        path=Path(path);temporary=path.with_suffix('.tmp')
        metadata={'iteration':self.iteration,'seed':self.seed,'counts':self.counts,'scale_names':list(self.scales),
            'metric_hash':self.metric_hash,'coordinate':'distance-amplitude-transport','reference_distance':self.transport.reference_distance}
        with temporary.open('wb') as f:
            np.savez(f,positions=self.x.get(),physical=self.physical.get(),log_likelihood=self.ll.get(),log_prior=self.lp.get(),
                scales=np.stack([v.get() for v in self.scales.values()]),metadata=np.array(json.dumps(metadata)))
            f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)

    @classmethod
    def load(cls,model,path,metric_covariances):
        with np.load(path) as z:
            meta=json.loads(str(z['metadata']))
            if meta['coordinate']!='distance-amplitude-transport' or meta['reference_distance']!=500:raise RuntimeError('unknown checkpoint coordinate')
            obj=cls(model,z['positions'],metric_covariances,meta['seed'])
            if obj.metric_hash!=meta['metric_hash']:raise RuntimeError('frozen metric differs')
            if np.max(abs(obj.ll.get()-z['log_likelihood']))>1e-8 or np.max(abs(obj.lp.get()-z['log_prior']))>1e-10:raise RuntimeError('transport resume target differs')
            obj.iteration=meta['iteration'];obj.counts=meta['counts'];obj.scales={k:model.cp.asarray(v) for k,v in zip(meta['scale_names'],z['scales'])}
        return obj
