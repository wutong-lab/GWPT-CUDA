"""Experimental parallel tempering of the exact distance-transport target.

Independent ensembles contain contiguous temperature groups. Physical priors
and coordinate Jacobians are never tempered. All cached log likelihoods stay
untempered, including across swaps. Frozen metrics belong to temperature slots,
not to travelling particles. The original untempered sampler is preserved.
"""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
from .transport_sampler_candidate import TransportSampler,SOURCE

class TemperedTransportSampler(TransportSampler):
    def __init__(self,model,positions,metric_covariances,betas,seed=927715):
        super().__init__(model,positions,metric_covariances,seed)
        cp=self.cp;self.betas=np.asarray(betas,dtype=np.float64)
        if self.betas.ndim!=1 or self.betas[0]!=1 or np.any(np.diff(self.betas)>=0) or self.betas[-1]<=0:raise ValueError('invalid temperature ladder')
        self.temperatures=len(self.betas)
        if self.groups%self.temperatures:raise ValueError('temperature layout mismatch')
        self.ensembles=self.groups//self.temperatures
        self.beta=cp.asarray(np.tile(self.betas,self.ensembles))
        self.swap_counts=np.zeros((self.temperatures-1,2),dtype=np.int64)
        self.labels=cp.arange(self.groups*self.walkers).reshape(self.groups,self.walkers)
        self.visited_hot=cp.zeros(self.groups*self.walkers,dtype=cp.bool_)
        self.round_trips=cp.zeros(self.groups*self.walkers,dtype=cp.int64)

    def step(self,adapt=False):
        # The ineffective cold mirror is retained only at low frequency;
        # high-temperature prior draws provide the broad angular exploration.
        if self.iteration%16==15:self.move('inclination_prior',(8,),'inclination_prior',False)
        elif self.iteration%8==7:self.move('joint',SOURCE,'de',adapt)
        else:self.move('transport_metric',SOURCE,'metric',adapt)
        self.move('sky',(11,12,13,14),'de',adapt)
        self.move('calibration',tuple(range(15,self.dim)),'pcn',adapt)
        self.move('amplitude',(10,),'pcn_z',False)
        self.swap_temperatures();self.iteration+=1

    def swap_temperatures(self):
        cp=self.cp
        # Disjoint neighbor pairs; their parity alternates deterministically.
        # Each pair kernel separately obeys detailed balance for the product
        # of tempered targets. Random walker pairing avoids fixed lineages.
        for level in range(self.iteration%2,self.temperatures-1,2):
            a=cp.arange(self.ensembles)*self.temperatures+level;b=a+1
            key=f'{self.seed}:{self.iteration}:swap:{level}'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
            perm=cp.argsort(self.rng.random_sample((self.ensembles,self.walkers)),axis=1)
            w=cp.arange(self.walkers)[None,:];aa=a[:,None];bb=b[:,None]
            logratio=(self.betas[level]-self.betas[level+1])*(self.ll[bb,perm]-self.ll[aa,w])
            take=cp.log(self.rng.random_sample(logratio.shape))<logratio
            self.swap_counts[level]+=[int(take.sum()),take.size]
            for field in ('x','physical','ll','lp','waves','A','B','labels'):
                values=getattr(self,field);left=values[aa,w].copy();right=values[bb,perm].copy()
                mask=take[(...,)+(None,)*(left.ndim-2)]
                values[aa,w]=cp.where(mask,right,left);values[bb,perm]=cp.where(mask,left,right)
        hot=self.labels[self.temperatures-1::self.temperatures].ravel()
        cold=self.labels[::self.temperatures].ravel()
        self.visited_hot[hot]=True
        returning=cold[self.visited_hot[cold]]
        self.round_trips[returning]+=1;self.visited_hot[returning]=False

    def move(self,label,indices,kind,adapt):
        cp=self.cp;m=self.model;d=len(indices)
        if label not in self.scales:
            initial=2.38/math.sqrt(14) if kind=='metric' else (.95 if kind=='pcn_z' else (.5 if kind=='pcn' else .03))
            self.scales[label]=cp.full(self.groups,initial,dtype=cp.float64);self.counts[label]=[0,0]
        accepted=cp.zeros((self.groups,self.walkers),dtype=cp.bool_);block=cp.asarray(indices,dtype=cp.int64)
        for side in (0,1):
            key=f'{self.seed}:{self.iteration}:{label}:{side}'.encode();self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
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
                rho=self.scales[label][:,None,None];precision=self.beta[:,None,None] if kind=='pcn_z' else 1.
                values=cp.sqrt(1-rho*rho)*old[:,:,block]+rho*self.rng.standard_normal((self.groups,self.half,d))/cp.sqrt(precision)
                new[:,:,block]=values;hastings=.5*cp.sum(precision*(values**2-old[:,:,block]**2),axis=2)
            elif kind=='inclination_prior':
                theta=cp.arccos(2*self.rng.random_sample((self.groups,self.half))-1)
                new[:,:,8]=cp.log(theta)-cp.log(math.pi-theta)
                hastings=self.theta_logq(old[:,:,8],self.physical[:,active,8])-self.theta_logq(new[:,:,8],theta)
            else:raise ValueError('unsupported tempered move')
            new=m.normalize_positions_device(new)
            if kind=='pcn_z':result=self.z_only(new,active)
            else:
                wave=None if min(indices)<10 else self.waves[:,active].reshape(-1,2,len(m.frequency))
                result=self.transport.evaluate(new.reshape(-1,self.dim),wave)
            ll=result['log_likelihood'].reshape(self.groups,self.half);lp=result['log_prior'].reshape(self.groups,self.half)
            take=(cp.log(self.rng.random_sample((self.groups,self.half)))<self.beta[:,None]*(ll-self.ll[:,active])+lp-self.lp[:,active]+hastings)&result['valid'].reshape(self.groups,self.half)
            self.x[:,active]=cp.where(take[:,:,None],new,old);self.ll[:,active]=cp.where(take,ll,self.ll[:,active]);self.lp[:,active]=cp.where(take,lp,self.lp[:,active])
            self.physical[:,active]=cp.where(take[:,:,None],result['physical'].reshape(self.groups,self.half,self.dim),self.physical[:,active])
            self.waves[:,active]=cp.where(take[:,:,None,None],result['wave_at_reference'].reshape(self.groups,self.half,2,-1),self.waves[:,active])
            self.A[:,active]=cp.where(take,result['A'].reshape(self.groups,self.half),self.A[:,active]);self.B[:,active]=cp.where(take,result['B'].reshape(self.groups,self.half),self.B[:,active]);accepted[:,active]=take
        self.counts[label][0]+=int(accepted.sum());self.counts[label][1]+=self.groups*self.walkers
        if adapt and kind not in ('inclination_prior','pcn_z'):
            rate=accepted.mean(axis=1);gain=min(.1,1/math.sqrt(self.iteration+10));hi=.95 if kind=='pcn' else 3.
            self.scales[label]=cp.clip(self.scales[label]*cp.exp(gain*(rate-.234)),1e-5,hi)

    def summary(self):
        row=super().summary();row.update(betas=self.betas.tolist(),independent_ensembles=self.ensembles,
            swap_acceptance=[int(a)/int(n) if n else None for a,n in self.swap_counts],
            hot_to_cold_returns=int(self.round_trips.sum()),particles_with_hot_to_cold_return=int((self.round_trips>0).sum()))
        row['cold_logL_quantiles']=np.quantile(self.ll[::self.temperatures].get(),[0,.1,.5,.9,1],axis=1).T.tolist()
        return row

    def save(self,path):
        path=Path(path);temporary=path.with_suffix('.tmp')
        meta={'iteration':self.iteration,'seed':self.seed,'counts':self.counts,'scale_names':list(self.scales),'metric_hash':self.metric_hash,
            'coordinate':'tempered-distance-amplitude-transport','reference_distance':self.transport.reference_distance,'betas':self.betas.tolist()}
        with temporary.open('wb') as f:
            np.savez(f,positions=self.x.get(),physical=self.physical.get(),log_likelihood=self.ll.get(),log_prior=self.lp.get(),
                scales=np.stack([v.get() for v in self.scales.values()]),metadata=np.array(json.dumps(meta)),swap_counts=self.swap_counts,
                labels=self.labels.get(),visited_hot=self.visited_hot.get(),round_trips=self.round_trips.get())
            f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)

    @classmethod
    def load(cls,model,path,metric_covariances):
        with np.load(path) as z:
            meta=json.loads(str(z['metadata']))
            if meta['coordinate']!='tempered-distance-amplitude-transport' or meta['reference_distance']!=500:raise RuntimeError('wrong tempered checkpoint')
            obj=cls(model,z['positions'],metric_covariances,meta['betas'],meta['seed'])
            if obj.metric_hash!=meta['metric_hash']:raise RuntimeError('tempered metric identity differs')
            if np.max(abs(obj.ll.get()-z['log_likelihood']))>1e-8 or np.max(abs(obj.lp.get()-z['log_prior']))>1e-10:raise RuntimeError('tempered resume target differs')
            obj.iteration=meta['iteration'];obj.counts=meta['counts'];obj.scales={k:model.cp.asarray(v) for k,v in zip(meta['scale_names'],z['scales'])}
            obj.swap_counts=z['swap_counts'].copy()
            for key in ('labels','visited_hot','round_trips'):setattr(obj,key,model.cp.asarray(z[key]))
        return obj
