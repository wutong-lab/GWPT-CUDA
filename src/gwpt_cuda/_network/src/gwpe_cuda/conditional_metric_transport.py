"""Frozen metric bank with an exact state-dependent component-selection MH.

Draw j ~ w_j(x), then y ~ N(x, s^2 C_j), and accept with
pi_beta(y) w_j(y) / [pi_beta(x) w_j(x)]. The Gaussian component is symmetric
(also after wrapping periodic coordinates). Summing these reversible component
flows preserves the exact target. The selected label is discarded after the
move, so temperature exchange needs no auxiliary-weight correction. Anchors,
covariances and width are fixed throughout retained sampling.
"""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
from .tempered_transport_candidate import TemperedTransportSampler
from .transport_sampler_candidate import SOURCE
from .event_inference import PERIODS

class ConditionalMetricSampler(TemperedTransportSampler):
    metric_policy='frozen_bank_conditional_component_MH_v1'

    def __init__(self,model,positions,metric_covariances,betas,seed=927715,anchors=None,width=.35,bank_size=None):
        super().__init__(model,positions,metric_covariances,betas,seed)
        if not .05<=width<=5:raise ValueError('invalid frozen selection width')
        self.width=float(width);self.bank_size=bank_size
        self._set_bank(metric_covariances,positions if anchors is None else anchors)

    def _set_bank(self,covariances,anchors):
        cp=self.cp;covariances=np.asarray(covariances,dtype=np.float64);anchors=np.asarray(anchors,dtype=np.float64)
        if anchors.shape!=self.x.shape or covariances.shape!=(self.groups,self.walkers,14,14):raise ValueError('bank shape differs')
        self.anchors=anchors.copy();self.anchor_hash=hashlib.sha256(self.anchors.tobytes()).hexdigest()
        self.metric_hash=hashlib.sha256(covariances.tobytes()).hexdigest();chol=np.linalg.cholesky(covariances)
        self.chol=cp.asarray(chol)
        centers=anchors.reshape(self.ensembles,self.temperatures,self.walkers,self.dim).transpose(1,0,2,3).reshape(self.temperatures,-1,self.dim)
        bank=chol.reshape(self.ensembles,self.temperatures,self.walkers,14,14).transpose(1,0,2,3,4).reshape(self.temperatures,-1,14,14)
        widths=np.std(centers[...,SOURCE],axis=1)
        for j,index in enumerate(SOURCE):
            if index in PERIODS:widths[:,j]=PERIODS[index]/math.sqrt(12)
        widths=np.maximum(widths,1e-3)*self.width
        count=len(centers[0]) if self.bank_size is None else int(self.bank_size)
        if not 1<=count<=len(centers[0]):raise ValueError('invalid bank size')
        self.centers=cp.asarray(centers[:,:count]);self.bank_chol=cp.asarray(bank[:,:count]);self.widths=cp.asarray(widths)
        self.temperature_index=cp.arange(self.groups)%self.temperatures

    def refresh_metrics_during_warmup(self,covariances):
        """Only discarded warmup may call this; retained moves never update it."""
        self._set_bank(covariances,self.x.get())

    def component_logweights(self,values):
        cp=self.cp
        if self.centers.shape[1]==1:return cp.zeros((*values.shape[:2],1),dtype=cp.float64)
        diff=self.model.position_difference_device(values[:,:,None,:],self.centers[self.temperature_index,None,:,:])[...,cp.asarray(SOURCE)]
        score=-.5*cp.sum((diff/self.widths[self.temperature_index,None,None,:])**2,axis=-1)
        peak=score.max(axis=-1,keepdims=True)
        return score-peak-cp.log(cp.exp(score-peak).sum(axis=-1,keepdims=True))

    def move(self,label,indices,kind,adapt):
        if kind!='metric':return super().move(label,indices,kind,adapt)
        if tuple(indices)!=SOURCE:raise ValueError('conditional metric requires full source block')
        cp=self.cp;m=self.model
        if label not in self.scales:
            self.scales[label]=cp.full(self.groups,2.38/math.sqrt(14),dtype=cp.float64);self.counts[label]=[0,0]
        accepted=cp.zeros((self.groups,self.walkers),dtype=cp.bool_);block=cp.asarray(SOURCE)
        for side in (0,1):
            key=f'{self.seed}:{self.iteration}:{label}:{side}'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
            active=cp.arange(side*self.half,(side+1)*self.half);old=self.x[:,active];new=old.copy()
            normal=self.rng.standard_normal((self.groups,self.half,14));logw=self.component_logweights(old)
            if self.centers.shape[1]==1:chosen=cp.zeros((self.groups,self.half),dtype=cp.int64)
            else:
                cdf=cp.cumsum(cp.exp(logw),axis=-1);cdf[:,:,-1]=1.
                chosen=cp.sum(self.rng.random_sample((self.groups,self.half,1))>cdf,axis=-1)
            chol=self.bank_chol[self.temperature_index[:,None],chosen]
            new[:,:,block]+=self.scales[label][:,None,None]*cp.einsum('gwij,gwj->gwi',chol,normal)
            new=m.normalize_positions_device(new)
            reverse=self.component_logweights(new)
            correction=cp.take_along_axis(reverse-logw,chosen[:,:,None],axis=-1)[:,:,0]
            result=self.transport.evaluate(new.reshape(-1,self.dim))
            ll=result['log_likelihood'].reshape(self.groups,self.half);lp=result['log_prior'].reshape(self.groups,self.half)
            ratio=self.beta[:,None]*(ll-self.ll[:,active])+lp-self.lp[:,active]+correction
            take=(cp.log(self.rng.random_sample((self.groups,self.half)))<ratio)&result['valid'].reshape(self.groups,self.half)
            self.x[:,active]=cp.where(take[:,:,None],new,old);self.ll[:,active]=cp.where(take,ll,self.ll[:,active]);self.lp[:,active]=cp.where(take,lp,self.lp[:,active])
            self.physical[:,active]=cp.where(take[:,:,None],result['physical'].reshape(self.groups,self.half,self.dim),self.physical[:,active])
            self.waves[:,active]=cp.where(take[:,:,None,None],result['wave_at_reference'].reshape(self.groups,self.half,2,-1),self.waves[:,active])
            self.A[:,active]=cp.where(take,result['A'].reshape(self.groups,self.half),self.A[:,active]);self.B[:,active]=cp.where(take,result['B'].reshape(self.groups,self.half),self.B[:,active]);accepted[:,active]=take
        self.counts[label][0]+=int(accepted.sum());self.counts[label][1]+=self.groups*self.walkers
        if adapt:
            gain=min(.1,1/math.sqrt(self.iteration+10))
            self.scales[label]=cp.clip(self.scales[label]*cp.exp(gain*(accepted.mean(axis=1)-.234)),1e-5,3.)

    def summary(self):
        row=super().summary();row.update(metric_policy=self.metric_policy,bank_components_per_temperature=int(self.centers.shape[1]),selection_width=self.width,anchor_sha256=self.anchor_hash);return row

    def save(self,path):
        path=Path(path);temporary=path.with_suffix('.tmp')
        meta={'iteration':self.iteration,'seed':self.seed,'counts':self.counts,'scale_names':list(self.scales),'metric_hash':self.metric_hash,
            'coordinate':'conditional-metric-tempered-distance-amplitude-transport','metric_policy':self.metric_policy,
            'reference_distance':self.transport.reference_distance,'betas':self.betas.tolist(),'anchor_hash':self.anchor_hash,'width':self.width,'bank_size':self.bank_size}
        with temporary.open('wb') as f:
            np.savez(f,positions=self.x.get(),physical=self.physical.get(),log_likelihood=self.ll.get(),log_prior=self.lp.get(),
                scales=np.stack([v.get() for v in self.scales.values()]),metadata=np.array(json.dumps(meta)),swap_counts=self.swap_counts,
                labels=self.labels.get(),visited_hot=self.visited_hot.get(),round_trips=self.round_trips.get(),anchors=self.anchors)
            f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)

    @classmethod
    def load(cls,model,path,metric_covariances):
        with np.load(path) as z:
            meta=json.loads(str(z['metadata']))
            if meta['coordinate']!='conditional-metric-tempered-distance-amplitude-transport' or meta.get('metric_policy')!=cls.metric_policy or meta['reference_distance']!=500:raise RuntimeError('wrong conditional-metric checkpoint')
            obj=cls(model,z['positions'],metric_covariances,meta['betas'],meta['seed'],anchors=z['anchors'],width=meta['width'],bank_size=meta['bank_size'])
            if obj.metric_hash!=meta['metric_hash'] or obj.anchor_hash!=meta['anchor_hash']:raise RuntimeError('frozen bank identity differs')
            if np.max(abs(obj.ll.get()-z['log_likelihood']))>1e-8 or np.max(abs(obj.lp.get()-z['log_prior']))>1e-10:raise RuntimeError('conditional-metric resume target differs')
            obj.iteration=meta['iteration'];obj.counts=meta['counts'];obj.scales={k:model.cp.asarray(v) for k,v in zip(meta['scale_names'],z['scales'])}
            obj.swap_counts=z['swap_counts'].copy()
            if not np.array_equal(np.sort(z['labels'].ravel()),np.arange(obj.groups*obj.walkers)):raise RuntimeError('lineage labels invalid')
            for key in ('labels','visited_hot','round_trips'):setattr(obj,key,model.cp.asarray(z[key]))
        return obj
