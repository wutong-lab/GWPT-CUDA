"""Frozen physical-coordinate Gaussian for mass and aligned-spin ridges.

The four Gaussian coordinates are (Mc,q,h1,h2), h=a*cos(tilt), with both
perpendicular magnitudes r=a*sin(tilt) held fixed. The covariance is derived
only from the existing frozen own-state anchors. A native-coordinate Jacobian
is included in MH; invalid boundary proposals reject, never reflect or clip.
"""
import hashlib,math
import numpy as np
from .perpendicular_spin_transport import PerpendicularSpinSampler
from .event_inference import BOUNDS
from .transport_sampler_candidate import SOURCE

def ridge_coordinates(p,xp):return xp.stack((p[...,0],p[...,1],p[...,2]*xp.cos(p[...,4]),p[...,3]*xp.cos(p[...,5])),axis=-1)

def ridge_logjac(p,xp):
    out=xp.zeros(p.shape[:-1])
    for i in (0,1):
        lo,hi=BOUNDS[i];v=p[...,i];out+=math.log(hi-lo)-xp.log(v-lo)-xp.log(hi-v)
    for k in (0,1):
        a=p[...,2+k];t=p[...,4+k];A=BOUNDS[2+k][1]
        # det d(native logit a, native logit tilt)/d(h,r)
        out+=math.log(A*math.pi)-2*xp.log(a)-xp.log(A-a)-xp.log(t)-xp.log(math.pi-t)
    return out

def ridge_proposal(x,p,delta,xp):
    q=ridge_coordinates(p,xp)+delta;r=p[...,2:4]*xp.sin(p[...,4:6]);new=x.copy();physical=p.copy()
    valid=xp.ones(x.shape[:-1],dtype=bool)
    for i in (0,1):
        lo,hi=BOUNDS[i];physical[...,i]=q[...,i]
        valid&=(q[...,i]>lo)&(q[...,i]<hi)
        new[...,i]=xp.log(q[...,i]-lo)-xp.log(hi-q[...,i])
    for k in (0,1):
        a=xp.sqrt(q[...,2+k]**2+r[...,k]**2);t=xp.arctan2(r[...,k],q[...,2+k]);A=BOUNDS[2+k][1]
        physical[...,2+k]=a;physical[...,4+k]=t
        valid&=(a>0)&(a<A)&(t>0)&(t<math.pi)
        new[...,2+k]=xp.log(a)-xp.log(A-a);new[...,4+k]=xp.log(t)-xp.log(math.pi-t)
    correction=ridge_logjac(physical,xp)-ridge_logjac(p,xp)
    valid&=xp.all(xp.isfinite(new),axis=-1)&xp.isfinite(correction)
    return new,correction,valid

class AlignedRidgeSampler(PerpendicularSpinSampler):
    metric_policy='conditional_bank_with_radial_prior_and_physical_aligned_ridge_v1'

    def _set_bank(self,covariances,anchors):
        super()._set_bank(covariances,anchors)
        cp=self.cp
        # Only Mc,q,a,tilt are used; the distance slot here is transport z.
        physical=self.model.physical_from_internal(cp.asarray(anchors).reshape(-1,self.dim),cp)[0].reshape(anchors.shape)
        q=ridge_coordinates(physical,cp).get().reshape(self.ensembles,self.temperatures,self.walkers,4)
        cov=[]
        for t in range(self.temperatures):
            c=np.cov(q[:,t].reshape(-1,4).T,ddof=1)
            c+=np.diag(np.maximum(np.diag(c)*1e-12,1e-18));np.linalg.cholesky(c);cov.append(c)
        self.aligned_covariance=np.stack(cov);self.aligned_covariance_hash=hashlib.sha256(self.aligned_covariance.tobytes()).hexdigest()
        self.aligned_chol=cp.asarray(np.linalg.cholesky(self.aligned_covariance))

    def step(self,adapt=False):
        if self.iteration%4==1:self.move('spin_radial',(2,3,4,5),'spin_radial',False)
        elif self.iteration%4==2:self.move('aligned_ridge',(0,1,2,3,4,5),'aligned_ridge',adapt)
        elif self.iteration%16==15:self.move('inclination_prior',(8,),'inclination_prior',False)
        elif self.iteration%8==7:self.move('joint',SOURCE,'de',adapt)
        else:self.move('transport_metric',SOURCE,'metric',adapt)
        self.move('sky',(11,12,13,14),'de',adapt);self.move('calibration',tuple(range(15,self.dim)),'pcn',adapt)
        self.move('amplitude',(10,),'pcn_z',False);self.swap_temperatures();self.iteration+=1

    def move(self,label,indices,kind,adapt):
        if kind!='aligned_ridge':return super().move(label,indices,kind,adapt)
        cp=self.cp
        if label not in self.scales:self.scales[label]=cp.full(self.groups,.5);self.counts[label]=[0,0]
        accepted=cp.zeros((self.groups,self.walkers),dtype=cp.bool_)
        for side in (0,1):
            key=f'{self.seed}:{self.iteration}:{label}:{side}'.encode();self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
            active=cp.arange(side*self.half,(side+1)*self.half);old=self.x[:,active]
            delta=self.scales[label][:,None,None]*cp.einsum('gij,gwj->gwi',self.aligned_chol[self.temperature_index],self.rng.standard_normal((*old.shape[:2],4)))
            new,correction,valid=ridge_proposal(old,self.physical[:,active],delta,cp)
            result=self.transport.evaluate(new.reshape(-1,self.dim));shape=old.shape[:2];ll=result['log_likelihood'].reshape(shape);lp=result['log_prior'].reshape(shape)
            ratio=self.beta[:,None]*(ll-self.ll[:,active])+lp-self.lp[:,active]+correction
            take=(cp.log(self.rng.random_sample(shape))<ratio)&valid&result['valid'].reshape(shape);accepted[:,active]=take
            self.x[:,active]=cp.where(take[:,:,None],new,old)
            for field,key,extra in (('ll','log_likelihood',()),('lp','log_prior',()),('physical','physical',(self.dim,)),('waves','wave_at_reference',(2,-1)),('A','A',()),('B','B',())):
                values=getattr(self,field);v=result[key].reshape(*shape,*extra);values[:,active]=cp.where(take[(...,)+(None,)*len(extra)],v,values[:,active])
        self.counts[label][0]+=int(accepted.sum());self.counts[label][1]+=self.groups*self.walkers
        if adapt:
            gain=min(.1,1/math.sqrt(self.iteration+10));self.scales[label]=cp.clip(self.scales[label]*cp.exp(gain*(accepted.mean(1)-.234)),1e-5,3.)

    def summary(self):
        row=super().summary();row.update(aligned_covariance_sha256=self.aligned_covariance_hash,aligned_policy='Mc,q,h1,h2 Gaussian; fixed r1,r2; covariance from frozen own anchors; 1/4 source moves');return row
