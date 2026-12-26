"""Exact conditional moves in (aligned spin, perpendicular spin).

For a uniform spin magnitude and isotropic tilt, fixing h=a*cos(tilt)
gives p(a|h) proportional to 1/a on (abs(h), a_max). A conditional-prior
independence draw changes precession without moving either aligned spin.
The MH ratio includes the native-coordinate Jacobian and reverse density;
the distance transport, likelihood, and all other priors stay unchanged.
"""
import hashlib,math
from .conditional_metric_transport import ConditionalMetricSampler
from .event_inference import BOUNDS
from .transport_sampler_candidate import SOURCE

def radial_proposal(x,physical,random,spin_indices=(0,1),mode='prior',scale=1.,xp=None):
    if xp is None:raise ValueError('explicit array backend required')
    new=x.copy();correction=xp.zeros(x.shape[:-1]);valid=xp.ones(x.shape[:-1],dtype=bool)
    for spin in spin_indices:
        ia=2+spin;it=4+spin;amin,amax=BOUNDS[ia];tmin,tmax=BOUNDS[it]
        if amin!=0 or tmin!=0 or tmax!=math.pi:raise ValueError('spin prior coordinate bounds differ')
        a=physical[...,ia];theta=physical[...,it];h=a*xp.cos(theta);r=a*xp.sin(theta)
        if mode=='prior':
            anew=xp.exp(xp.log(xp.abs(h))+random[...,spin]*(math.log(amax)-xp.log(xp.abs(h))))
            rnew=xp.sqrt(anew*anew-h*h);tnew=xp.arctan2(rnew,h)
            # det d(native logit a, native logit tilt)/d(h,a)
            def logj(aa,tt,rr):return math.log(amax*math.pi)-xp.log(aa)-xp.log(amax-aa)-xp.log(tt)-xp.log(math.pi-tt)-xp.log(rr)
            correction+=logj(anew,tnew,rnew)-logj(a,theta,r)+xp.log(anew)-xp.log(a)
        elif mode=='rw':
            limit=xp.sqrt(amax*amax-h*h);eta=xp.log(r)-xp.log(limit-r)
            eta_new=eta+scale*random[...,spin]
            unit=xp.exp(-xp.logaddexp(0.,-eta_new));rnew=limit*unit
            anew=xp.sqrt(h*h+rnew*rnew);tnew=xp.arctan2(rnew,h)
            # det d(native logit a, native logit tilt)/d(h,eta)
            def logj(aa,tt,rr):return math.log(amax*math.pi)+xp.log(rr)+xp.log1p(-rr/limit)-2*xp.log(aa)-xp.log(amax-aa)-xp.log(tt)-xp.log(math.pi-tt)
            correction+=logj(anew,tnew,rnew)-logj(a,theta,r)
        else:raise ValueError('unknown radial proposal')
        new[...,ia]=xp.log(anew)-xp.log(amax-anew);new[...,it]=xp.log(tnew)-xp.log(math.pi-tnew)
        valid&=(anew>0)&(anew<amax)&(tnew>0)&(tnew<math.pi)&(xp.abs(h)>0)
    valid&=xp.isfinite(correction)&xp.all(xp.isfinite(new),axis=-1)
    return new,correction,valid

class PerpendicularSpinSampler(ConditionalMetricSampler):
    metric_policy='conditional_bank_with_aligned_preserving_spin_prior_v1'

    def step(self,adapt=False):
        if self.iteration%4==1:self.move('spin_radial',(2,3,4,5),'spin_radial',False)
        elif self.iteration%16==15:self.move('inclination_prior',(8,),'inclination_prior',False)
        elif self.iteration%8==7:self.move('joint',SOURCE,'de',adapt)
        else:self.move('transport_metric',SOURCE,'metric',adapt)
        self.move('sky',(11,12,13,14),'de',adapt)
        self.move('calibration',tuple(range(15,self.dim)),'pcn',adapt)
        self.move('amplitude',(10,),'pcn_z',False)
        self.swap_temperatures();self.iteration+=1

    def move(self,label,indices,kind,adapt):
        if kind!='spin_radial':return super().move(label,indices,kind,adapt)
        cp=self.cp
        if label not in self.counts:
            self.counts[label]=[0,0];self.scales[label]=cp.ones(self.groups,dtype=cp.float64)
        accepted=0
        for side in (0,1):
            key=f'{self.seed}:{self.iteration}:{label}:{side}'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
            active=cp.arange(side*self.half,(side+1)*self.half);old=self.x[:,active]
            new,correction,valid=radial_proposal(old,self.physical[:,active],self.rng.random_sample((*old.shape[:2],2)),xp=cp)
            result=self.transport.evaluate(new.reshape(-1,self.dim));shape=old.shape[:2]
            ll=result['log_likelihood'].reshape(shape);lp=result['log_prior'].reshape(shape)
            ratio=self.beta[:,None]*(ll-self.ll[:,active])+lp-self.lp[:,active]+correction
            take=(cp.log(self.rng.random_sample(shape))<ratio)&valid&result['valid'].reshape(shape)
            self.x[:,active]=cp.where(take[:,:,None],new,old)
            for field,key,extra in (('ll','log_likelihood',()),('lp','log_prior',()),('physical','physical',(self.dim,)),('waves','wave_at_reference',(2,-1)),('A','A',()),('B','B',())):
                values=getattr(self,field);v=result[key].reshape(*shape,*extra)
                values[:,active]=cp.where(take[(...,)+(None,)*len(extra)],v,values[:,active])
            accepted+=int(take.sum())
        self.counts[label][0]+=accepted;self.counts[label][1]+=self.groups*self.walkers

    def summary(self):
        row=super().summary();row['spin_radial_policy']='both spins, conditional log-amplitude prior at fixed aligned components, 1/4 source moves';return row
