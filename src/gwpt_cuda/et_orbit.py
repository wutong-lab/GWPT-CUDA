"""N05. ET triangle only. No access to source truth, reference samples or prior runs."""
import numpy as np
from .launch_search import require,digest

PI=np.pi
# R and R^-1 must have identical probabilities including their auxiliary angle law.
TYPES=("phase","phase_jl","rot90","rot270","rot180","mirror","mirror_jl","mirror_phase","mirror_phase_jl")
WEIGHTS=(1,1,4,4,4,3,3,2,2)
TURNS=(0,0,1,-1,2,0,0,0,0)
REVERSE=(0,1,3,2,4,5,6,7,8)
WIDTH=(0.003,0.010)
assert all(WEIGHTS[j]==WEIGHTS[REVERSE[j]] and REVERSE[REVERSE[j]]==j for j in range(len(TYPES)))

def vector(ra,dec,g,xp):
    h=ra-g
    return xp.stack([xp.cos(h)*xp.cos(dec),xp.sin(h)*xp.cos(dec),xp.sin(dec)],axis=-1)

def angles(u,g,xp):
    return (xp.arctan2(u[...,1],u[...,0])+g)%(2*PI),xp.arctan2(u[...,2],xp.hypot(u[...,0],u[...,1]))

def constants(m):
    require(set(m.channels)=={"E1","E2","E3"} and m.reference_index is None,"ET triangle with geocenter required")
    xyz=m.cp.asnumpy(m.location)
    n=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
    require(np.linalg.norm(n)>1,"degenerate triangle")
    n/=np.linalg.norm(n)
    if n@xyz[0]<0:n=-n
    # One fixed barycenter for every state, including the reverse step.
    # Estimate relative timing information from the observed strain only.
    p=np.sum((np.abs(m.data_fd)**2*m.inv*m.factor-2.)*m.freq**2,axis=1)
    w=np.maximum(0.,p)
    w=w/w.sum() if w.sum()>0 else np.ones(3)/3
    return n,w@xyz/299792458.,w

def rotate(v,n,turns,mirror,xp):
    foot=xp.sum(v*n,axis=-1,keepdims=True)*n
    a=v-foot
    b=xp.cross(xp.broadcast_to(n,v.shape),v)
    q=turns%4
    out=xp.where((q==0)[:,None],a,xp.where((q==1)[:,None],b,xp.where((q==2)[:,None],-a,-b)))
    return out+xp.where(mirror[:,None],-foot,foot)

def select(candidates,score,n,g,maxgap=40.):
    # Distinct azimuths first, then distinct 3D directions. Never force a bad candidate.
    dirs=vector(candidates[:,12],candidates[:,13],g,np)
    proj=dirs-(dirs@n)[:,None]*n
    radius=np.linalg.norm(proj,axis=1)
    az=proj/np.maximum(radius[:,None],1e-12)
    order=np.argsort(-score,kind='stable')
    order=order[score[order]>=score.max()-maxgap]
    ids=[]
    for axis,cosmin in [(az,np.cos(PI/4)),(dirs,np.cos(PI/180)),(dirs,1.+1e-10)]:
        for j in order:
            if int(j) in ids:continue
            if axis is az and radius[j]<1e-8:continue
            if not ids or np.max(axis[ids]@axis[j])<cosmin:
                ids.append(int(j))
            if len(ids)==4:return ids
    return (ids+[int(order[0])]*4)[:4]

def pair_search(ev,opt,control,n):
    m,xp=ev.model,ev.xp
    normal,center,weights=constants(m)
    original=opt.physical.copy()
    # Quarter-turn images and both plane parities for every intrinsic solution.
    # Two phase and phi_JL choices as in the original paired search.
    candidates=[]
    for parent in original:
        v=vector(parent[12],parent[13],m.gmst_trigger,np)[None,:]
        for flip in (False,True):
            for q in range(4):
                u=rotate(v,normal,np.array([q]),np.array([flip]),np)[0]
                ra,dec=angles(u,m.gmst_trigger,np)
                for ph,jl in ((0,0),(1,0),(0,1),(1,1)):
                    x=parent.copy()
                    x[7]=(x[7]+jl*PI)%(2*PI)
                    x[8]=PI-x[8] if flip else x[8]
                    x[9]=(x[9]+ph*PI)%(2*PI)
                    x[10:15]=ev.ref,0.,ra,np.clip(dec,-PI/2+1e-8,PI/2-1e-8),0.
                    candidates.append(x)
    rows=np.asarray(candidates)
    # Reuse the waveform only when all ten intrinsic/view/phase entries agree.
    _,idx,inv=np.unique(rows[:,:10],axis=0,return_index=True,return_inverse=True)
    x=xp.asarray(m.internal_from_physical(rows[idx]))
    canonical,_,valid=m.physical_from_internal(x,xp)
    require(bool(xp.all(valid)),"invalid ET orbit input")
    waves=m.waveforms_device(canonical)[xp.asarray(inv.reshape(-1))]
    points,score=ev.solve(xp.asarray(rows),waves)
    full=np.vstack((original,xp.asnumpy(points)))
    vals=np.r_[opt.best,xp.asnumpy(score)]
    require(np.isfinite(vals).all(),"nonfinite ET profile")
    fronts=select(full,vals,normal,m.gmst_trigger)
    # Pair each azimuth with the strongest eligible counter-image across
    # the detector plane. If no credible twin exists, keep the original.
    d=vector(full[:,12],full[:,13],m.gmst_trigger,np)
    z=d@normal
    az=d-z[:,None]*normal
    az/=np.maximum(1.e-12,np.linalg.norm(az,axis=1))[:,None]
    ids=[]
    for j in fronts:
        mask=(az@az[j]>np.cos(PI/8)) & (z*z[j]<0) & (vals>=vals.max()-40.)
        partner=int(np.argmax(np.where(mask,vals,-np.inf))) if mask.any() else j
        ids.extend((j,partner))
    rec=dict(proposal_axis="ET plane",before=opt.best.tolist(),originals=original[:,:15].tolist(),
             selected=ids,scores=vals[ids].tolist(),normal=normal.tolist(),center=center.tolist(),
             timing_weights=weights.tolist(),signature=digest(np.r_[normal,center]),
             azimuth_winners=fronts,source_rows=len(idx),evaluated=len(full),max_drop=float(np.ptp(vals[ids])),
             profile_sky=full[:,[8,9,11,12,13,14]].tolist(),profile_logL=vals.tolist())
    control["pairing"]=rec
    opt.physical=full[ids].copy()
    opt.best=vals[ids].copy()

def checked_normal(c):
    r=c['pairing']
    n=np.asarray(r['normal']);center=np.asarray(r['center'])
    require(digest(np.r_[n,center])==r['signature'] and abs(np.linalg.norm(n)-1.)<1e-12 and
            np.isfinite(center).all() and np.linalg.norm(center)<0.03,"ET geometry changed")
    return n,center

def map_sky(m,old,p,geom,kind):
    # The tri-diagonal blocks are solid-angle isometry, translation in seconds,
    # inclination sign and polarization isometry. Convert the first two Jacobians
    # to logit coordinates. No clipping of accepted proposals.
    xp=m.cp
    n,center=map(xp.asarray,geom)
    sky=kind>=2
    mirror=kind>=5
    v=vector(p[:,12],p[:,13],m.gmst_trigger,xp)
    dest=rotate(v,n,xp.asarray(TURNS)[kind],mirror,xp)
    ra,dec=angles(dest,m.gmst_trigger,xp)
    # t' - dot(dest,center) = t - dot(v,center). center has units seconds.
    t=p[:,11]+xp.sum((dest-v)*center,axis=1)
    lo,hi=m.contract["source_bounds"][13]
    l,h=m.contract["source_bounds"][11]
    def interior(z,a,b):return (z>a+1e-9)&(z<b-1e-9)
    use=sky&interior(p[:,13],lo,hi)&interior(dec,lo,hi)&interior(t,l,h)&interior(p[:,11],l,h)
    dec=xp.where(use,dec,p[:,13])
    t=xp.where(use,t,p[:,11])
    def logder(z,a,b):return xp.log(z-a)+xp.log(b-z)-np.log(b-a)
    def area(d):return xp.log(xp.cos(d))+logder(d,lo,hi)
    jac=area(p[:,13])-area(dec)+logder(p[:,11],l,h)-logder(t,l,h)
    y=old.copy()
    y[:,12]=xp.where(use,ra,old[:,12])
    y[:,13]=xp.where(use,xp.log(dec-lo)-xp.log(hi-dec),old[:,13])
    y[:,11]=xp.where(use,xp.log(t-l)-xp.log(h-t),old[:,11])
    y[:,8]=xp.where(use&mirror,-old[:,8],old[:,8])
    return y,xp.where(use,jac,0.),(~sky)|use

def propose_angles(old,kind,rng,xp):
    shift=PI*xp.stack([(kind<2)|(kind>=7),(kind==1)|(kind==6)|(kind==8)],axis=-1)
    eps=xp.asarray(rng.standard_normal((len(old),2))*np.asarray(WIDTH))
    # Exact quarter-turn branch keeps the source waveform unchanged.
    return xp.where(((kind>=2)&(kind<=4))[:,None],old[:,[9,7]],(old[:,[9,7]]+shift+eps)%(2*PI))
