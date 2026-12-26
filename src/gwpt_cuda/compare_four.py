"""Diagnostics across independent full R14 runs. Never interpret walkers as chains."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def series(x):
    # Monitor physical means and a directional occupancy. One row per sweep.
    q,a,b,t,u=np.moveaxis(x[...,1:6],-1,0)
    h1,h2=a*np.cos(t),b*np.cos(u)
    cos=np.cos(x[...,8])
    vals=dict(Mc=x[...,0],q=q,chi_eff=(h1+q*h2)/(1+q),
        chi_p=np.maximum(a*np.sin(t),q*(4*q+3)/(4+3*q)*b*np.sin(u)),
        dL=x[...,10],cos_jn=cos,a1=a,a2=b,h1_h2=h1-h2,
        positive_cos=cos>0)
    return {k:v.mean(axis=1) for k,v in vals.items()}


def load(d):
    r=read(d/'REPORT.json')
    receipt=read(d/'DONE.json')
    z=r['run_recipe']
    p=z['plan']
    c=r['control']
    check(sha(d/'REPORT.json')==receipt['report_sha256'] and
          sha(d/'DRAWS.npz')==c['draws_sha256'],f"hash mismatch in {d}")
    check(receipt['status']==r['status'] and r['status'] in ('LOCAL_PASS','LOCAL_FAIL')
          and not r['smoke_only'] and p['profile']=='long'
          and receipt['retained']==p['retained']==r['retained_sweeps'],f"incomplete run in {d}")
    check(z['external_samples'] is False and z.get('config',z)['version'].lower()=='r14','R14 only')
    if 'config' in z:
        target={k:v for k,v in z['config'].items() if k!='workers'}
        target['schema']=z['schema']
        seconds=None if r['resumed'] else r['invocation_seconds']
    else:
        target={k:z[k] for k in ('event','prepared','backend','compiled','implementation')}
        seconds=r['fresh_total_seconds']
    check(seconds and seconds>0,'timing comparison requires unbroken runs')
    with np.load(d/'DRAWS.npz',allow_pickle=False) as data:
        x=data['physical']
        check(x.ndim==4 and x.shape[:3]==(p['retained'],1,p['walkers'])
              and x.shape[3]==target.get('dimension',55) and np.isfinite(x).all(),'bad draws')
        obs=series(x[:,0])
    info=dict(seed=z['seed'],seconds=seconds,local=r['status'],levels=len(r['frozen_betas']),
              rows=r['production_wave_rows'],skipped=r['production_omitted_rows'],
              sha=c['draws_sha256'])
    return target,{k:v for k,v in p.items() if k!='seeds'},info,obs


def summarize(dirs):
    import arviz as az
    group=[load(d) for d in dirs]
    target,plan=group[0][:2]
    check(len(group)==4 and all(g[:2]==(target,plan) for g in group),'mixed target, code or plan')
    runs=[g[2] for g in group]
    check(len({r['seed'] for r in runs})==4 and len({r['sha'] for r in runs})==4,
          'four distinct seeds and draw files required')
    cost=sum(r['seconds'] for r in runs)
    metrics={}
    for name in group[0][3]:
        y=np.stack([g[3][name] for g in group])
        m=dict(chain_means=y.mean(axis=1).tolist())
        if np.ptp(y)>0:
            for key,f in [('rank_rhat',lambda: az.rhat(y,method='rank')),
                          ('bulk',lambda: az.ess(y,method='bulk')),
                          ('tail',lambda: az.ess(y,method='tail'))]:
                v=float(f())
                m[key]=v if np.isfinite(v) else None
        if m.get('bulk') is not None:
            m['bulk_per_device_second']=m['bulk']/cost
        metrics[name]=m
    main=('Mc','q','chi_eff','chi_p','dL','cos_jn')
    spin=('a1','a2','h1_h2')
    def extreme(names,key,fn):
        vals=[metrics[k].get(key) for k in names]
        return fn(vals) if None not in vals else None
    return dict(target=target,sampler='r14',steps=plan['retained'],runs=runs,
                total_device_seconds=cost,metrics=metrics,
                max_rank_rhat=extreme(main+spin,'rank_rhat',max),
                min_tail=extreme(main+spin,'tail',min),
                main_min_bulk_per_second=extreme(main,'bulk_per_device_second',min),
                spin_min_bulk_per_second=extreme(spin,'bulk_per_device_second',min),
                diagnostics_only=True,unit='independent runs x sweep means; not proof of joint convergence')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs=4)
    args=parser.parse_args()
    print(json.dumps(summarize(args.runs),indent=2,allow_nan=False))
