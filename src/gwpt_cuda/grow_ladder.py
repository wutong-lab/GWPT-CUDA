"""Optional beta insertion at discarded ladder boundaries only."""
import numpy as np
from .launch_search import require

def propose(betas, windows, cutoff, cap):
    b=np.asarray(betas)
    if len(windows)<2 or len(b)>=cap:return [], b, np.arange(len(b))
    weak=np.maximum(windows[-2]['swap'],windows[-1]['swap'])
    edges=[int(i) for i in np.argsort(weak) if weak[i]<cutoff][:cap-len(b)]
    updated=[];parents=[]
    for i,beta in enumerate(b):
        updated.append(beta);parents.append(i)
        if i in edges:
            updated.append(np.sqrt(beta*b[i+1]));parents.append(i)
    return edges,np.array(updated),np.array(parents)

def maybe_grow(s,c,plan,cls,construct):
    require(c["phase"]=="ladder" and c["retained"]==0,"late insertion")
    edges,b,parents=propose(s.betas,c["ladder_log"],plan["insert_below"],plan["max_levels"])
    if not edges:return s
    # Retain existing states. New temperatures are seeded from the colder
    # endpoint. Refresh likelihood and prior caches and discard a full new pilot.
    x=s.cp.asnumpy(s.x)[parents]
    base=s.cp.asnumpy(s.cold_metrics["base"])[parents]
    seed=int(np.random.SeedSequence([plan["seeds"][4],len(b),141]).generate_state(1,dtype=np.uint64)[0])
    new=construct(s.model,cls,x,base/b[:,None,None,None],b,seed)
    new.cold_metrics={"base":base}
    for name in ("ll","lp"):
        err=np.max(np.abs(s.cp.asnumpy(getattr(s,name))[parents]-new.cp.asnumpy(getattr(new,name))))
        require(err<1e-5,"insert replay mismatch")
    archive=dict(log=c["ladder_log"],edges=edges,new_betas=b.tolist(),seed=seed,
                 discarded_crossings=c.get("crossings",{}).pop("ladder",{}),
                 discarded_moves=c.get("joint_counts",{}).pop("ladder",{}))
    c.setdefault("insertions",[]).append(archive)
    c["pt_seed"]=seed
    c["ladder_log"]=[]
    c["last_adapt"]=new.swap_counts.tolist()
    c["last_swaps"]=new.swap_counts.tolist()
    c["phase_sweeps"]=0
    print("INSERT",edges,"levels",len(b),flush=True)
    return new
