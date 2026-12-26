"""Frozen symmetric proposals on (phase, phi_JL, 2 psi). No target approximation."""
import hashlib
import numpy as np

# Each vector describes a line, with a signed continuous step along that line.
DIRECTIONS = np.array([(1, j, p) for j in (-1, 1) for p in (-2, 0, 2)], dtype=float)
HARMONICS = np.array([(m, s*m, 0) for m in (1, 2) for s in (-1, 1)]
                     + [(2, 0, s) for s in (-1, 1)] + [(0, 2, s) for s in (-1, 1)]
                     + [(2, s, 0) for s in (-1, 1)]
                     + [(1, s, k) for s in (-1, 1) for k in (-1, 1)], dtype=int)
SCALES = np.array([.10, .35, 1., np.pi/2])
COLUMNS = (9, 7, 14)  # internal 55-vector
KINDS = ('uniform', 'learned')
# Offset in SOURCE, which excludes z at position 10.
PILOT_COLUMNS = (9, 7, 13)
FIELDS = ('attempts', 'accepted', 'cold_attempts', 'cold_accepted',
          'cold_large_attempts', 'cold_large_accepted',
          'cold_phase_chord2_micro', 'cold_jl_chord2_micro', 'cold_2psi_chord2_micro')


def contrasts(a):
    """Joint Fourier moments minus the product for independent marginal angles."""
    joint = np.exp(1j*(a@HARMONICS.T)).mean(axis=0)
    marginal = np.ones(len(HARMONICS), dtype=complex)
    for j in range(3):
        marginal *= np.exp(1j*a[:,j,None]*HARMONICS[None,:,j]).mean(axis=0)
    return joint-marginal


def fit(source, kind):
    """Use the last learning window, split chronologically within each temperature."""
    x = np.asarray(source, dtype=float)
    if (kind not in KINDS or x.ndim!=3 or x.shape[-1]!=14 or
            x.shape[1]<2 or not np.isfinite(x).all()):
        raise ValueError('invalid phase pilot')
    cost = 1-np.cos(SCALES[:,None,None]*(DIRECTIONS@HARMONICS.T)[None,:,:])
    probs, weights, sizes = [], [], []
    for level in x:
        split = np.array_split(level, 2)
        for positive in (False, True):
            halves = [a[(a[:,8]>=0)==positive][:,PILOT_COLUMNS]*[1.,1.,2.] for a in split]
            sizes.append(list(map(len, halves)))
            strength = np.zeros(len(HARMONICS))
            if min(sizes[-1])>=48:
                first, second = map(contrasts, halves)
                # A positive real inner product requires the two complex phases
                # to agree. This heuristic has no role in the likelihood.
                strength = np.maximum(0., (first*second.conj()).real-.01)
            weights.append(strength.tolist())
            loss = (cost@strength)/max(.10,float(strength.sum()))
            if kind=='uniform':
                loss.fill(0.)
            raw = np.exp(-3.*loss)
            probs.append(.85*raw/raw.sum(axis=1,keepdims=True)+.15/len(DIRECTIONS))
    return dict(kind=kind, sizes=sizes, weights=weights,
                probabilities=np.asarray(probs).reshape(len(x),2,len(SCALES),-1).tolist())


def attach(s, control, kind):
    if kind=='off':
        return
    plan=control['phase_plan']
    p=np.asarray(plan['probabilities'])
    if (plan['kind']!=kind or p.shape!=(s.groups,2,len(SCALES),len(DIRECTIONS))
            or not np.isfinite(p).all() or (p<=0).any()
            or not np.allclose(p.sum(-1),1.,atol=1.e-12,rtol=0.)):
        raise ValueError('invalid frozen phase proposal')
    cdf=p.cumsum(axis=-1)
    cdf[..., -1]=1.
    s._angle_cols=s.cp.asarray(COLUMNS)
    s._angle_cdf=cdf
    s._angle_pending=s.cp.zeros(len(FIELDS),dtype=s.cp.int64)
    control.setdefault('angle_counts',dict.fromkeys(FIELDS,0))


def draw(cdf, ids, seed, iteration, walkers, groups):
    # Choice of slots, scales, directions and sign never depends on the
    # proposed coordinates. Prepare both inclination strata without a GPU read.
    key=f'phase-r06:{seed}:{iteration}'.encode()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16],'little'))
    level=ids//walkers
    # Select exactly a quarter of each active temperature block.
    counts=np.bincount(level,minlength=groups)
    if (counts%4).any():
        raise ValueError('quarter schedule requires a multiple of four active walkers')
    rank=rng.random(groups*walkers)[ids]
    order=np.lexsort((rank,level))
    starts=counts.cumsum()-counts
    chosen=order[np.arange(len(ids))-starts[level[order]] < counts[level[order]]//4]
    slot=ids[chosen]
    block=level[chosen]
    n=groups*walkers
    width=rng.integers(len(SCALES),size=n)[slot]
    u=rng.random(n)[slot]
    step=SCALES[width]*rng.uniform(.9,1.1,size=n)[slot]
    step*=np.where(rng.random(n)[slot]<.5,-1.,1.)
    branches=cdf[block,:,width,:]
    direction=(u[:,None,None]>=branches).sum(-1)
    shifts=DIRECTIONS[direction]*step[:,None,None]
    shifts[:,:,2]*=.5
    return chosen, shifts


def replace(s,x,y,ids):
    cp=s.cp
    chosen,shifts=draw(s._angle_cdf, ids, s.seed, s.iteration, s.walkers, s.groups)
    i=cp.asarray(chosen)
    shift=cp.asarray(shifts)
    # The sign of coordinate 8 is unchanged in this branch, including at zero.
    delta=cp.where((x[i,8]>=0)[:,None],shift[:,1],shift[:,0])
    y[i]=x[i]
    y[i[:,None],s._angle_cols]+=delta
    return i,delta,int(np.sum(ids[chosen]<s.walkers))


def record(s, ticket, take):
    i,delta,cold=ticket
    cp=s.cp
    accepted=take[i]
    hit=accepted[:cold]
    displacement=delta[:cold].copy()
    displacement[:,2]*=2
    large=cp.abs(displacement[:,0])>=.8
    chord=2.-2.*cp.cos(displacement)
    # Integer reductions make statistics reproducible at any checkpoint boundary.
    jumps=(cp.rint(chord*1.e6).astype(cp.int64)*hit[:,None]).sum(axis=0)
    count=s._angle_pending
    count[0]+=len(i)
    count[2]+=cold
    count[1:4:2]+=cp.stack((accepted.sum(),hit.sum()))
    count[4:6]+=cp.stack((large.sum(),(large & hit).sum()))
    count[6:]+=jumps


def flush(s,control):
    if hasattr(s,'_angle_pending'):
        for key,n in zip(FIELDS,s.cp.asnumpy(s._angle_pending)):
            control['angle_counts'][key]+=int(n)
        s._angle_pending.fill(0)
