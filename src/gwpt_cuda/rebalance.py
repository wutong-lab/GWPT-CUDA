"""Late pilot correction using the cumulative rejection rate of adjacent swaps."""
import numpy as np


def redistribute(betas, counts):
    b=np.asarray(betas,dtype=float)
    c=np.asarray(counts,dtype=float)
    if (b.ndim!=1 or len(b)<2 or b[0]!=1 or b[-1]<=0 or not np.all(np.diff(b)<0)
            or c.shape!=(len(b)-1,2) or (c<0).any() or not np.isfinite(c).all()
            or np.any(c[:,0]>c[:,1])):
        raise ValueError('invalid swap observations')
    if (c[:,1]==0).any():
        return b.copy()
    rate=c[:,0]/c[:,1]
    if np.ptp(rate)<1e-10:
        return b.copy()
    cumulative=np.r_[0.,np.cumsum(np.maximum(.05,1.-rate))]
    q=np.linspace(0.,cumulative[-1],len(b))
    # Estimate the inverse of cumulative rejection in beta. Move by at most
    # one old interval per update to avoid removing a sparsely observed bridge.
    result=np.interp(q,cumulative,b)
    result[1:-1]=np.clip(result[1:-1],.9*b[2:]+.1*b[1:-1],.9*b[:-2]+.1*b[1:-1])
    if not np.all(np.diff(result)<0):
        raise ValueError('nonmonotone regridding')
    return result
