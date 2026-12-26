"""Neighbour exchanges on cached log likelihoods. One gather per sweep."""
import hashlib
import numpy as np

TRAVELLING = ("x", "physical", "ll", "lp", "waves", "A", "B", "labels")


def balance(betas, counts):
    """Adjust log gaps during discarded warmup. Keep both endpoints fixed."""
    b = np.asarray(betas, dtype=float)
    count = np.asarray(counts, dtype=float)
    if (b.ndim != 1 or len(b) < 2 or b[0] != 1 or b[-1] <= 0
            or not np.all(np.diff(b) < 0) or count.shape != (len(b)-1, 2)
            or not np.isfinite(count).all() or (count < 0).any()
            or (count[:, 0] > count[:, 1]).any()):
        raise ValueError("invalid ladder or swap counts")
    if (count[:, 1] == 0).any():
        return b.copy()
    rate = count[:, 0]/count[:, 1]
    # Limit the effect of transient gaps while the ensemble is approaching the target.
    gap = -np.diff(np.log(b))
    gap *= np.exp(np.clip(.38*np.log((rate+.05)/.3), -.32, .32))
    gap *= -np.log(b[-1])/gap.sum()
    result = np.exp(-np.r_[0., np.cumsum(gap)])
    result[-1] = b[-1]
    return result


def exchange_plan(ll, betas, seed, iteration, passes):
    """Each odd/even substep sees the permutation from all earlier substeps."""
    t, w = ll.shape
    if passes < 1 or t != len(betas) or t < 2:
        raise ValueError("invalid exchange dimensions")
    key = f"{seed}:{iteration}:compact-pt-v1".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "little"))
    src = np.arange(t*w).reshape(t, w)
    count = np.zeros((t-1, 2), dtype=np.int64)
    energies = ll.ravel()
    edges = np.arange(t-1)
    delta = -np.diff(betas)
    # Pre-generate all independent random permutations and MH thresholds.
    order = rng.random((passes, t//2, w)).argsort(axis=-1)
    thresholds = np.log1p(-rng.random(order.shape))
    for p in range(passes):
        row = edges[(iteration*passes+p)%2::2]
        if not row.size:
            continue
        perm = order[p, :len(row)]
        a = src[row]
        idx = (row[:, None]+1, perm)
        b = src[idx]
        take = thresholds[p, :len(row)] < delta[row, None]*(energies[b]-energies[a])
        count[row, 0] += take.sum(axis=1)
        count[row, 1] += w
        src[row] = np.where(take, b, a)
        src[idx] = np.where(take, a, b)
    return src.ravel(), count


def exchange(s, passes):
    if s.ensembles != 1:
        raise ValueError("use one isolated sampler per independent ladder")
    cp = s.cp
    order, count = exchange_plan(cp.asnumpy(s.ll), s.betas, s.seed, s.iteration, passes)
    s.swap_counts += count
    index = cp.asarray(order)
    for name in TRAVELLING:
        v = getattr(s, name)
        setattr(s, name, cp.take(v.reshape(index.size, -1), index, axis=0).reshape(v.shape))
    # Count endpoint visits only at sweep boundaries, excluding transient substeps.
    s.visited_hot[s.labels[-1]] = True
    cold = s.labels[0]
    s.round_trips[cold] += s.visited_hot[cold]
    s.visited_hot[cold] = False
