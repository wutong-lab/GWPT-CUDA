"""Factorial, fixed-cost final refit and scale calibration for r07."""
import hashlib
import math
import numpy as np

ARMS = {'baseline': (False, False), 'scale': (False, True),
        'covariance': (True, False), 'combined': (True, True)}
CAL = 96
SOURCE, RIDGE = 'transport_metric', 'aligned_ridge'
TARGET = .234
COLS = ['attempts', 'accepted', 'rejected', 'invalid_or_nonfinite', 'mh_rejected',
        'Mc_jump2', 'q_jump2', 'chi_eff_jump2', 'chi_p_jump2', 'dL_jump2', 'cos_jn_jump2']


def window(arm, frames, final):
    frames = list(frames)
    if final:
        if len(frames) != 64:
            raise ValueError('r07 final refit requires 64 snapshots')
        if ARMS[arm][0]:
            return frames[-32:]
    return frames


def drift(frames):
    """Per-layer split-window drift of physical Mc,q,h1,h2. Output only."""
    x = np.stack(frames)
    a, b = np.split(x, 2)
    axis = (0, 2)
    sd = np.maximum(x.std(axis=axis), 1e-14)
    delta = (b.mean(axis=axis)-a.mean(axis=axis))/sd
    return dict(delta_sd=delta.tolist(), sd_ratio=(b.std(axis=axis)/
                np.maximum(a.std(axis=axis), 1e-14)).tolist(),
                between_fraction=(.25*delta**2).tolist())


def scale_state(s):
    return {k: s.cp.asnumpy(v).tolist() for k, v in sorted(s.scales.items())}


def signature(s):
    h = hashlib.sha256()
    for v in (s.bank_chol, s.aligned_chol, s.beta):
        h.update(s.cp.asnumpy(v).tobytes())
    for k, v in sorted(s.scales.items()):
        h.update(k.encode())
        h.update(s.cp.asnumpy(v).tobytes())
    return h.hexdigest()


def after_fit(s, control, arm, sources, ridges, final, k):
    data = control.setdefault('r07', dict(arm=arm, fits=[], calibration=[], calls={SOURCE:0, RIDGE:0}))
    data['fits'].append(dict(k=k, frames=len(window(arm, sources, final)), metric=s.metric_hash))
    if not final:
        return
    h = hashlib.sha256()
    for x in [*sources, *ridges, s.cp.asnumpy(s.x), s.cp.asnumpy(s.ll)]:
        h.update(np.ascontiguousarray(x).tobytes())
    data.update(shared_history=h.hexdigest(), before=scale_state(s),
                drift_full=drift(list(ridges)), drift_recent=drift(list(ridges)[-32:]))


def updated(scale, rates, n, label):
    """One Robbins-Monro update per actual proposal batch, independently per layer."""
    if label not in (SOURCE, RIDGE) or n < 1:
        raise ValueError('bad local calibration counter')
    rates = np.asarray(rates, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if (scale.shape != rates.shape or not np.isfinite(scale).all() or (scale <= 0).any()
            or not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any()):
        raise ValueError('bad layer scale or rate')
    gain = (.9 if label == SOURCE else 1.1)/math.sqrt(n+3.)
    return np.clip(scale*np.exp(gain*(rates-TARGET)), 1e-5, 3.)


def true_block(kind, iteration):
    if kind == 'metric':
        return SOURCE
    # cd_swap uses the other ridge slot for directed/Cauchy spin moves.
    if kind == 'aligned_ridge' and iteration % 8 == 2:
        return RIDGE
    return None


def features(cp, p):
    q = p[:, 1]
    a, b, u, v = (p[:, i] for i in (2, 3, 4, 5))
    return cp.stack([p[:, 0], q, (a*cp.cos(u)+q*b*cp.cos(v))/(1+q),
                     cp.maximum(a*cp.sin(u), q*(4*q+3)/(4+3*q)*b*cp.sin(v)),
                     p[:, 10], cp.cos(p[:, 8])], axis=-1)


def record(s, label, old, new, take, valid=None):
    """Cold pre-exchange ESJD sums. A rejection contributes zero."""
    cp = s.cp
    key = 'r07_'+label
    if key not in s.cold_metrics:
        s.cold_metrics[key] = cp.zeros(len(COLS), dtype=cp.float64)
    acc = s.cold_metrics[key]
    acc[0] += s.walkers
    acc[1] += take.sum()
    acc[2] += (~take).sum()
    if valid is not None:
        acc[3] += (~valid).sum()
        acc[4] += (valid & ~take).sum()
    safe = cp.where(take[:, None], new, old)
    acc[5:] += cp.sum((features(cp, safe)-features(cp, old))**2, axis=0)


def attach(s, control, arm):
    """Wrap the unchanged frozen kernel. The dense production source has its own hook."""
    cp = s.cp
    if not hasattr(s, 'cold_metrics'):
        s.cold_metrics = {}
    base = s.move

    def move(label, indices, kind, adapt):
        phase = control['phase']
        block = true_block(kind, s.iteration)
        if not block or phase not in ('settle', 'production'):
            return base(label, indices, kind, adapt)
        if adapt or block != label:
            raise RuntimeError('unexpected r07 adaptation or label')
        if phase == 'production':
            if block == SOURCE:
                raise RuntimeError('r07 production requires dense source')
            old = s.physical[0, :, :15].copy()
            previous = s.x[0, :, :6].copy()
            base(label, indices, kind, False)
            changed = cp.any(s.x[0, :, :6] != previous, axis=-1)
            record(s, RIDGE, old, s.physical[0, :, :15], changed)
            return
        if control['phase_sweeps'] >= CAL:
            return base(label, indices, kind, False)
        # The continuous Gaussian kernels change at least one source coordinate on acceptance.
        # Verify this against the original aggregate MH counter on every calibration batch.
        previous = s.x[:, :, :15].copy()
        accepted = s.counts[label][0]
        base(label, indices, kind, False)
        by_layer = cp.asnumpy(cp.any(s.x[:, :, :15] != previous, axis=-1).sum(axis=1))
        if int(by_layer.sum()) != s.counts[label][0]-accepted:
            raise RuntimeError('per-layer accepted counts disagree with MH counter')
        data = control['r07']
        data['calls'][label] += 1
        n = data['calls'][label]
        if ARMS[arm][1]:
            s.scales[label] = cp.asarray(updated(cp.asnumpy(s.scales[label]), by_layer/s.walkers, n, label))
        data['calibration'].append(dict(sweep=control['phase_sweeps']+1, move=label, n=n,
            accepted=by_layer.tolist(), scales=cp.asnumpy(s.scales[label]).tolist()))

    s.move = move
    def dense(old, new, take, valid):
        record(s, SOURCE, old, new, take, valid)
    s.r07_dense = dense


def freeze(s, control):
    data = control['r07']
    if data['calls'] != {SOURCE:36, RIDGE:12}:
        raise RuntimeError('incomplete calibration schedule')
    data.update(frozen=signature(s), after=scale_state(s))


def verify(s, control):
    if signature(s) != control['r07']['frozen']:
        raise RuntimeError('proposal changed after freeze')


def report(s, control):
    verify(s, control)
    rows = {}
    for label in (SOURCE, RIDGE):
        key = 'r07_'+label
        if key not in s.cold_metrics:
            continue
        row = dict(zip(COLS, s.cp.asnumpy(s.cold_metrics[key]).tolist()))
        if label == RIDGE:
            row['invalid_or_nonfinite'] = row['mh_rejected'] = None
        rows[label] = row
    return rows
