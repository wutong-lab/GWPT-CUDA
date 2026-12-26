"""Expensive independent waveform replay for smoke runs only."""
import numpy as np
from .spin_mode import FIELDS


def replay(s, control):
    cp = s.cp
    # Check the chain state and also an artificial fast displacement. Checking
    # only accepted proposals can silently miss a broken cache on rejected paths.
    x = s.x.reshape(-1,s.x.shape[-1])
    truth = s.transport.evaluate(x)
    if not bool(cp.all(truth['valid'])):
        raise RuntimeError('invalid stored state')
    metrics = {}
    for field, key in FIELDS:
        expected = truth[key]
        value = getattr(s,field).reshape(expected.shape)
        if field == 'waves':
            error = cp.max(cp.abs(value-expected))/cp.maximum(cp.max(cp.abs(expected)),1e-300)
            limit = 1e-9
        elif field in ('ll','lp'):
            error = cp.max(cp.abs(value-expected))
            limit = 1e-6
        else:
            error = cp.max(cp.abs(value-expected)/(1+cp.abs(expected)))
            limit = 1e-8
        metrics[field] = float(error)
        if not np.isfinite(metrics[field]) or metrics[field] > limit:
            raise RuntimeError(f'cache mismatch {field}: {metrics[field]}')
    shifted = x[:s.walkers].copy()
    shifted[:,10:15] += cp.asarray([.001,.0001,.003,.002,-.003])
    shifted = s.model.normalize_positions_device(shifted)
    cached = s.transport.evaluate(shifted, s.waves[0])
    fresh = s.transport.evaluate(shifted)
    valid = fresh['valid']
    if not bool(cp.array_equal(valid, cached['valid'])) or not bool(cp.any(valid)):
        raise RuntimeError('fast-coordinate cache support mismatch')
    for key in ('log_likelihood','log_prior'):
        err = float(cp.max(cp.abs(cached[key][valid]-fresh[key][valid])))
        if not np.isfinite(err) or err > 1e-6:
            raise RuntimeError(f'fast-coordinate replay mismatch {key}: {err}')
        metrics['fast_'+key] = err
    control.setdefault('cache_audits', []).append(dict(step=control['retained'],errors=metrics))
