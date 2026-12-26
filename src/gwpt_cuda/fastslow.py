"""Experimental fast-variable dragging and sparse hot Gaussian proposals.

Restricted to a single PT ladder, one frozen Gaussian per temperature and
the event's reference-distance IMRPhenomXPHM amplitude transport. Never
use a state-dependent Gaussian bank here without a new acceptance rule.
"""
import hashlib
import numpy as np

from ._backend.generic_model import SOURCE
from .spin_mode import FIELDS
from . import phase_moves


def _stream(seed, iteration, name):
    key = f"drag-v2:{seed}:{iteration}:{name}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "little"))


def frozen_budget(t, w, counts, threshold):
    """Full cold layer, full endpoints of weak links, half elsewhere."""
    if w < 2 or w % 2 or t < 2 or not 0 <= threshold <= 1:
        raise ValueError("invalid ladder budget")
    budget = np.full(t, w // 2, dtype=int)
    budget[0] = w
    if threshold:
        if counts is None:
            return [w] * t
        c = np.asarray(counts, dtype=float)
        if (c.shape != (t-1, 2) or not np.isfinite(c).all() or (c < 0).any()
                or np.any(c[:, 0] > c[:, 1])):
            raise ValueError("bad settle counts")
        weak = (c[:, 1] < 16*w) | (c[:, 0] < threshold*c[:, 1])
        budget[:-1][weak] = w
        budget[1:][weak] = w
    return budget.tolist()


def slots(seed, step, w, budget):
    # With a new random permutation per pair, both halves are visited exactly once.
    # The plan depends on the metric-call number, never on a retained likelihood.
    t = len(budget)
    mask = np.asarray(budget) == w//2
    full = np.arange(t*w).reshape(t, w)
    if not mask.any():
        return full.ravel()
    g = _stream(seed, step//2, 'partition')
    order = g.random((int(mask.sum()), w)).argsort(axis=1)
    begin = (step % 2)*(w//2)
    chosen = np.take_along_axis(full[mask], order[:, begin:begin+w//2], axis=1)
    full[mask, :w//2] = chosen
    return full[np.arange(w)[None, :] < np.asarray(budget)[:, None]]


def flush_counts(s, control):
    """One device-to-host counter copy per checkpoint, not per move."""
    if not hasattr(s, '_fast_pending'):
        return
    total, cold, midpoint, kept = map(int, s.cp.asnumpy(s._fast_pending))
    s._fast_pending.fill(0)
    stats = control['fast_slow']
    stats['cold_accepts'] += cold
    stats['midpoint_moves'] += midpoint
    stats['final_accepts_with_midpoint_move'] += kept
    s.counts['transport_metric'][0] += total


def _select(cp, mask, new, old):
    return cp.where(mask.reshape((-1,)+(1,)*(old.ndim-1)), new, old)


def _drag(s, x, y, proposed, ratio, active, scale):
    """One reversible midpoint step for just the beta=1 rows.

    A=x, B=x+delta, C=x+eta, D=x+delta+eta. For fixed delta the
    fast update targets sqrt(pi(A) pi(B)). See DESIGN_r04.zh.md.
    """
    cp, w = s.cp, s.walkers
    rng = _stream(s.seed, s.iteration, 'fast')
    z = cp.asarray(rng.standard_normal((w, 5)))
    # The last four rows/columns of the triangular source factor describe
    # time, RA, declination and polarization conditional on coordinates 0:10.
    fast = z[:, 1:] @ s.bank_chol[0, 0, 10:, 10:].T
    eta = cp.zeros((w, 55), dtype=x.dtype)
    eta[:, 10] = scale*z[:, 0]  # transported distance, not physical d_L
    eta[:, 11:15] = scale*fast
    a, b = x[:w], y[:w]
    # An invalid B cannot enter the midpoint. Supply its valid old state to
    # the batched projection and preserve the rejection mask.
    ok_b = active[:w]
    b_safe = _select(cp, ok_b, b, a)
    trial = s.model.normalize_positions_device(cp.concatenate((a, b_safe)) + cp.tile(eta, (2,1)))
    old_wave = s.waves[0]
    wave_b = _select(cp, ok_b, proposed['wave_at_reference'][:w], old_wave)
    pair = s.transport.evaluate(trial, cp.concatenate((old_wave, wave_b)))
    e = pair['log_prior'] + pair['log_likelihood']
    ok_pair = pair['valid'] & cp.isfinite(e)
    valid = ok_b & ok_pair[:w] & ok_pair[w:]
    f_a = s.lp[0] + s.ll[0]
    f_b = cp.where(ok_b, proposed['log_prior'][:w] + proposed['log_likelihood'][:w], f_a)
    f_c = cp.where(valid, e[:w], f_a)
    f_d = cp.where(valid, e[w:], f_b)
    mid = .5*((f_c-f_a)+(f_d-f_b))
    moved = valid & (cp.asarray(np.log1p(-rng.random(w))) < mid)
    # A rejected fast step leaves the original Gaussian MH ratio unchanged.
    ratio[:w] = cp.where(moved, .5*(ratio[:w]+(f_d-f_c)), ratio[:w])
    y[:w] = _select(cp, moved, trial[w:], b)
    # D and B share their reference waveform. All other caches must match D.
    for name, key in FIELDS:
        if name != 'waves':
            v = proposed[key][:w]
            v[...] = _select(cp, moved, pair[key][w:], v)
    return moved


def _move(s, stats, budget, drag, scale):
    cp = s.cp
    w = s.walkers
    ids = slots(s.seed, stats['metric_steps'], w, budget)
    n = ids.size
    row, col = s._fast_rows, cp.asarray(ids % w)
    rng = _stream(s.seed, s.iteration, 'source')
    x = s.x[row, col]
    # Index common noise by the original slot, even when the hot budget changes.
    noise = cp.asarray(rng.standard_normal((s.groups*w, 14))[ids])
    delta = cp.einsum('nij,nj->ni', s.bank_chol[row, 0], noise)
    y = x.copy()
    y[:, s._fast_source] += s.scales['transport_metric'][row, None]*delta
    ticket = None
    if hasattr(s, '_angle_cdf'):
        ticket = phase_moves.replace(s, x, y, ids)
    y = s.model.normalize_positions_device(y)
    # The only call in this move that requests new reference waveforms.
    result = s.transport.evaluate(y)
    ratio = s.beta[row]*(result['log_likelihood']-s.ll[row,col])
    ratio += result['log_prior']-s.lp[row,col]
    active = result['valid'] & cp.isfinite(ratio)
    moved = _drag(s, x, y, result, ratio, active, scale) if drag else cp.zeros(w,dtype=cp.bool_)
    take = active & (cp.asarray(np.log1p(-rng.random(s.groups*w)[ids])) < ratio)
    if ticket is not None:
        phase_moves.record(s, ticket, take)
    if hasattr(s, 'r07_dense'):
        s.r07_dense(s.physical[0, :, :15], result['physical'][:w, :15], take[:w], active[:w])
    s.x[row, col] = _select(cp, take, y, x)
    for name, key in FIELDS:
        field = getattr(s, name)
        previous = field[row, col]
        field[row, col] = _select(cp, take, result[key].reshape(previous.shape), previous)
    s._fast_pending += cp.stack((take.sum(), take[:w].sum(), moved.sum(),
                                 (moved & take[:w]).sum()))
    stats['metric_steps'] += 1
    stats['source_candidates'] += n
    stats['omitted_hot_candidates'] += s.groups*w - n
    stats['cold_attempts'] += w
    stats['extra_cached_projections'] += 2*w if drag else 0
    s.counts['transport_metric'][1] += n


def install(s, control, mode, scale, threshold=.12):
    """Attach only after all adaptation and settling, including on resume."""
    if mode not in ('dense', 'sparse', 'drag', 'both') or not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid fast-slow configuration')
    if (control['phase'] != 'production' or not control['metric_fitted']
            or s.ensembles != 1 or s.temperatures < 2 or s.groups != s.temperatures
            or s.dim != 55 or s.betas[0] != 1. or s.walkers % 2
            or s.bank_chol.shape != (s.groups,1,14,14)
            or SOURCE != tuple(range(10))+(11,12,13,14)
            or 'transport_metric' not in s.scales or 'transport_metric' not in s.counts):
        raise ValueError('fast-slow requires a frozen single-component r05 sampler')
    stats = control.setdefault('fast_slow', dict.fromkeys((
        'metric_steps', 'source_candidates', 'omitted_hot_candidates', 'cold_attempts',
        'cold_accepts', 'extra_cached_projections', 'midpoint_moves',
        'final_accepts_with_midpoint_move'), 0))
    if hasattr(s, '_angle_cdf') and mode not in ('dense','sparse'):
        raise ValueError('angle and dragging kernels cannot be mixed')
    if hasattr(s, '_fast_pending'):
        raise RuntimeError('fast-slow already installed')
    before = control.get('settle_start_counts')
    window = None if before is None else (np.asarray(control['production_start_counts']) - np.asarray(before))
    budget = (frozen_budget(s.groups, s.walkers, window, threshold)
              if mode in ('sparse','both') else [s.walkers]*s.groups)
    if stats.setdefault('budget', budget) != budget:
        raise ValueError('checkpoint budget changed')
    stats['settle_counts'] = None if window is None else window.tolist()
    s._fast_rows = s.cp.asarray(np.repeat(np.arange(s.groups), budget))
    s._fast_source = s.cp.asarray(SOURCE)
    s._fast_pending = s.cp.zeros(4, dtype=s.cp.int64)
    original = s.move

    def move(label, indices, kind, adapt):
        if kind != 'metric':
            return original(label, indices, kind, adapt)
        if adapt or label != 'transport_metric' or tuple(indices) != SOURCE:
            raise ValueError('unsupported adapted or nonstandard Gaussian source move')
        _move(s, stats, budget, mode in ('drag', 'both'), scale)

    s.move = move
