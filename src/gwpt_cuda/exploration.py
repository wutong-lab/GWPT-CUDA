"""R09. All adaptive work is discarded. No posterior file or outside pilot."""
import hashlib
import numpy as np

from ._backend import generic_model as gm
from . import sampler_opt, pilot_fisher
from .discarded_phases import snapshot
from .proposal_adaptation import ProposalMetric, proposal_cholesky

STRIDE = 8
WINDOW = 256
INITIAL_REFRESH = (128, 384, 768)
LATE_START = 1024
NAMES = ('logL', 'Mc', 'q', 'chi_eff', 'chi_p', 'dL', 'cos_jn')
PERIODS = {i: gm.PERIODS[j] for i, j in enumerate(gm.SOURCE) if j in gm.PERIODS}


def initialize(model, seeds):
    """Two batches of 4 x 32 distinct prior positions. One independent ladder."""
    from gwpe_cuda.amplitude_transport_candidate import AmplitudeTransport
    from gwpe_cuda.transport_sampler_candidate import SOURCE
    if tuple(SOURCE) != gm.SOURCE:
        raise ValueError('unexpected source coordinate order')
    parts, used = [], []
    for seed in seeds[:2]:
        x, keys = gm._broad_ordinary(model, seed)
        parts.append(x)
        used.extend(keys)
    if len(set(used + seeds[2:])) != 10:
        raise ValueError('overlapping seed streams')
    x, initial = AmplitudeTransport(model).from_ordinary(
        model.cp.asarray(np.concatenate(parts, axis=0).reshape(-1, 55)))
    if not bool(model.cp.all(initial['valid'])):
        raise ValueError('invalid prior transport')
    del initial
    x = x.get().reshape(8, 32, 55)
    if len(np.unique(x.reshape(-1, 55), axis=0)) != 256:
        raise ValueError('duplicate initial states')
    diag = np.diag([gm.PERIODS[j]**2/12 if j in gm.PERIODS else 2.25 for j in SOURCE])
    cov = np.broadcast_to(diag, (8, 32, 14, 14))
    native = gm._load('_r09_ordinary_cuda', gm.FROZEN/'code/ordinary_cuda.py')
    s = native.BatchedOrdinaryCUDA(model, x, cov, np.geomspace(1., .01, 8),
                                  seeds[2], anchors=x, width=.35)
    s.swap_temperatures = lambda: sampler_opt.swap_temperatures(s)
    s.mode_jump_attempts = s.mode_jump_accepted = 0
    # The first diagonal kernel has identical components. Skip redundant
    # state-dependent weight calculations until the first local refresh.
    s.centers = s.centers[:, :1].copy()
    s.bank_chol = s.bank_chol[:, :1].copy()
    return s, dict(mode='broad_prior', prior_seeds=used, pilot_seed=seeds[2],
                   production_seed=seeds[3], initial_positions_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                   external_pilot=False, ladders=1, states=256, dimensions=55)


def empirical(sources, ridges):
    src, ridge = (np.concatenate(tuple(h), axis=1) for h in (sources, ridges))
    return ProposalMetric(np.stack([proposal_cholesky(x, PERIODS) for x in src]),
                          np.stack([proposal_cholesky(x, {}) for x in ridge]))


def representatives(x, count):
    """Farthest-first cover in periodic-aware standardized source coordinates.
    Only the geometry probes use these points. Never resample the walkers.
    """
    a = x[..., list(gm.SOURCE)]
    diff = a[:, :, None, :] - a[:, None, :, :]
    sd = np.maximum(a.std(axis=1), 1.e-4)
    for j, period in PERIODS.items():
        diff[..., j] = (diff[..., j]+period/2) % period - period/2
        sd[:, j] = period / np.sqrt(12.)
    dist = np.sum((diff/sd[:, None, None, :])**2, axis=-1)
    rows = np.arange(len(x))
    ids = np.empty((len(x), count), dtype=int)
    ids[:, 0] = np.argmin(dist.sum(axis=2), axis=1)
    closest = dist[rows, ids[:, 0]].copy()
    for k in range(1, count):
        closest[rows[:, None], ids[:, :k]] = -1.
        ids[:, k] = closest.argmax(axis=1)
        closest = np.minimum(closest, dist[rows, ids[:, k]])
    return ids


def refresh(s, sources, ridges, count):
    metric = empirical(sources, ridges)
    x = s.x.get()
    ids = representatives(x, count)
    points = x[np.arange(s.groups)[:, None], ids]
    chol = metric.source_chol
    regularizer = chol @ chol.transpose(0, 2, 1)
    priors = np.repeat(regularizer[:, None], count, axis=1)
    cov, report = pilot_fisher.build_metrics(s.transport, points, priors, s.betas)
    # ConditionalMetricSampler computes the forward/reverse component weights.
    # Set widths using the full population, not just the representatives.
    widths = np.std(x[..., list(gm.SOURCE)], axis=1)
    for j, period in PERIODS.items():
        widths[:, j] = period / np.sqrt(12.)
    s.widths = s.cp.asarray(np.maximum(widths, 1.e-3) * s.width)
    s.centers = s.cp.asarray(points)
    s.bank_chol = s.cp.asarray(np.linalg.cholesky(cov))
    s.aligned_chol = s.cp.asarray(metric.ridge_chol)
    report.update(ids=ids.tolist(), sweep=s.iteration, betas=s.betas.tolist())
    return report


def observe(s, control, src, ridge):
    a, b = snapshot(s)
    src.append(a)
    ridge.append(b)
    p = s.physical[0].get()
    q = p[:, 1]
    eff = (b[0, :, 2] + q*b[0, :, 3])/(1+q)
    pre = np.maximum(p[:, 2]*np.sin(p[:, 4]),
                     q*(4*q+3)/(4+3*q)*p[:, 3]*np.sin(p[:, 5]))
    ll = s.ll.get()
    z = np.column_stack((ll[0], p[:, 0], q, eff, pre, p[:, 10], np.cos(p[:, 8])))
    if not np.isfinite(z).all():
        raise FloatingPointError('nonfinite pilot feature')
    # The diagnostic window only stores moments. The checkpoint also
    # contains the rolling source/ridge buffers needed for an exact resume.
    w = control.setdefault('window', [])
    w.append([z.mean(axis=0).tolist(), z.var(axis=0).tolist()])
    # Diagnostic only. Drop these arrays after each window, including at handoff.
    control.setdefault('window_trace', []).append([q.tolist(), ll.tolist()])


def diagnostics(s, c, rec, ridge):
    trace = c.pop('window_trace')
    q = np.asarray([row[0] for row in trace])
    ll = np.asarray([row[1] for row in trace])
    if ll.shape != (WINDOW//STRIDE, 8, 32) or not np.isfinite(ll).all():
        raise ValueError('unexpected diagnostic window')
    # All 32x32 possible adjacent pairings per saved frame, no RNG or waveforms.
    gaps = -np.diff(s.betas)
    log_ratio = gaps[None, :, None, None]*(ll[:, 1:, None, :] - ll[:, :-1, :, None])
    expected = np.exp(np.minimum(log_ratio, 0.)).mean(axis=(0, 2, 3))
    qstep = None
    if 'aligned_ridge' in s.scales:
        qstep = float(s.scales['aligned_ridge'][0].get())*float(np.linalg.norm(s.aligned_chol[0, 1].get()))
    delta = {}
    previous = c.get('obs_counts', {})
    for label, pair in s.counts.items():
        delta[label] = [int(a-b) for a,b in zip(pair, previous.get(label, [0, 0]))]
    c['obs_counts'] = {k:list(v) for k,v in s.counts.items()}
    rec['diagnostics'] = dict(
        q16_50_84=np.quantile(q,[.16,.5,.84]).tolist(),
        q_under_08=float(np.mean(q < .8)),
        q_sd_recent=float(np.asarray(ridge)[:,0,:,1].std()),
        logL16_50_84=np.quantile(ll,[.16,.5,.84],axis=(0,2)).T.tolist(),
        expected_pair_swap=expected.tolist(), q_ridge_step=qstep,
        move_counts_all_layers=delta,
        cold_scales={k:float(v[0].get()) for k,v in s.scales.items()})


def late_refresh(k, cap, handing_off):
    # A refit at the end of the pilot would be discarded unused.
    return LATE_START <= k < cap and k % WINDOW == 0 and not handing_off


def evaluate_window(s, c):
    w = np.asarray(c.pop('window'))
    mu = w[:, 0].mean(axis=0)
    sd = np.sqrt(w[:, 1].mean(axis=0) + w[:, 0].var(axis=0))
    old = c['windows'][-1] if c['windows'] else None
    counts = s.swap_counts - np.asarray(c['last_swaps'])
    c['last_swaps'] = s.swap_counts.tolist()
    rates = counts[:, 0]/np.maximum(counts[:, 1], 1)
    moved = int(s.round_trips.sum())
    rec = dict(sweep=s.iteration, means=mu.tolist(), sd=sd.tolist(),
               swap=rates.tolist(), returns=moved, stable=False)
    if old is not None:
        den = np.sqrt((np.square(old['sd'])+sd**2)/2)
        delta = np.abs(mu-old['means'])/np.maximum(den, 1e-12)
        rec.update(drift=dict(zip(NAMES, delta.tolist())),
                   stable=bool(np.all(sd > 1e-10) and delta.max() <= .5
                               and rates.min() >= .05 and moved > old['returns']))
    c['windows'].append(rec)
    return bool(rec['stable'] and old and old['stable'])


def freeze_digest(s):
    h = hashlib.sha256()
    for a in [s.betas, s.centers, s.bank_chol, s.aligned_chol, s.widths,
              *(s.scales[n] for n in sorted(s.scales))]:
        b = a.get() if hasattr(a, 'get') else np.asarray(a)
        h.update(np.ascontiguousarray(b).tobytes())
    return h.hexdigest()


def advance(s, c, src, ridge, plan):
    """One discarded sweep plus atomic schedule decisions, before checkpoint."""
    from gwpe_cuda.tempered_transport_candidate import TemperedTransportSampler
    phase = c['phase']
    if phase == 'explore':
        if c['phase_sweeps'] < 256:
            # Use validation_02's source schedule with the batched MH implementation.
            TemperedTransportSampler.step(s, True)
        else:
            # Use the full aligned and radial schedule, without cd_swap substitution.
            s.step(True)
        c['phase_sweeps'] += 1
        k = c['phase_sweeps']
        if k % STRIDE == 0:
            observe(s, c, src, ridge)
        if k in INITIAL_REFRESH:
            c['fisher'].append(refresh(s, src, ridge, plan['anchors']))
        if k % WINDOW:
            return
        ready = evaluate_window(s, c)
        diagnostics(s, c, c['windows'][-1], ridge)
        handing_off = k >= plan['pilot_min'] and ready
        if late_refresh(k, plan['pilot_max'], handing_off):
            # Same estimator and anchor budget as the early pilot. Keep scales,
            # RNG, state and caches intact. This first affects sweep k+1.
            c['fisher'].append(refresh(s, src, ridge, plan['anchors']))
        if handing_off:
            # Once, replace the local bank with the empirical kernel used by
            # the old warm run. Reuse the last 512 discarded sweeps directly.
            carried = {field: getattr(s, field) for field in
                       ('x', 'physical', 'll', 'lp', 'waves', 'A', 'B', 'labels')}
            metric = empirical(src, ridge)
            metric.install(s)
            s.scales['transport_metric'].fill(.45)
            s.scales['aligned_ridge'].fill(.5)
            if any(getattr(s, name) is not value for name, value in carried.items()):
                raise RuntimeError('state or waveform buffer replaced during handoff')
            c['handoff'] = dict(sweep=k, frames=len(src), ladder=s.betas.tolist(),
                                 explore_counts={n:list(v) for n,v in s.counts.items()},
                                 state_shape=list(s.x.shape), reused_buffers=list(carried),
                                 metric_sha256=s.metric_hash, reference_used=False)
            src.clear()
            ridge.clear()
            s.seed = plan['seeds'][3]
            s.rng.seed(s.seed)
            c.update(phase='tune', phase_sweeps=0)
        elif k >= plan['pilot_max']:
            c.update(phase='blocked', reason='PILOT_NOT_READY')
        return
    if phase not in ('tune', 'settle'):
        raise ValueError('invalid discarded phase')
    s.step(phase == 'tune')
    c['phase_sweeps'] += 1
    if phase == 'tune' and c['phase_sweeps'] == plan['tune']:
        c.update(phase='settle', phase_sweeps=0, frozen=freeze_digest(s))
    elif phase == 'settle' and c['phase_sweeps'] == plan['settle']:
        if freeze_digest(s) != c['frozen']:
            raise RuntimeError('proposal changed during settling')
        s.swap_counts.fill(0)
        s.visited_hot.fill(False)
        s.round_trips.fill(0)
        s.counts = {k: [0, 0] for k in s.counts}
        c.update(phase='production', phase_sweeps=0)
