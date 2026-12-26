"""R11: paired searches on a constant-delay sky circle and reversible jumps.

The ring approximation is used only for ranking discarded candidates.
In production the sky map is a frozen spherical reflection. The frequency
domain response is evaluated at the actual location and time on each side.
"""

import numpy as np
from .launch_search import amplitude_solution, require, digest
from .spin_mode import FIELDS

PI = np.pi
WEIGHTS = (3, 1, 1, 3, 1, 3)
TYPES = ("phase", "phase_jl", "sky", "sky_jl", "sky_phase", "sky_phase_jl")


def vector(ra, dec, gmst, xp):
    a = ra - gmst
    return xp.stack([xp.cos(a) * xp.cos(dec), xp.sin(a) * xp.cos(dec), xp.sin(dec)], axis=-1)


def angles(e, gmst, xp):
    return (xp.arctan2(e[..., 1], e[..., 0]) + gmst) % (2 * PI), xp.arctan2(
        e[..., 2], xp.hypot(e[..., 0], e[..., 1])
    )


def axis(m):
    locations=m.cp.asnumpy(m.location)
    if len(locations)==1:
        # An auxiliary sky proposal around the site zenith, no fictitious baseline.
        r=np.linalg.norm(locations[0])
        require(np.isfinite(r) and r>0,"invalid station location")
        return locations[0]/r
    # The longest pair defines a proposal circle only. All detectors enter the final score.
    i,j=np.triu_indices(len(locations),1)
    b=(locations[j]-locations[i])
    b=b[np.argmax(np.linalg.norm(b,axis=1))]
    require(b.shape == (3,) and np.linalg.norm(b) > 0, "network baseline")
    return b / np.linalg.norm(b)


def ring_vectors(e, b, angles):
    foot = (e @ b)[:, None] * b
    u = e - foot
    v = np.cross(b, u)
    return (
        foot[:, None, :]
        + u[:, None, :] * np.cos(angles)[None, :, None]
        + v[:, None, :] * np.sin(angles)[None, :, None]
    )


def ring_scan(ev, p, waves, n):
    """Reuse per-detector plus/cross inner products for all n sky points.
    The old delays are held fixed only in the cheap ranking step.
    """
    m, xp = ev.model, ev.xp
    base = xp.asarray(p)
    _, _, dt, _ = m.response_and_delay(base)
    h = (
        waves[:, None, :, :]
        * m.calibration_factor(base)[:, :, None, :]
        * xp.exp(-2j * PI * dt[..., None] * m.frequency)[:, :, None, :]
    )
    a = m.factor * xp.sum((m.weighted_data[None, :, None, :] * h).real, axis=-1)

    def dot(i, j):
        return m.factor * xp.sum(m.inverse_psd * (h[:, :, i].conj() * h[:, :, j]).real, axis=-1)

    b00, b01, b11 = dot(0, 0), dot(0, 1), dot(1, 1)
    vec = vector(p[:, 12], p[:, 13], m.gmst_trigger, np)
    circle = ring_vectors(vec, axis(m), np.arange(n) * 2 * PI / n)
    ra, dec = angles(circle, m.gmst_trigger, np)
    trial = xp.repeat(base, n, axis=0)
    trial[:, 12] = xp.asarray(ra.ravel())
    trial[:, 13] = xp.asarray(dec.ravel())

    def beams(psi):
        trial[:, 14] = psi
        f, g, *_ = m.response_and_delay(trial)
        return f.reshape(-1, n, len(m.location)), g.reshape(-1, n, len(m.location))

    u, v = beams(0.0), beams(PI / 4)

    def linear(s):
        return xp.sum(s[0] * a[:, None, :, 0] + s[1] * a[:, None, :, 1], axis=-1)

    def gram(s, t):
        return xp.sum(
            s[0] * t[0] * b00[:, None]
            + (s[0] * t[1] + s[1] * t[0]) * b01[:, None]
            + s[1] * t[1] * b11[:, None],
            axis=-1,
        )

    values = amplitude_solution(
        xp, linear(u), linear(v), gram(u, u), gram(u, v), gram(v, v), ev.lower, ev.upper
    )[2]
    j = xp.asnumpy(xp.argmax(values, axis=1))
    idx = np.arange(len(j)), j
    result = p.copy()
    result[:, 12] = ra[idx]
    result[:, 13] = np.clip(dec[idx], -PI / 2 + 1.0e-8, PI / 2 - 1.0e-8)
    result[:, 11] = 0.0
    return result


def normal_from_pair(model, p, score):
    b = axis(model)
    # For each phase branch both plus and minus candidates are available.
    # Choose the pair with the best weaker score. No reference samples.
    i = int(np.argmax(np.minimum(score[:2], score[2:])))
    e = vector(p[:, 12], p[:, 13], model.gmst_trigger, np)
    diff = e[i] - e[i + 2]
    v = diff - b * (diff @ b)
    if np.linalg.norm(v) < 1.0e-8:
        v = np.cross(b, np.eye(3)[np.argmin(abs(b))])
    return v / np.linalg.norm(v)


def pair_search(ev, opt, control, n):
    """Select two viewing sides times two phase sectors. No inference weights."""
    m, xp = ev.model, ev.xp
    originals = opt.physical.copy()
    initial = opt.best.copy()
    # Always include both views of each intrinsic solution. Try several
    # inclinations to avoid inheriting an edge-on solution on both sides.
    candidates = []
    for parent in originals:
        for side in (1, -1):
            for mag in (abs(np.cos(parent[8])), 0.33, 0.66, 0.90):
                for phase, jl in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    row = parent.copy()
                    row[8] = np.arccos(side * mag)
                    row[7] = (row[7] + jl * PI) % (2 * PI)
                    row[9] = (row[9] + phase * PI) % (2 * PI)
                    row[10], row[14] = ev.ref, 0.0
                    candidates.append(row)
    p = np.array(candidates)
    x = xp.asarray(m.internal_from_physical(p))
    canonical, _, valid = m.physical_from_internal(x, xp)
    require(bool(xp.all(valid)), "invalid ring input")
    waves = m.waveforms_device(canonical)
    ranked = ring_scan(ev, p, waves, n)
    # RA, dec and detector time do not enter the source waveform.
    points, score = ev.solve(xp.asarray(ranked), waves)
    full = np.concatenate([originals, xp.asnumpy(points)])
    vals = np.r_[initial, xp.asnumpy(score)]
    require(np.isfinite(vals).all(), "invalid ring likelihood")
    origin = originals[initial.argmax(), 9]
    sector = 2 * (full[:, 8] > PI / 2).astype(int) + (np.cos(full[:, 9] - origin) < 0)
    ids = [int(np.argmax(np.where(sector == j, vals, -np.inf))) for j in range(4)]
    require(np.array_equal(sector[ids], np.arange(4)), "missing sectors")
    opt.best = vals[ids]
    opt.physical = full[ids].copy()
    normal = normal_from_pair(m, opt.physical, opt.best)
    control["pairing"] = dict(
        proposal_axis="site_zenith" if len(m.location)==1 else "longest_baseline",
        before=initial.tolist(),
        originals=originals[:, :15].tolist(),
        grid=n,
        source_rows=len(p),
        selected=ids,
        phase_origin=float(origin),
        scores=opt.best.tolist(),
        normal=normal.tolist(),
        signature=digest(normal),
        max_drop=float(opt.best.max() - opt.best.min()),
    )


def checked_normal(c):
    rec = c["pairing"]
    v = np.asarray(rec["normal"], float)
    require(
        v.shape == (3,) and digest(v) == rec["signature"] and abs(np.linalg.norm(v) - 1) < 1e-12,
        "bad frozen reflection",
    )
    return v


def optimum(ev, p, w):
    """Polarization center from a regularized projection. Independent of psi,z."""
    xp = ev.xp
    zero = p.copy()
    zero[:, 14] = 0.0
    zero[:, 10] = ev.ref
    a, b, g, h, k = ev.basis(zero, w)
    u, v, _ = amplitude_solution(xp, a.real.sum(axis=1), b.real.sum(axis=1), g, h, k, ev.lower, ev.upper)
    return 0.5 * xp.arctan2(v, u)


def reflect_sky(m, old, physical, normal, which):
    """Reflect on S2; return the Jacobian in the logit-declination chart."""
    xp = m.cp
    lo, hi = m.contract["source_bounds"][13]
    n = xp.asarray(normal)
    dec0 = physical[:, 13]
    e = vector(physical[:, 12], dec0, m.gmst_trigger, xp)
    dest = e - 2 * xp.sum(e * n, axis=1)[:, None] * n
    ra, dec = angles(dest, m.gmst_trigger, xp)
    # Exclude singular coordinates on BOTH sides of a reflection.
    safe = lambda a: (a > lo + 1.0e-9) & (a < hi - 1.0e-9)
    use = which & safe(dec0) & safe(dec)
    dec = xp.where(use, dec, dec0)

    def area(t):
        return xp.log(xp.cos(t)) + xp.log(t - lo) + xp.log(hi - t) - np.log(hi - lo)

    logdet = xp.where(use, area(dec0) - area(dec), 0.0)
    y = old.copy()
    y[:, 12] = xp.where(use, ra, y[:, 12])
    y[:, 13] = xp.where(use, xp.log(dec - lo) - xp.log(hi - dec), y[:, 13])
    y[:, 8] = xp.where(use, -y[:, 8], y[:, 8])
    return y, logdet, (~which) | use


# In radians. Columns are phase and phi_JL, not the raw storage order.
WIDTH = (0.003, 0.010)


def shifts(kind, xp):
    return PI * xp.stack([(kind < 2) | (kind >= 4), kind % 2], axis=-1)


def propose_angles(old, kind, rng, xp):
    eps = xp.asarray(rng.standard_normal((len(old), 2)) * np.asarray(WIDTH))
    return (old[:, [9, 7]] + shifts(kind, xp) + eps) % (2 * PI)


def transform(ev, t, old, physical, waves, normal, kind, aux):
    """Involution on state plus proposed angles: exchange (phase,phi_JL)
    with aux. Each conditional proposal is a wrapped normal centered at
    x or x+pi, hence q(y|x) == q(x|y). The sky map reflects about a
    fixed plane and transports logit declination with its Jacobian.
    The polarization map preserves or negates a residual around centers
    depending only on non-psi coordinates. z stays fixed; dL is recomputed.
    """
    m, xp = ev.model, ev.xp
    sky = kind >= 2
    y, jac, valid = reflect_sky(m, old, physical, normal, sky)
    y[:, [9, 7]] = aux
    ordinary = y.copy()
    ordinary[:, 10] = t.reference_internal
    ordinary[:, 14] = 0.0
    p, _, ok = m.physical_from_internal(ordinary, xp)
    valid = valid & ok
    p = xp.where(valid[:, None], p, m.safe[None, :])
    newwaves = m.waveforms_device(p)
    src = optimum(ev, physical, waves)
    dst = optimum(ev, p, newwaves)
    sign = xp.where(sky, -1.0, 1.0)
    y[:, 14] = (dst + sign * (old[:, 14] - src)) % PI
    result = t.evaluate(y, newwaves)
    return y, result, jac, valid & result["valid"]


def jump(s, c, stage):
    from .launch_search import CoherentSearch

    cp = s.cp
    shape = tuple(s.ll.shape)
    if not hasattr(s, "_joint_search"):
        s._joint_search = CoherentSearch(s.model, s.transport)
    # Fixed, state-independent mixture weights. All branches have reverse
    # probability equal to the forward probability. No state-based retries.
    choices = s.rng.rng.choice(len(TYPES), size=shape, p=np.array(WEIGHTS) / sum(WEIGHTS))
    kind = cp.asarray(choices.ravel())
    x = s.x.reshape(-1, s.x.shape[-1])
    y, res, jac, ok = transform(
        s._joint_search,
        s.transport,
        x,
        s.physical.reshape(-1, s.x.shape[-1]),
        s.waves.reshape(len(x), 2, -1),
        checked_normal(c),
        kind,
        propose_angles(x, kind, s.rng.rng, cp),
    )
    ratio = s.beta[:, None] * (res["log_likelihood"].reshape(shape) - s.ll)
    ratio += res["log_prior"].reshape(shape) - s.lp + jac.reshape(shape)
    take = (cp.log(s.rng.random_sample(shape)) < ratio) & ok.reshape(shape)
    accepted = cp.asnumpy(take)
    test = cp.asnumpy(ok.reshape(shape))
    # Track actual accepted side and half-period changes, including the cold level.
    change = cp.asnumpy(
        cp.stack(
            [
                (take & ((s.x[..., j] < cut) != (y[:, j].reshape(shape) < cut))).sum(axis=1)
                for j, cut in ((8, 0.0), (9, PI))
            ],
            axis=1,
        )
    )
    cross = c.setdefault("crossings", {})
    cross[stage] = (np.asarray(cross.get(stage, 0)) + change).tolist()
    counters = c.setdefault("joint_counts", {}).setdefault(stage, {})
    for i, k in enumerate(TYPES):
        sel = choices == i
        new = np.stack([(sel & accepted).sum(axis=1), sel.sum(axis=1), (sel & test).sum(axis=1)], axis=1)
        counters[k] = (np.asarray(counters.get(k, 0)) + new).tolist()
    s.x = cp.where(take[..., None], y.reshape(s.x.shape), s.x)
    for attr, key in FIELDS:
        prev = getattr(s, attr)
        value = res[key].reshape(prev.shape)
        setattr(s, attr, cp.where(take[(...,) + (None,) * (prev.ndim - 2)], value, prev))
    return int(accepted.sum()), int(accepted.size)


def smoke_reverse(s, c):
    """Small deterministic CPU/GPU reversibility check; no production RNG used."""
    xp = s.cp
    from .launch_search import CoherentSearch

    ev = CoherentSearch(s.model, s.transport)
    rng = np.random.default_rng(619347)
    n = checked_normal(c)
    x = s.x[0, :24].copy()
    r = s.transport.evaluate(x)
    kinds = xp.asarray(np.arange(len(x)) % len(TYPES))
    aux = propose_angles(x, kinds, rng, xp)
    y, res, jac, ok = transform(ev, s.transport, x, r["physical"], r["wave_at_reference"], n, kinds, aux)
    require(bool(xp.any(ok)), "no valid smoke proposal")
    raw = s.transport.evaluate(y[ok])
    require(bool(xp.all(raw["valid"])), "full replay invalid")
    z, back, j2, ok2 = transform(
        ev, s.transport, y[ok], raw["physical"], raw["wave_at_reference"], n, kinds[ok], x[ok][:, [9, 7]]
    )
    require(bool(xp.all(ok2)), "reverse support mismatch")
    err = float(xp.max(xp.abs(s.model.position_difference_device(z, x[ok]))))
    lp = lambda w: w["log_likelihood"] + w["log_prior"]
    bal = float(xp.max(xp.abs(lp(res)[ok] - lp(r)[ok] + jac[ok] + lp(back) - lp(raw) + j2)))
    jacerr = float(xp.max(xp.abs(jac[ok] + j2)))
    c["reverse_audit"] = dict(valid=int(ok.sum()), position=err, log_balance=bal, log_jac=jacerr)
    require(err < 1e-8 and bal < 1e-5 and jacerr < 1e-8, "reverse audit " + str(c["reverse_audit"]))
