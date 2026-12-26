"""N05 ET-only reversible jumps. The triangle geometry is frozen before PT."""
import numpy as np
from .launch_search import amplitude_solution, require
from .spin_mode import FIELDS
from .et_orbit import (PI,WIDTH,WEIGHTS,TYPES,REVERSE,checked_normal,pair_search,
                       propose_angles,map_sky,vector,angles)
def optimum(ev, p, w):
    """Polarization center from a regularized projection. Independent of psi,z."""
    xp = ev.xp
    zero = p.copy()
    zero[:, 14] = 0.0
    zero[:, 10] = ev.ref
    a, b, g, h, k = ev.basis(zero, w)
    u, v, _ = amplitude_solution(xp, a.real.sum(axis=1), b.real.sum(axis=1), g, h, k, ev.lower, ev.upper)
    return 0.5 * xp.arctan2(v, u)


def transform(ev, t, old, physical, waves, normal, kind, aux):
    """Reversible map paired with REVERSE[kind] on state plus proposed angles: exchange (phase,phi_JL)
    with aux. Each conditional proposal is a wrapped normal centered at
    x or x+pi, hence q(y|x) == q(x|y). The sky map reflects about a
    fixed plane and transports logit declination with its Jacobian.
    The polarization map preserves or negates a residual around centers
    depending only on non-psi coordinates. z stays fixed; dL is recomputed.
    """
    m, xp = ev.model, ev.xp
    sky = kind >= 2
    y, jac, valid = map_sky(m, old, physical, normal, kind)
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
    sign = xp.where(kind>=5, -1.0, 1.0)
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
        ev, s.transport, y[ok], raw["physical"], raw["wave_at_reference"], n, xp.asarray(REVERSE)[kinds[ok]], x[ok][:, [9, 7]]
    )
    require(bool(xp.all(ok2)), "reverse support mismatch")
    err = float(xp.max(xp.abs(s.model.position_difference_device(z, x[ok]))))
    lp = lambda w: w["log_likelihood"] + w["log_prior"]
    bal = float(xp.max(xp.abs(lp(res)[ok] - lp(r)[ok] + jac[ok] + lp(back) - lp(raw) + j2)))
    jacerr = float(xp.max(xp.abs(jac[ok] + j2)))
    c["reverse_audit"] = dict(by_move=xp.asnumpy(xp.bincount(kinds[ok],minlength=len(TYPES))).tolist(),valid=int(ok.sum()), position=err, log_balance=bal, log_jac=jacerr)
    require(err < 1e-8 and bal < 1e-5 and jacerr < 1e-8, "reverse audit " + str(c["reverse_audit"]))
