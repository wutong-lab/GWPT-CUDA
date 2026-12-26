"""Exact conditional-prior redistribution of transverse spin at fixed h1,h2 and net in-plane amplitude.
Source prior with independent U(0,.99) magnitudes and isotropic tilts.
The native target is in logit coordinates.
"""

import numpy as np


def projection(p, xp):
    a = p[..., 2:4]
    tilt = p[..., 4:6]
    return a * xp.cos(tilt), a * xp.sin(tilt)


def total(p, w, xp):
    _, r = projection(p, xp)
    u = w * r[..., 1]
    return xp.hypot(r[..., 0] + u * xp.cos(p[..., 6]), u * xp.sin(p[..., 6]))


def spin_logprior(a, tilt, xp):
    # Up to a constant, uniform a and isotropic directions in native logits.
    return xp.sum(
        xp.log(a) + xp.log(0.99 - a) + xp.log(tilt) + xp.log(np.pi - tilt) + xp.log(xp.sin(tilt)), axis=-1
    )


def plane_draw(h1, b, s, u, xp):
    """Unbounded planar v conditional on (h1,b,S). Density proportional to 1/(D1 D2)."""
    # Auxiliary t/(1-t) has density proportional to
    # 1 / (h1^2*z^2 + (h1^2+b^2+s^2)*z + b^2), z > 0.
    a2, b2 = h1 * h1, b * b
    c = a2 + b2 + s * s
    big = 0.5 * (c + xp.sqrt(xp.maximum((a2 - b2) ** 2 + s * s * (2 * (a2 + b2) + s * s), 0.0)))
    low = b2 / big
    width = xp.maximum(xp.log(big) - xp.log(a2) - xp.log(low), 1.0e-12)
    z = low * xp.expm1(width * u[..., 0]) / (-xp.expm1(-width * (1 - u[..., 0])))
    t = z / (1 + z)
    v = 1 / (1 + z)
    scale = t * a2 + v * b2 + t * v * s * s
    r = xp.sqrt(scale * u[..., 1] / (1 - u[..., 1]))
    angle = (2 * np.pi) * u[..., 2]
    return v * s + r * xp.cos(angle), r * xp.sin(angle)


def proposal(x, p, u, xp, power=2.0):
    """One independent draw on a fixed transverse-sum surface. No redraw for invalid points."""
    h, r = projection(p, xp)
    w = p[..., 1] ** power
    s = total(p, w, xp)
    h1 = h[..., 0]
    b = w * h[..., 1]
    eps = 1.0e-9
    valid = (xp.abs(h1) > eps) & (xp.abs(b) > eps) & (s > eps) & xp.all((u > 0) & (u < 1), axis=-1)
    X, Y = plane_draw(
        xp.where(valid, h1, 1.0), xp.where(valid, b, 1.0), s, xp.where(valid[..., None], u, 0.5), xp
    )
    lengths = xp.stack([xp.hypot(X, Y), xp.hypot(s - X, Y) / w], axis=-1)
    a = xp.hypot(h, lengths)
    t = xp.arctan2(lengths, h)
    phi = (xp.arctan2(-Y, s - X) - xp.arctan2(Y, X)) % (2 * np.pi)
    valid &= xp.all((a > 0) & (a < 0.99) & (t > 0) & (t < np.pi) & (lengths > eps) & (r > eps), axis=-1)
    a = xp.where(valid[..., None], a, p[..., 2:4])
    t = xp.where(valid[..., None], t, p[..., 4:6])
    y = x.copy()
    y[..., 2:4] = xp.log(a) - xp.log(0.99 - a)
    y[..., 4:6] = xp.log(t) - xp.log(np.pi - t)
    y[..., 6] = phi
    corr = spin_logprior(p[..., 2:4], p[..., 4:6], xp) - spin_logprior(a, t, xp)
    valid &= xp.isfinite(corr) & xp.all(xp.isfinite(y), axis=-1)
    return xp.where(valid[..., None], y, x), xp.where(valid, corr, 0.0), valid


def move(s):
    import hashlib
    from .spin_mode import FIELDS

    xp = s.cp
    shape = s.ll.shape
    key = f"{s.seed}:{s.iteration}:r12_spin_plane".encode()
    s.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    y, c, ok = proposal(s.x, s.physical, s.rng.random_sample((*shape, 3)), xp)
    res = s.transport.evaluate(y.reshape(-1, y.shape[-1]))
    ratio = s.beta[:, None] * (res["log_likelihood"].reshape(shape) - s.ll)
    ratio += res["log_prior"].reshape(shape) - s.lp + c
    take = ok & res["valid"].reshape(shape) & (xp.log(s.rng.random_sample(shape)) < ratio)
    s.x = xp.where(take[..., None], y, s.x)
    for field, name in FIELDS:
        old = getattr(s, field)
        setattr(
            s, field, xp.where(take[(...,) + (None,) * (old.ndim - 2)], res[name].reshape(old.shape), old)
        )
    tally = s.counts.setdefault("spin_plane", [0, 0])
    tally[0] += int(take.sum())
    tally[1] += int(take.size)
    return take


def measures(p, xp):
    q = p[..., 1]
    h, r = projection(p, xp)
    chi = xp.maximum(r[..., 0], q * (4 * q + 3) / (4 + 3 * q) * r[..., 1])
    return xp.stack(
        [
            p[..., 2],
            p[..., 3],
            chi,
            xp.sin(p[..., 6]),
            xp.cos(p[..., 6]),
            total(p, q * q, xp),
            (h[..., 0] + q * h[..., 1]) / (1 + q),
        ],
        axis=-1,
    )


def record(c, label, before, after, take, xp):
    # Actual accepted movement before any other update or temperature swap.
    sq = (measures(after[0], xp) - measures(before[0], xp)) ** 2
    angle = sq[:, 3] + sq[:, 4]
    extra = xp.stack(
        [angle, (angle > 1).astype(xp.float64), (sq[:, 2] > 0.05**2).astype(xp.float64)], axis=1
    )
    vals = xp.asnumpy(
        xp.concatenate([take.sum(axis=1).astype(xp.float64), sq.sum(axis=0), extra.sum(axis=0)])
    )
    z = c.setdefault("spin_production", {}).setdefault(
        label, dict(per_level=0, accepted=[0] * take.shape[0], sums=[0.0] * 10)
    )
    z["per_level"] += int(take.shape[1])
    z["accepted"] = (np.asarray(z["accepted"]) + vals[:take.shape[0]].astype(int)).tolist()
    z["sums"] = (np.asarray(z["sums"]) + vals[take.shape[0]:]).tolist()


def install(parent):
    class PlaneSampler(parent):
        def move(self, label, indices, kind, adapt):
            if kind != "spin_radial":
                return super().move(label, indices, kind, adapt)
            ctrl = getattr(self, "spin_record", None)
            before = self.physical
            if self.iteration % 8 == 5:
                take = move(self)
                tag = "spin_plane"
            else:
                super().move(label, indices, kind, adapt)
                if ctrl is None:
                    return
                take = self.cp.any(before[..., 2:6] != self.physical[..., 2:6], axis=-1)
                tag = "spin_radial"
            if ctrl is not None:
                record(ctrl, tag, before, self.physical, take, self.cp)

    return PlaneSampler


def audit(s, c):
    """Guard against CUDA coordinate drift independently of the MH step."""
    xp = s.cp
    x = s.x.reshape(-1, s.x.shape[-1])
    p = s.physical.reshape(-1, s.physical.shape[-1])
    y, cor, ok = proposal(x, p, xp.asarray(np.random.default_rng(72199).random((len(x), 3))), xp)
    # x[:,10] is z in live state. For checking the prior, compare ordinary
    # charts with identical reference distance instead of interpreting z as a logit.
    old_x = x.copy()
    old_y = y.copy()
    old_x[:, 10] = old_y[:, 10] = s.transport.reference_internal
    old, lp, _ = s.model.physical_from_internal(old_x, xp)
    new, lp2, good = s.model.physical_from_internal(old_y, xp)
    if not bool(xp.any(ok)) or not bool(xp.all(good[ok])):
        raise ValueError("spin smoke support")
    h = float(xp.max(xp.abs(projection(old, xp)[0] - projection(new, xp)[0])))
    w = p[:, 1] ** 2
    ds = float(xp.max(xp.abs(total(old, w, xp) - total(new, w, xp))))
    dc = float(xp.max(xp.abs((lp2 - lp + cor)[ok])))
    c["spin_audit"] = dict(supported=int(ok.sum()), max_h=h, max_S=ds, max_prior_residual=dc)
    if not (h < 1.0e-10 and ds < 1.0e-10 and dc < 1.0e-7):
        raise ValueError(str(c["spin_audit"]))
