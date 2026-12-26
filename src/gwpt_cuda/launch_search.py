"""R12. Discarded multi-start optimizer. No posterior input and no sampling weights."""

import hashlib
import numpy as np

# Chirp mass, q, a1, a2, tilts, phi12, phiJL, thetaJN, phase, ra, dec.
# Time, polarization and distance are recovered from the detector projection.
FREE = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13)
WRAP = (6, 7, 9, 10)
GROUPS = 4
POP = 32


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fold(x):
    """Bound the search coordinates only. The production kernel never calls this."""
    y = 1.0 - np.abs(np.remainder(x, 2.0) - 1.0)
    # Avoid chart singularities in subsequent logit-space proposal initialization.
    y = np.clip(y, 0.002, 0.998)
    y[..., list(WRAP)] = np.remainder(x[..., list(WRAP)], 1.0)
    return y


def expand(points, bounds, ref, dim=55):
    points = fold(points)
    require(points.shape[0] == GROUPS and points.shape[-1] == len(FREE), "bad optimizer shape")
    # Two populations per viewing hemisphere during *search* only.
    points[0:2, :, 8] *= 0.5
    points[2:4, :, 8] = 0.5 + 0.5 * points[2:4, :, 8]
    lo, hi = np.asarray(bounds)[list(FREE)].T
    p = np.zeros((*points.shape[:2], dim))
    p[..., list(FREE)] = lo + points * (hi - lo)
    p[..., 10] = ref
    return p.reshape(-1, dim)


def amplitude_solution(xp, a, b, g, h, k, lower, upper):
    """Regularized 2x2 profile for a search vector, with bounded radial length.

    For nonsingular, interior optima this gives the two linear coefficients.
    A radial clip near support boundaries is a heuristic for initialization.
    The returned value evaluates the unregularized quadratic at that point.
    """
    eps = xp.maximum(g + k, 1.0e-60) * 1.0e-10
    det = xp.maximum((g + eps) * (k + eps) - h * h, eps * eps)
    u = ((k + eps) * a - h * b) / det
    v = ((g + eps) * b - h * a) / det
    r = xp.hypot(u, v)
    scale = xp.clip(r, lower, upper) / xp.maximum(r, 1.0e-100)
    u = xp.where(r > 1.0e-100, u * scale, lower)
    v = xp.where(r > 1.0e-100, v * scale, 0.0)
    score = a * u + b * v - 0.5 * (g * u * u + 2 * h * u * v + k * v * v)
    return u, v, score


class CoherentSearch:
    """Two polarization filters, one full waveform per candidate.

    The antenna pattern is held at t=0 only when proposing the time offset.
    Recalculate all detector responses at the interpolated time before ranking.
    """

    def __init__(self, model, transport):
        self.model, self.xp = model, model.cp
        self.ref = float(transport.reference_distance)
        xp = self.xp
        self.bounds = np.asarray(model.contract["source_bounds"], dtype=float)
        self.lower = self.ref / (self.bounds[10, 1] * (1.0 - 1.0e-6))
        self.upper = self.ref / (self.bounds[10, 0] * (1.0 + 1.0e-6))
        freq = np.asarray(xp.asnumpy(model.frequency), dtype=float)
        duration = float(model.contract["duration"])
        bins = np.rint((freq - freq[0]) * duration).astype(int)
        require(
            len(freq) > 1
            and np.all(np.diff(bins) > 0)
            and np.max(np.abs(freq - freq[0] - bins / duration)) < 1.0e-7,
            "event frequencies must be on a uniform Fourier grid",
        )
        self.bins = xp.asarray(bins)
        self.nfft = 1 << int(np.ceil(np.log2(max(4096.0 * duration, 4 * (bins[-1] + 1)))))
        self.dt = duration / self.nfft
        lo, hi = self.bounds[11]
        require(lo < 0 < hi and hi - lo < duration, "invalid arrival-time support")
        lags = np.arange(int(np.floor(lo / self.dt)) + 1, int(np.ceil(hi / self.dt)))
        require(3 <= len(lags) < self.nfft, "time search grid too short")
        self.lags = xp.asarray(lags)
        self.index = xp.asarray(lags % self.nfft)
        self.carrier = xp.asarray(np.exp(-2j * np.pi * freq[0] * lags * self.dt))

    def basis(self, p, waves):
        m, xp = self.model, self.xp
        fp, fc, delay, _ = m.response_and_delay(p)
        rotated = p.copy()
        rotated[:, 14] = np.pi / 4
        rp, rc, _, _ = m.response_and_delay(rotated)
        kernel = xp.exp(-2j * np.pi * delay[..., None] * m.frequency) * m.calibration_factor(p)

        def signal(f, c):
            return kernel * (f[..., None] * waves[:, None, 0, :] + c[..., None] * waves[:, None, 1, :])

        u, v = signal(fp, fc), signal(rp, rc)

        def dot(x, y):
            return m.factor * xp.sum(m.inverse_psd * (x.conj() * y).real, axis=(1, 2))

        a, b = [m.factor * xp.sum(m.weighted_data * t, axis=1) for t in (u, v)]
        return a, b, dot(u, u), dot(u, v), dot(v, v)

    def correlation(self, coeff):
        xp = self.xp
        z = xp.zeros((len(coeff), self.nfft), dtype=xp.complex128)
        z[:, self.bins] = coeff
        return (xp.fft.fft(z, axis=-1)[:, self.index] * self.carrier).real

    def solve(self, p, waves):
        xp = self.xp
        a, b, g, h, k = self.basis(p, waves)
        scores = amplitude_solution(
            xp,
            self.correlation(a),
            self.correlation(b),
            g[:, None],
            h[:, None],
            k[:, None],
            self.lower,
            self.upper,
        )[2]
        rows = xp.arange(len(p))
        i = xp.argmax(scores, axis=1)
        left, mid, right = (scores[rows, xp.clip(i + j, 0, len(self.lags) - 1)] for j in (-1, 0, 1))
        curvature = 2 * mid - left - right
        delta = xp.where(
            (i > 0) & (i < len(self.lags) - 1) & (curvature > 0),
            0.5 * (right - left) / xp.maximum(curvature, 1e-100),
            0.0,
        )
        p[:, 11] = (self.lags[i] + xp.clip(delta, -0.5, 0.5)) * self.dt
        a, b, g, h, k = self.basis(p, waves)
        u, v, score = amplitude_solution(
            xp, xp.sum(a.real, axis=1), xp.sum(b.real, axis=1), g, h, k, self.lower, self.upper
        )
        p[:, 14] = xp.remainder(0.5 * xp.arctan2(v, u), np.pi)
        p[:, 10] = self.ref / xp.hypot(u, v)
        return p, score

    def __call__(self, points):
        raw = expand(points, self.bounds, self.ref, len(self.model.safe))
        result = []
        # 128 rows keeps the CPU waveform pool busy and bounds FFT workspace.
        for i in range(0, len(raw), 128):
            p = self.xp.asarray(raw[i : i + 128].copy())
            # Round-trip the intrinsic coordinates exactly as the target does.
            # Keep the original preimage for handing the point to from_ordinary.
            x = self.xp.asarray(self.model.internal_from_physical(raw[i : i + 128]))
            canonical, _, valid = self.model.physical_from_internal(x, self.xp)
            require(bool(self.xp.all(valid)), "invalid search coordinates")
            waves = self.model.waveforms_device(canonical)
            p, score = self.solve(p, waves)
            result.append(self.xp.asnumpy(self.xp.column_stack((p, score))))
        out = np.concatenate(result).reshape(*points.shape[:2], raw.shape[1] + 1)
        require(np.isfinite(out).all(), "nonfinite search result")
        return out[..., :-1], out[..., -1]


class MultiCMA:
    """Four independently adapted CMA-ES populations, evaluated in one batch."""

    def __init__(self, seed, state=None):
        self.n = n = len(FREE)
        self.rng = np.random.default_rng(seed)
        self.extra_rng = np.random.default_rng(np.random.SeedSequence([seed,141,1024]))
        w = np.log(POP // 2 + 0.5) - np.log(np.arange(1, POP // 2 + 1))
        self.w = w / w.sum()
        mu = 1.0 / (self.w @ self.w)
        self.cc = (4 + mu / n) / (n + 4 + 2 * mu / n)
        self.cs = (mu + 2) / (n + mu + 5)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + mu)
        self.cmu = min(1 - self.c1, 2.0 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
        self.damp = 1 + 2 * max(0.0, np.sqrt((mu - 1) / (n + 1)) - 1) + self.cs
        self.mu, self.chi = mu, np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        if state is not None:
            self.rng.bit_generator.state = state["rng"]
            self.k = state["generation"]
            self.initial = state["initial"]
            for name in self.fields:
                setattr(self, name, np.asarray(state[name], dtype=float))

    fields = ("mean", "sigma", "C", "pc", "ps", "best", "physical")

    def state(self):
        return dict(
            generation=self.k,
            initial=self.initial,
            rng=self.rng.bit_generator.state,
            **{name: getattr(self, name).tolist() for name in self.fields},
        )

    def start(self, evaluate, count):
        x = fold(self.rng.random((GROUPS, min(count,512), self.n)))
        if count>512:
            extra=fold(self.extra_rng.random((GROUPS,count-512,self.n)))
            x=np.concatenate([x,extra],axis=1)
        self.initial = digest(x)
        physical, scores = evaluate(x)
        idx = (np.arange(GROUPS), scores.argmax(axis=1))
        self.mean = x[idx].copy()
        self.best, self.physical = scores[idx].copy(), physical[idx].copy()
        self.sigma = np.full(GROUPS, 0.12)
        self.C = np.tile(np.eye(self.n), (GROUPS, 1, 1))
        self.pc = np.zeros_like(self.mean)
        self.ps = np.zeros_like(self.mean)
        self.k = 0

    def step(self, evaluate):
        rng, n = self.rng, self.n
        eig, basis = np.linalg.eigh(self.C)
        r = np.sqrt(np.maximum(eig, 1.0e-14))
        z = rng.standard_normal((GROUPS, POP, n))
        y = (z * r[:, None, :]) @ basis.transpose(0, 2, 1)
        x = fold(self.mean[:, None, :] + self.sigma[:, None, None] * y)
        physical, score = evaluate(x)
        order = np.argsort(-score, axis=1, kind="stable")[:, : len(self.w)]
        for j in range(GROUPS):
            top = order[j, 0]
            if score[j, top] > self.best[j]:
                self.best[j], self.physical[j] = score[j, top], physical[j, top]
            # Work in the local unwrapped chart. Reflect bounded variables.
            moves = x[j, order[j]] - self.mean[j]
            moves[:, list(WRAP)] -= np.rint(moves[:, list(WRAP)])
            moves /= self.sigma[j]
            step = self.w @ moves
            self.mean[j] = fold(self.mean[j] + self.sigma[j] * step)
            white = basis[j] @ ((basis[j].T @ step) / r[j])
            cs, cc = self.cs, self.cc
            self.ps[j] = (1 - cs) * self.ps[j] + np.sqrt(cs * (2 - cs) * self.mu) * white
            norm = np.linalg.norm(self.ps[j])
            ok = norm / np.sqrt(1 - (1 - cs) ** (2 * (self.k + 1))) < (1.4 + 2 / (n + 1)) * self.chi
            self.pc[j] = (1 - cc) * self.pc[j] + ok * np.sqrt(cc * (2 - cc) * self.mu) * step
            C = (1 - self.c1 - self.cmu + self.c1 * (not ok) * cc * (2 - cc)) * self.C[j]
            C += self.c1 * np.outer(self.pc[j], self.pc[j]) + self.cmu * moves.T @ (
                self.w[:, None] * moves
            )
            self.C[j] = (C + C.T) * 0.5 + 1.0e-14 * np.eye(n)
            self.sigma[j] = np.clip(
                self.sigma[j] * np.exp(cs / self.damp * (norm / self.chi - 1)), 1.0e-7, 0.4
            )
        self.k += 1
        require(np.isfinite(self.C).all() and np.isfinite(self.best).all(), "CMA divergence")
