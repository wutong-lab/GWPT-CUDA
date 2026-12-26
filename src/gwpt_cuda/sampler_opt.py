"""Fused sampler operations selected by GWPT_SAMPLER_OPT.

Levels 1 through 4 enable temperature swaps, detector geometry, coordinate
transforms, and likelihood projection in sequence. Level 0 uses the reference
CuPy operations. FP64 arithmetic and MH acceptance expressions are retained.
"""
from __future__ import annotations

import hashlib
import math
import os

import numpy as np

_ENV = os.environ.get("GWPT_SAMPLER_OPT", "4")
try:
    LEVEL = int(_ENV)
except ValueError:
    LEVEL = 4
ENABLED = LEVEL > 0


def enabled():
    return LEVEL > 0


# ---------------------------------------------------------------------------
# temperature exchange
# ---------------------------------------------------------------------------

def swap_temperatures_baseline(s):
    """Exact copy of the original runner.py swap kernel (reference path)."""
    cp = s.cp
    for level in range(s.iteration % 2, s.temperatures - 1, 2):
        a = cp.arange(s.ensembles) * s.temperatures + level
        b = a + 1
        key = f"{s.seed}:{s.iteration}:swap:{level}".encode()
        s.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        perm = cp.argsort(s.rng.random_sample((s.ensembles, s.walkers)), axis=1)
        w = cp.arange(s.walkers)[None, :]
        aa = a[:, None]
        bb = b[:, None]
        logratio = (s.betas[level] - s.betas[level + 1]) * (s.ll[bb, perm] - s.ll[aa, w])
        take = cp.log(s.rng.random_sample(logratio.shape)) < logratio
        s.swap_counts[level] += [int(take.sum()), take.size]
        for field in ("x", "physical", "ll", "lp", "waves", "A", "B", "labels"):
            values = getattr(s, field)
            left = values[aa, w].copy()
            right = values[bb, perm].copy()
            mask = take[(...,) + (None,) * (left.ndim - 2)]
            values[aa, w] = cp.where(mask, right, left)
            values[bb, perm] = cp.where(mask, left, right)
    hot = s.labels[-1].ravel()
    cold = s.labels[0].ravel()
    s.visited_hot[hot] = True
    returning = cold[s.visited_hot[cold]]
    s.round_trips[returning] += 1
    s.visited_hot[returning] = False


def swap_temperatures(s):
    """Fused neighbour exchange: build one state permutation, gather once.

    Only the exchange levels that the original kernel would process on this
    iteration are used; the RNG seed, the pairing permutation, the log-ratio
    and the acceptance mask are computed exactly as in the original code, so
    the accepted exchange pattern and every exchanged value are identical.
    """
    if not ENABLED:
        return swap_temperatures_baseline(s)
    cp = s.cp
    T = int(s.temperatures)
    E = int(s.ensembles)
    W = int(s.walkers)
    G = E * T
    levels = list(range(s.iteration % 2, T - 1, 2))
    takes = []
    for level in levels:
        key = f"{s.seed}:{s.iteration}:swap:{level}".encode()
        s.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        perm = cp.argsort(s.rng.random_sample((E, W)), axis=1)
        w = cp.arange(W)[None, :]
        aa = level
        bb = level + 1
        logratio = (s.betas[level] - s.betas[level + 1]) * (s.ll[bb::T, perm] - s.ll[level::T, w])
        take = cp.log(s.rng.random_sample(logratio.shape)) < logratio
        s.swap_counts[level] += [int(take.sum()), take.size]
        takes.append((level, perm, take))

    # Build a single destination -> source flat-index permutation over (G, W).
    # ``src`` holds, for every destination state, the flat index it reads from.
    src = cp.arange(G * W, dtype=cp.int64).reshape(G, W)
    for level, perm, take in takes:
        rows_a = src[level::T]           # (E, W)
        rows_b = src[level + 1::T]       # (E, W)
        b_perm = cp.take_along_axis(rows_b, perm, axis=1)   # (E, W)
        new_a = cp.where(take, b_perm, rows_a)
        swapped = cp.where(take, rows_a, b_perm)            # value that goes to b at perm[c]
        flat_index = (cp.arange(E, dtype=cp.int64)[:, None] * W + perm).ravel()
        new_b_flat = rows_b.ravel().copy()
        new_b_flat[flat_index] = swapped.ravel()
        new_b = new_b_flat.reshape(E, W)
        src[level::T] = new_a
        src[level + 1::T] = new_b
    idx = src.ravel()

    for field in ("x", "physical", "ll", "lp", "waves", "A", "B", "labels"):
        values = getattr(s, field)
        flat = values.reshape(G * W, -1)
        setattr(s, field, cp.take(flat, idx, axis=0).reshape(values.shape))

    hot = s.labels[-1].ravel()
    cold = s.labels[0].ravel()
    s.visited_hot[hot] = True
    returning = cold[s.visited_hot[cold]]
    s.round_trips[returning] += 1
    s.visited_hot[returning] = False


# ---------------------------------------------------------------------------
# fused geometry kernels
# ---------------------------------------------------------------------------

_GEOMETRY_SOURCE = r"""
// Fused EventPosterior.response_and_delay: one thread per state, both detectors.
// Every elementary operation is a separately rounded step (fmad off) to match
// the original sequence of CuPy element-wise kernels bit for bit.
extern "C" __global__ void sampler_response_delay(
    const double* __restrict__ physical,     // [N,55]
    double* __restrict__ fp_out,             // [N,2]
    double* __restrict__ fc_out,             // [N,2]
    double* __restrict__ dt_out,             // [N,2]
    double* __restrict__ geocentre_out,      // [N]
    const double* __restrict__ location,     // [2,3]
    const double* __restrict__ response,     // [2,3,3]
    const double gmst_trigger,
    const double gmst_rate,
    const double trigger,
    const double start,
    const int time_ref_index,
    const double speed_of_light,
    const int use_fma,
    int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const double* p = physical + s * 55;
    double ra = p[12], dec = p[13], psi = p[14];
    double arrival = trigger + p[11];
    double geocentre = arrival;
    double c = 0.0, sn = 0.0, cd = 0.0, sd = 0.0;
    double delay0 = 0.0, delay1 = 0.0;
    for (int it = 0; it < 4; ++it) {
        double t0 = geocentre - trigger;
        double t1 = gmst_rate * t0;
        double gmst = gmst_trigger + t1;
        double gha = gmst - ra;
        c = cos(gha);
        sn = sin(gha);
        cd = cos(dec);
        sd = sin(dec);
        // e = (cd*c, -cd*sn, sd) ; einsum('si,di->sd', e, -location)
        double e0 = cd * c;
        double e1 = (-cd) * sn;
        double e2 = sd;
        double a00 = -location[0];
        double a01 = -location[1];
        double a02 = -location[2];
        double a10 = -location[3];
        double a11 = -location[4];
        double a12 = -location[5];
        double d0, d1;
        if (use_fma) {
            // CuPy switches einsum('si,di->sd') to an FMA-contracted kernel
            // for small batches (n <= 149 on this build); keep its rounding.
            d0 = fma(e2, a02, fma(e1, a01, e0 * a00));
            d1 = fma(e2, a12, fma(e1, a11, e0 * a10));
        } else {
            d0 = (e0 * a00) + (e1 * a01);
            d0 = d0 + (e2 * a02);
            d1 = (e0 * a10) + (e1 * a11);
            d1 = d1 + (e2 * a12);
        }
        d0 = d0 / speed_of_light;
        d1 = d1 / speed_of_light;
        delay0 = d0;
        delay1 = d1;
        double ref_delay = (time_ref_index == 0) ? delay0 : delay1;
        geocentre = arrival - ref_delay;
    }
    double cpsi = cos(psi);
    double spsi = sin(psi);
    // x = stack((-cpsi*sn - spsi*c*sd, -cpsi*c + spsi*sn*sd, spsi*cd))
    double xs0 = (-cpsi) * sn;
    double xs1 = spsi * c;
    double xs2 = xs1 * sd;
    double x0 = xs0 - xs2;
    double xt0 = (-cpsi) * c;
    double xt1 = spsi * sn;
    double xt2 = xt1 * sd;
    double x1 = xt0 + xt2;
    double x2 = spsi * cd;
    // y = stack((spsi*sn - cpsi*c*sd, spsi*c + cpsi*sn*sd, cpsi*cd))
    double y0a = spsi * sn;
    double y0b = cpsi * c;
    double y0c = y0b * sd;
    double y0 = y0a - y0c;
    double y1a = spsi * c;
    double y1b = cpsi * sn;
    double y1c = y1b * sd;
    double y1 = y1a + y1c;
    double y2 = cpsi * cd;
    for (int d = 0; d < 2; ++d) {
        const double* r = response + d * 9;
        // dx = einsum('sj,dij->sdi', x, response) ; dy likewise
        double dx0, dx1, dx2, dy0, dy1, dy2;
        if (use_fma) {
            dx0 = fma(x2, r[2], fma(x1, r[1], x0 * r[0]));
            dx1 = fma(x2, r[5], fma(x1, r[4], x0 * r[3]));
            dx2 = fma(x2, r[8], fma(x1, r[7], x0 * r[6]));
            dy0 = fma(y2, r[2], fma(y1, r[1], y0 * r[0]));
            dy1 = fma(y2, r[5], fma(y1, r[4], y0 * r[3]));
            dy2 = fma(y2, r[8], fma(y1, r[7], y0 * r[6]));
        } else {
            dx0 = (x0 * r[0]) + (x1 * r[1]);
            dx0 = dx0 + (x2 * r[2]);
            dx1 = (x0 * r[3]) + (x1 * r[4]);
            dx1 = dx1 + (x2 * r[5]);
            dx2 = (x0 * r[6]) + (x1 * r[7]);
            dx2 = dx2 + (x2 * r[8]);
            dy0 = (y0 * r[0]) + (y1 * r[1]);
            dy0 = dy0 + (y2 * r[2]);
            dy1 = (y0 * r[3]) + (y1 * r[4]);
            dy1 = dy1 + (y2 * r[5]);
            dy2 = (y0 * r[6]) + (y1 * r[7]);
            dy2 = dy2 + (y2 * r[8]);
        }
        // fp = sum(x*dx - y*dy, axis=2)
        double f0 = (x0 * dx0) - (y0 * dy0);
        double f1 = (x1 * dx1) - (y1 * dy1);
        double f2 = (x2 * dx2) - (y2 * dy2);
        double fp = (f0 + f1) + f2;
        // fc = sum(x*dy + y*dx, axis=2)
        double g0 = (x0 * dy0) + (y0 * dx0);
        double g1 = (x1 * dy1) + (y1 * dx1);
        double g2 = (x2 * dy2) + (y2 * dx2);
        double fc = (g0 + g1) + g2;
        double delay = (d == 0) ? delay0 : delay1;
        double dt0 = geocentre - start;
        double dt = dt0 + delay;
        fp_out[s * 2 + d] = fp;
        fc_out[s * 2 + d] = fc;
        dt_out[s * 2 + d] = dt;
    }
    geocentre_out[s] = geocentre;
}
"""

_PHYSICAL_SOURCE = r"""
__device__ inline double logaddexp01(double y) {
    // Exact copy of cupy_logaddexp(0.0, y).
    if (0.0 == y) { return 0.0 + log(2.0); }
    return fmax(0.0, y) + log1p(exp(-fabs(0.0 - y)));
}

// Fused EventPosterior.physical_from_internal.
// Columns 6,7,9,12,14 (periodic mod), column 10 (distance-grid interp) are
// prepared by CuPy with the original expressions and passed in; the remaining
// nine transforms and the whole prior accumulation are one kernel, keeping the
// original left-to-right accumulation order.
extern "C" __global__ void sampler_physical_prior(
    const double* __restrict__ values,       // [N,55]
    double* __restrict__ physical,           // [N,55]
    double* __restrict__ lp_pre,             // [N]
    unsigned char* __restrict__ valid_out,   // [N]
    const double* __restrict__ lo,           // [15]
    const double* __restrict__ hi,           // [15]
    const double* __restrict__ width,        // [15] hi-lo
    const double* __restrict__ log_width,    // [15] log(hi-lo)
    const double* __restrict__ p10,          // [N]
    const double* __restrict__ term10,       // [N]
    const double* __restrict__ per5,         // [N,5]
    const double c0,                         // log(2/(hi^2-lo^2)) for col 0
    const double c1,                         // log(mass_ratio_normalizer)
    const double log2v,                      // log(2.)
    int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const double* v = values + s * 55;
    double* p = physical + s * 55;
    bool ok = true;
    #pragma unroll
    for (int i = 0; i < 55; ++i) { p[i] = v[i]; ok &= isfinite(v[i]); }
    double lp = 0.0;
    #pragma unroll
    for (int i = 0; i < 15; ++i) {
        if (i == 6) { p[6] = per5[s * 5 + 0]; lp = lp - log_width[6]; continue; }
        if (i == 7) { p[7] = per5[s * 5 + 1]; lp = lp - log_width[7]; continue; }
        if (i == 9) { p[9] = per5[s * 5 + 2]; lp = lp - log_width[9]; continue; }
        if (i == 12) { p[12] = per5[s * 5 + 3]; lp = lp - log_width[12]; continue; }
        if (i == 14) { p[14] = per5[s * 5 + 4]; lp = lp - log_width[14]; continue; }
        if (i == 10) {
            double pp = p10[s];
            p[10] = pp;
            ok = ok && (pp > lo[10]) && (pp < hi[10]);
            // add: log(hi-lo) - logaddexp(0,x) - logaddexp(0,-x)
            double x = v[10];
            double l1 = logaddexp01(x);
            double l2 = logaddexp01(-x);
            double t1 = log_width[10] - l1;
            double t2 = t1 - l2;
            lp = lp + t2;
            lp = lp + term10[s];
            continue;
        }
        double x = v[i];
        double ex = exp(-fabs(x));
        double ex1 = 1.0 + ex;
        double upos = 1.0 / ex1;
        double uneg = ex / ex1;
        double unit = (x >= 0.0) ? upos : uneg;
        double pp = lo[i] + (width[i] * unit);
        p[i] = pp;
        ok = ok && (pp > lo[i]) && (pp < hi[i]);
        double l1 = logaddexp01(x);
        double l2 = logaddexp01(-x);
        double t1 = log_width[i] - l1;
        double t2 = t1 - l2;
        lp = lp + t2;
        if (i == 0) {
            lp = lp + (log(pp) + c0);
        } else if (i == 1) {
            lp = lp + ((0.4 * log1p(pp) - 1.2 * log(pp)) - c1);
        } else if (i == 4 || i == 5 || i == 8) {
            lp = lp + (log(sin(pp)) - log2v);
        } else if (i == 13) {
            lp = lp + (log(cos(pp)) - log2v);
        } else {
            lp = lp - log_width[i];
        }
    }
    lp_pre[s] = lp;
    valid_out[s] = ok ? 1 : 0;
}
"""


_PROJECTION_SOURCE = r"""
// Fused AmplitudeTransport.coefficients: one block per state.  Replaces
//   h = (fp*w0 + fc*w1) * exp(-2*pi*i*dt*f) * calibration_factor
//   A = factor * sum(real(weighted_data*h))
//   B = factor * sum(inverse_psd*|h|^2)
// with a single kernel; the long reductions are block-local and deterministic.
extern "C" __global__ void sampler_project_ab(
    const double* __restrict__ physical,   // [N,55]
    const double* __restrict__ fp,         // [N,2]
    const double* __restrict__ fc,         // [N,2]
    const double* __restrict__ dt,         // [N,2]
    const double* __restrict__ wave,       // [N,2,NF,2] real/imag interleaved
    double* __restrict__ Aout,             // [N]
    double* __restrict__ Bout,             // [N]
    const double* __restrict__ frequency,  // [NF]
    const double* __restrict__ wd_re,      // [2,NF]
    const double* __restrict__ wd_im,      // [2,NF]
    const double* __restrict__ inv_psd,    // [2,NF]
    const double* __restrict__ cal_mean,   // [40]
    const double* __restrict__ cal_sigma,  // [40]
    const double* __restrict__ cal_basis,  // [2,10,NF]
    const double factor,
    const int nfreq,
    int n)
{
    extern __shared__ double smem[];
    double* snodes = smem;              // 40
    double* sA = smem + 40;
    double* sB = smem + 40 + blockDim.x;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const double* p = physical + s * 55;
        #pragma unroll
        for (int k = 0; k < 40; ++k) {
            snodes[k] = cal_mean[k] + cal_sigma[k] * p[15 + k];
        }
    }
    __syncthreads();
    const double* fpp = fp + s * 2;
    const double* fcp = fc + s * 2;
    const double* dtp = dt + s * 2;
    const double* w0 = wave + (s * 2 + 0) * (long)nfreq * 2;
    const double* w1 = wave + (s * 2 + 1) * (long)nfreq * 2;
    double accA = 0.0;
    double accB = 0.0;
    for (int f = tid; f < nfreq; f += blockDim.x) {
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            double y = (-6.283185307179586 * dtp[d]) * frequency[f];
            double co = cos(y);
            double si = sin(y);
            // h = fp*w0 + fc*w1  (polarizations h+ / hx at the reference distance)
            double w0re = w0[2 * f], w0im = w0[2 * f + 1];
            double w1re = w1[2 * f], w1im = w1[2 * f + 1];
            double hre = (fpp[d] * w0re) + (fcp[d] * w1re);
            double him = (fpp[d] * w0im) + (fcp[d] * w1im);
            // * exp(-2*pi*i*dt*f)
            double ere = (hre * co) - (him * si);
            double eim = (hre * si) + (him * co);
            // * calibration factor (1+amp)*(2+i*phase)/(2-i*phase)
            const double* b = cal_basis + d * 10 * nfreq;
            double amp = 0.0, pha = 0.0;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                double bk = b[k * nfreq + f];
                amp += snodes[d * 20 + k] * bk;
                pha += snodes[d * 20 + 10 + k] * bk;
            }
            double ph2 = pha * pha;
            double den = 4.0 + ph2;
            double rre = (4.0 - ph2) / den;
            double rim = (4.0 * pha) / den;
            double gre = (1.0 + amp) * rre;
            double gim = (1.0 + amp) * rim;
            double h2re = (ere * gre) - (eim * gim);
            double h2im = (ere * gim) + (eim * gre);
            accA += (wd_re[d * nfreq + f] * h2re) - (wd_im[d * nfreq + f] * h2im);
            double abs2 = (h2re * h2re) + (h2im * h2im);
            accB += inv_psd[d * nfreq + f] * abs2;
        }
    }
    sA[tid] = accA;
    sB[tid] = accB;
    __syncthreads();
    if (tid == 0) {
        double A = 0.0, B = 0.0;
        for (int t = 0; t < blockDim.x; ++t) { A += sA[t]; B += sB[t]; }
        Aout[s] = A * factor;
        Bout[s] = B * factor;
    }
}
"""

class _GeometryKernels:
    def __init__(self, cp):
        self.cp = cp
        self.module = cp.RawModule(
            code=_GEOMETRY_SOURCE + "\n" + _PHYSICAL_SOURCE + "\n" + _PROJECTION_SOURCE,
            options=("--std=c++17", "--fmad=false"),
            backend="nvrtc",
        )
        self.response = self.module.get_function("sampler_response_delay")
        self.physical = self.module.get_function("sampler_physical_prior")
        self.project = self.module.get_function("sampler_project_ab")
        self.block = int(os.environ.get("GWPT_PROJ_BLOCK", "128"))

    def response_and_delay(self, physical):
        cp = self.cp
        physical = cp.ascontiguousarray(physical)
        n = int(physical.shape[0])
        fp = cp.empty((n, 2), dtype=cp.float64)
        fc = cp.empty((n, 2), dtype=cp.float64)
        dt = cp.empty((n, 2), dtype=cp.float64)
        geocentre = cp.empty(n, dtype=cp.float64)
        m = self.model
        self.response(((n + 127) // 128,), (128,),
                      (physical, fp, fc, dt, geocentre, m.location, m.response,
                       np.float64(m.gmst_trigger), np.float64(7.29211585530659e-5),
                       np.float64(m.trigger), np.float64(m.start),
                       np.int32(getattr(m, "time_reference_index", 0)), np.float64(299792458.0),
                       np.int32(1 if n <= 149 else 0), np.int32(n)))
        return fp, fc, dt, geocentre

    def physical_and_prior(self, values):
        cp = self.cp
        m = self.model
        values = cp.ascontiguousarray(values)
        n = int(values.shape[0])
        x = values[:, 10]
        ex = cp.exp(-cp.abs(x))
        ex1 = 1.0 + ex
        unit = cp.where(x >= 0, 1.0 / ex1, ex / ex1)
        p10 = m._opt_lo10 + (m._opt_width10 * unit)
        term10 = cp.log(cp.interp(p10, m._opt_grid, m._opt_density))
        per5 = cp.stack((cp.mod(values[:, 6], 2 * math.pi),
                         cp.mod(values[:, 7], 2 * math.pi),
                         cp.mod(values[:, 9], 2 * math.pi),
                         cp.mod(values[:, 12], 2 * math.pi),
                         cp.mod(values[:, 14], math.pi)), axis=1)
        physical = cp.empty((n, 55), dtype=cp.float64)
        lp_pre = cp.empty(n, dtype=cp.float64)
        valid = cp.empty(n, dtype=cp.uint8)
        self.physical(((n + 127) // 128,), (128,),
                      (values, physical, lp_pre, valid,
                       m._opt_lo, m._opt_hi, m._opt_width, m._opt_logwidth,
                       p10, term10, per5,
                       np.float64(m._opt_c0), np.float64(m._opt_c1), np.float64(math.log(2.0)),
                       np.int32(n)))
        return physical, lp_pre, valid

    def coefficients(self, physical, wave):
        cp = self.cp
        m = self.model
        n = int(physical.shape[0])
        nfreq = int(m.frequency.size)
        A = cp.empty(n, dtype=cp.float64)
        B = cp.empty(n, dtype=cp.float64)
        fp, fc, dt, _ = m.response_and_delay(physical)
        wave_f = cp.ascontiguousarray(wave).view(cp.float64)
        block = self.block
        shared = (40 + 2 * block) * 8
        self.project((n,), (block,),
                     (physical, fp, fc, dt, wave_f, A, B, m.frequency,
                      m._opt_wd_re, m._opt_wd_im, m.inverse_psd,
                      m.calibration_mean, m.calibration_sigma, m.calibration_basis,
                      np.float64(m.factor), np.int32(nfreq), np.int32(n)),
                     shared_mem=shared)
        if bool(cp.any(~cp.isfinite(A) | ~cp.isfinite(B) | (B <= 0))):
            raise RuntimeError("invalid amplitude coefficients")
        return A, B


# ---------------------------------------------------------------------------
# installation
# ---------------------------------------------------------------------------

_INSTALLED = {}


def _prepare_constants(model):
    cp = model.cp
    contract = model.contract
    bounds = contract["source_bounds"]
    lo = np.asarray([b[0] for b in bounds], dtype=np.float64)
    hi = np.asarray([b[1] for b in bounds], dtype=np.float64)
    width = hi - lo
    logwidth = np.asarray([math.log(float(w)) for w in width], dtype=np.float64)
    model._opt_lo = cp.asarray(lo)
    model._opt_hi = cp.asarray(hi)
    model._opt_width = cp.asarray(width)
    model._opt_logwidth = cp.asarray(logwidth)
    model._opt_lo10 = np.float64(lo[10])
    model._opt_width10 = np.float64(width[10])
    model._opt_c0 = math.log(2.0 / (hi[0] * hi[0] - lo[0] * lo[0]))
    model._opt_c1 = math.log(contract["mass_ratio_normalizer"])
    model._opt_grid = cp.asarray(np.asarray(model.data["distance_grid"], dtype=np.float64))
    model._opt_density = cp.asarray(np.asarray(model.data["distance_density"], dtype=np.float64))
    model._opt_wd_re = cp.ascontiguousarray(model.weighted_data.real)
    model._opt_wd_im = cp.ascontiguousarray(model.weighted_data.imag)


def _patch_coefficients(model, kernels):
    """Replace AmplitudeTransport.coefficients with the fused projection."""
    import sys
    module = sys.modules.get("gwpe_cuda.amplitude_transport_candidate")
    if module is None or not hasattr(module, "AmplitudeTransport"):
        import gwpe_cuda.amplitude_transport_candidate as module
    cls = module.AmplitudeTransport
    original = cls.coefficients
    if getattr(cls, "_sampler_opt_patched", False):
        return original
    keep = {}

    def coefficients(self, physical_at_reference, wave_at_reference):
        base = self.base
        fast = getattr(base, "_opt_kernels", None)
        if fast is not None and base.cp is __import__("cupy") and \
                getattr(physical_at_reference, "dtype", None) is not None and \
                physical_at_reference.dtype == base.cp.float64 and \
                physical_at_reference.ndim == 2 and physical_at_reference.shape[1] == 55:
            return fast.coefficients(base.cp.ascontiguousarray(physical_at_reference),
                                     wave_at_reference)
        return keep["original"](self, physical_at_reference, wave_at_reference)

    keep["original"] = original
    cls.coefficients = coefficients
    cls._sampler_opt_patched = True
    return original


def install(model):
    """Install the sampler-side fast paths on one constructed event model."""
    if not ENABLED:
        return {"enabled": False, "level": 0}
    cp = model.cp
    status = {"enabled": True, "level": LEVEL, "response": False, "physical": False,
              "projection": False}
    _prepare_constants(model)
    kernels = _GeometryKernels(cp)
    kernels.model = model

    original_physical = model.physical_from_internal
    original_response = model.response_and_delay

    if LEVEL >= 2:
        def response_and_delay(physical):
            return kernels.response_and_delay(physical)
        model.response_and_delay = response_and_delay
        status["response"] = True

    if LEVEL >= 3:
        def physical_from_internal(values, xp):
            if xp is cp and getattr(values, "dtype", None) == cp.float64 and \
                    values.ndim == 2 and values.shape[1] == 55:
                physical, lp_pre, valid = kernels.physical_and_prior(values)
                calib_sum = cp.sum(-0.5 * values[:, 15:] ** 2
                                   - 0.5 * math.log(2 * math.pi), axis=1)
                lp = lp_pre + calib_sum
                valid = valid.astype(cp.bool_)
                valid &= cp.isfinite(lp)
                return physical, cp.where(valid, lp, -cp.inf), valid
            return original_physical(values, xp)
        model.physical_from_internal = physical_from_internal
        status["physical"] = True

    model._opt_kernels = kernels
    model._opt_original = {"physical_from_internal": original_physical,
                           "response_and_delay": original_response}
    if LEVEL >= 4:
        model._opt_original["coefficients"] = _patch_coefficients(model, kernels)
        status["projection"] = True
    _INSTALLED["model"] = model
    return status
