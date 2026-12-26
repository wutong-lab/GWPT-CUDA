"""Strict-FP64 native CUDA TaylorF2 waveform with optional 7PN tides.

The production path contains no LAL, JAX, or ripple runtime dependency.  Its
two CUDA kernels evaluate one small coefficient block per physical state and
then write source-frame ``h_plus``/``h_cross`` directly.  In particular, the
implementation does not materialize full amplitude, phase, or h22 grids.

The frozen W08 configuration follows LALSimulation TaylorF2 as shipped in
``lalsimulation-v6.2.1``: 3.5PN point-particle phase, 3.5PN aligned-spin phase,
7PN adiabatic tides, reviewed Newtonian SPA amplitude, the LAL Q-Love
relation, and termination at the smaller of Schwarzschild ISCO and contact.
The coefficient equations are those cited by the upstream implementation
(Buonanno et al. 2009 and its spin/tidal references).  This provenance is a
licensing input for E00 and must not be described as an original waveform
model.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from .waveforms import WaveformContractError, WaveformStatusCode


TAYLORF2_PHASE_ORDER = 7
TAYLORF2_SPIN_ORDER = 7
TAYLORF2_TIDAL_ORDER = 14
TAYLORF2_AMPLITUDE_ORDER = 0
TAYLORF2_MIN_COMPONENT_MASS_MSUN = 1.0
TAYLORF2_MAX_COMPONENT_MASS_MSUN = 3.0
TAYLORF2_MAX_MASS_RATIO = 3.0
TAYLORF2_MAX_ALIGNED_SPIN = 0.05
TAYLORF2_MAX_TIDAL_LAMBDA = 5000.0

_COEFFICIENT_COUNT = 16


def taylorf2_domain_metadata() -> dict[str, Any]:
    """Return the frozen conservative W08 BNS acceptance domain."""

    return {
        "canonical_mass_order": "mass1 >= mass2; spins and lambdas swap with bodies",
        "component_mass_msun": {
            "minimum_inclusive": TAYLORF2_MIN_COMPONENT_MASS_MSUN,
            "maximum_inclusive": TAYLORF2_MAX_COMPONENT_MASS_MSUN,
        },
        "canonical_mass_ratio": {
            "minimum": 1.0,
            "maximum_inclusive": TAYLORF2_MAX_MASS_RATIO,
        },
        "aligned_component_spins": {
            "minimum_inclusive": -TAYLORF2_MAX_ALIGNED_SPIN,
            "maximum_inclusive": TAYLORF2_MAX_ALIGNED_SPIN,
        },
        "dimensionless_tidal_deformability": {
            "minimum_inclusive": 0.0,
            "maximum_inclusive": TAYLORF2_MAX_TIDAL_LAMBDA,
        },
        "pn_orders": {
            "phase_twice_pn": TAYLORF2_PHASE_ORDER,
            "spin_twice_pn": TAYLORF2_SPIN_ORDER,
            "tidal_twice_pn": TAYLORF2_TIDAL_ORDER,
            "amplitude_twice_pn": TAYLORF2_AMPLITUDE_ORDER,
        },
        "termination": "minimum_of_Schwarzschild_ISCO_and_LAL_contact_frequency",
        "distance_mpc": "finite and strictly positive",
        "inclination_rad": {"minimum_inclusive": 0.0, "maximum_inclusive": np.pi},
        "reference_frequency": "finite, positive, and no larger than termination frequency",
        "precision": {"real": "float64", "complex": "complex128"},
    }


_CUDA_SOURCE = r"""
struct Complex128 { double x; double y; };

namespace {
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double PI_4 = 0.785398163397448309615660845819875721;
constexpr double EULER_GAMMA = 0.577215664901532860606512090082402431;
constexpr double MTSUN_SI = 4.925490947641267e-6;
constexpr double MRSUN_SI = 1476.6250380501247;
constexpr double MPC_SI = 3.0856775814913673e22;
constexpr double C_SI = 299792458.0;

__device__ inline double q_from_lambda(const double lambda) {
    if (lambda < 0.5) return 1.0;
    const double x = log(lambda);
    const double x2 = x * x;
    const double logq = 0.194 + 0.0936*x + 0.0474*x2
                      - 0.00421*x2*x + 0.000123*x2*x2;
    return exp(logq);
}

__device__ inline double compactness_from_lambda(const double lambda) {
    if (lambda <= 1.0e-15) return 0.5;
    const double x = log(lambda);
    double compactness = 0.371 - 0.0391*x + 0.001056*x*x;
    if (compactness > 0.5) compactness = 0.5;
    return compactness;
}

__device__ inline double so3(const double x) {
    return x * (25.0 + (38.0/3.0)*x);
}
__device__ inline double so5(const double x) {
    return -x * (1391.5/8.4 - x*(1.0-x)*10.0/3.0
               + x*(1276.0/8.1 + x*(1.0-x)*170.0/9.0));
}
__device__ inline double so6(const double x) {
    return PI*x*(1490.0/3.0 + 260.0*x);
}
__device__ inline double so7(const double x) {
    const double eta = x*(1.0-x);
    return x*(-17097.8035/4.8384 + eta*28764.25/6.72
             + eta*eta*47.35/1.44
             + x*(-7189.233785/1.524096 + eta*458.555/3.024
                  - eta*eta*534.5/7.2));
}
__device__ inline double tidal10(const double x) {
    const double x2=x*x, x4=x2*x2;
    return (-288.0 + 264.0*x)*x4;
}
__device__ inline double tidal12(const double x) {
    const double x2=x*x, x3=x2*x, x4=x2*x2;
    return (-15895.0/28.0 + 4595.0*x/28.0 + 5715.0*x2/14.0
            - 325.0*x3/7.0)*x4;
}
__device__ inline double tidal13(const double x) {
    const double x2=x*x, x4=x2*x2;
    return x4*24.0*(12.0-11.0*x)*PI;
}
__device__ inline double tidal14(const double x) {
    const double x2=x*x, x3=x2*x, x4=x2*x2;
    return -x4*5.0*(193986935.0/571536.0 - 14415613.0*x/381024.0
                    - 57859.0*x2/378.0 - 209495.0*x3/1512.0
                    + 965.0*x4/54.0 - 4.0*x4*x);
}
}

extern "C" __global__
void taylorf2_coefficients(const double* p, const long long rows,
                           const double f_ref, double* c) {
    const long long row = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (row >= rows) return;
    const double* x = p + 10*row;
    const double m1=x[0], m2=x[1], chi1=x[2], chi2=x[3];
    const double lambda1=x[4], lambda2=x[5], distance=x[6];
    const double mtot=m1+m2, x1=m1/mtot, x2=m2/mtot;
    const double eta=x1*x2, eta2=eta*eta, pfn=3.0/(128.0*eta);
    const double q1=q_from_lambda(lambda1), q2=q_from_lambda(lambda2);
    const double chi12=chi1*chi1, chi22=chi2*chi2, chi1chi2=chi1*chi2;

    double v0=1.0;
    double v2=5.0*(74.3/8.4 + 11.0*eta)/9.0;
    double v3=-16.0*PI + so3(x1)*chi1 + so3(x2)*chi2;
    double v4=5.0*(3058.673/7.056 + 5429.0*eta/7.0 + 617.0*eta2)/72.0;
    v4 += (247.0*eta/4.8 - 721.0*eta/4.8)*chi1chi2;
    v4 += ((-720.0*x1*x1/9.6)*q1 + x1*x1/9.6
          + (240.0*x1*x1/9.6)*q1 - 7.0*x1*x1/9.6)*chi12;
    v4 += ((-720.0*x2*x2/9.6)*q2 + x2*x2/9.6
          + (240.0*x2*x2/9.6)*q2 - 7.0*x2*x2/9.6)*chi22;
    const double so5sum=so5(x1)*chi1 + so5(x2)*chi2;
    double v5=5.0*(772.9/8.4 - 13.0*eta)*PI/9.0 + so5sum;
    double vl5=5.0*(772.9/8.4 - 13.0*eta)*PI/3.0 + 3.0*so5sum;
    const double vl6=-684.8/2.1;
    double v6=11583.231236531/4.694215680 - (640.0/3.0)*PI*PI
             - (684.8/2.1)*EULER_GAMMA
             + eta*(-15737.765635/3.048192 + (225.5/1.2)*PI*PI)
             + eta2*76.055/1.728 - eta2*eta*127.825/1.296
             + vl6*log(4.0);
    v6 += so6(x1)*chi1 + so6(x2)*chi2
        + (326.75/1.12 + 557.5*eta/1.8)*eta*chi1chi2;
    const double self61=(-4108.25/6.72 - 108.5*x1/1.2 + 125.5*x1*x1/3.6)*x1*x1;
    const double self62=(-4108.25/6.72 - 108.5*x2/1.2 + 125.5*x2*x2/3.6)*x2*x2;
    const double qm61=(4703.5/8.4 + 2935.0*x1/6.0 - 120.0*x1*x1)*x1*x1;
    const double qm62=(4703.5/8.4 + 2935.0*x2/6.0 - 120.0*x2*x2)*x2*x2;
    v6 += (qm61*q1+self61)*chi12 + (qm62*q2+self62)*chi22;
    double v7=PI*(770.96675/2.54016 + 378.515*eta/1.512
                 - 740.45*eta2/7.56)
             + so7(x1)*chi1 + so7(x2)*chi2;
    const double vt10=lambda1*tidal10(x1)+lambda2*tidal10(x2);
    const double vt12=lambda1*tidal12(x1)+lambda2*tidal12(x2);
    const double vt13=lambda1*tidal13(x1)+lambda2*tidal13(x2);
    const double vt14=lambda1*tidal14(x1)+lambda2*tidal14(x2);

    v0*=pfn; v2*=pfn; v3*=pfn; v4*=pfn; v5*=pfn; vl5*=pfn;
    v6*=pfn; const double vl6n=vl6*pfn; v7*=pfn;
    const double t10=vt10*pfn, t12=vt12*pfn, t13=vt13*pfn, t14=vt14*pfn;
    const double vr=cbrt(PI*mtot*MTSUN_SI*f_ref), lvr=log(vr);
    const double vr2=vr*vr, vr3=vr2*vr, vr4=vr3*vr, vr5=vr4*vr;
    const double vr6=vr5*vr, vr7=vr6*vr, vr10=vr5*vr5;
    const double vr12=vr10*vr2, vr13=vr12*vr, vr14=vr13*vr;
    const double ref=(v7*vr7 + (v6+vl6n*lvr)*vr6
                    + (v5+vl5*lvr)*vr5 + v4*vr4 + v3*vr3
                    + v2*vr2 + v0 + t14*vr14 + t13*vr13
                    + t12*vr12 + t10*vr10)/vr5;
    const double amp0=-4.0*m1*m2/(distance*MPC_SI)*MRSUN_SI*MTSUN_SI
                     *sqrt(PI/12.0)*sqrt(5.0/(32.0*eta));
    const double fisco=1.0/(pow(6.0,1.5)*PI*mtot*MTSUN_SI);
    const double compact1=compactness_from_lambda(lambda1);
    const double compact2=compactness_from_lambda(lambda2);
    const double r1=MRSUN_SI*m1/compact1, r2=MRSUN_SI*m2/compact2;
    const double rtot=(r1+r2)/C_SI;
    const double fcontact=sqrt((mtot*MTSUN_SI)/(rtot*rtot*rtot))/PI;
    double* out=c+16*row;
    out[0]=v0; out[1]=v2; out[2]=v3; out[3]=v4;
    out[4]=v5; out[5]=vl5; out[6]=v6; out[7]=vl6n; out[8]=v7;
    out[9]=t10; out[10]=t12; out[11]=t13; out[12]=t14;
    out[13]=ref; out[14]=amp0; out[15]=fmin(fisco,fcontact);
}

extern "C" __global__
void taylorf2_polarizations(const double* p, const double* c,
                            const double* frequency, const long long rows,
                            const long long bins, Complex128* hp, Complex128* hc) {
    const long long flat=(long long)blockDim.x*blockIdx.x + threadIdx.x;
    const long long size=rows*bins;
    if (flat >= size) return;
    const long long row=flat/bins, col=flat-row*bins;
    const double* x=p+10*row; const double* a=c+16*row;
    const double f=frequency[col];
    if (f > a[15]) {
        hp[flat].x=0.0; hp[flat].y=0.0;
        hc[flat].x=0.0; hc[flat].y=0.0;
        return;
    }
    const double v=cbrt(PI*(x[0]+x[1])*MTSUN_SI*f), lv=log(v);
    const double v2=v*v, v3=v2*v, v4=v3*v, v5=v4*v, v6=v5*v, v7=v6*v;
    const double v10=v5*v5, v12=v10*v2, v13=v12*v, v14=v13*v;
    double phase=(a[8]*v7 + (a[6]+a[7]*lv)*v6
                 + (a[4]+a[5]*lv)*v5 + a[3]*v4 + a[2]*v3
                 + a[1]*v2 + a[0] + a[12]*v14 + a[11]*v13
                 + a[10]*v12 + a[9]*v10)/v5;
    phase += -2.0*x[7] - a[13];
    const double angle=phase-PI_4, amplitude=a[14]*pow(v,-3.5);
    double base_re=amplitude*cos(angle), base_im=-amplitude*sin(angle);
    if (x[9] != 0.0) {
        double shift_sine, shift_cosine;
        sincos(2.0*PI*x[9]*f, &shift_sine, &shift_cosine);
        const double unshifted_re=base_re, unshifted_im=base_im;
        base_re=unshifted_re*shift_cosine + unshifted_im*shift_sine;
        base_im=unshifted_im*shift_cosine - unshifted_re*shift_sine;
    }
    const double ci=cos(x[8]), plus_factor=0.5*(1.0+ci*ci);
    hp[flat].x=plus_factor*base_re; hp[flat].y=plus_factor*base_im;
    hc[flat].x=ci*base_im; hc[flat].y=-ci*base_re;
}
"""


class TaylorF2WaveformWorkspace:
    """Reusable two-stage CUDA workspace for the frozen W08 configuration."""

    parameter_order = (
        "mass1",
        "mass2",
        "chi1z",
        "chi2z",
        "lambda1",
        "lambda2",
        "distance",
        "coa_phase",
        "inclination",
        "delta_tc",
    )

    def __init__(self, frequency_hz: object, *, reference_frequency_hz: float) -> None:
        frequency = np.asarray(frequency_hz)
        if (
            frequency.dtype != np.float64
            or frequency.ndim != 1
            or not frequency.size
            or not np.all(np.isfinite(frequency))
            or np.any(frequency <= 0.0)
            or np.any(np.diff(frequency) <= 0.0)
        ):
            raise WaveformContractError(
                "TaylorF2 frequency_hz must be finite, increasing float64 [frequency]"
            )
        if not np.isfinite(reference_frequency_hz) or reference_frequency_hz <= 0.0:
            raise WaveformContractError(
                "TaylorF2 reference frequency must be finite and positive"
            )
        try:
            from ..gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime

            loaded = preload_cuda_runtime()
            import cupy as cp
        except ImportError as exc:
            raise WaveformContractError(
                f"CuPy is required for native TaylorF2 CUDA: {exc}"
            ) from exc
        self.cp = cp
        self.frequency_host = frequency.copy()
        self.frequency_hz = cp.asarray(frequency, dtype=cp.float64)
        self.reference_frequency_hz = float(reference_frequency_hz)
        self.coefficient_kernel = cp.RawKernel(
            _CUDA_SOURCE,
            "taylorf2_coefficients",
            options=("--std=c++11",),
        )
        self.polarization_kernel = cp.RawKernel(
            _CUDA_SOURCE,
            "taylorf2_polarizations",
            options=("--std=c++11",),
        )
        self.loaded_runtime_libraries = tuple(loaded)
        self._closed = False

    def capabilities(self) -> dict[str, Any]:
        if self._closed:
            raise WaveformContractError("TaylorF2 workspace is closed")
        device = self.cp.cuda.Device()
        return {
            "component": "TaylorF2 3.5PN aligned-spin plus optional 7PN tides",
            "component_status": "native_cuda",
            "backend": "native_cuda_rawkernel_two_stage",
            "precision": {
                "real": "float64",
                "complex": "complex128",
                "fast_math": False,
                "tf32": False,
            },
            "runtime_dependencies": {"lal": False, "jax": False, "ripple": False},
            "runtime_domain": deepcopy(taylorf2_domain_metadata()),
            "device_id": int(device.id),
            "frequency_bins": int(self.frequency_hz.size),
            "persistent_workspace_bytes": int(self.frequency_hz.nbytes),
            "per_state_temporary_bytes": int(_COEFFICIENT_COUNT * 8),
            "full_grid_intermediates": [],
            "direct_outputs": ["h_plus", "h_cross"],
            "preloaded_cuda_libraries": list(self.loaded_runtime_libraries),
        }

    def _canonicalize(self, matrix: object) -> object:
        cp = self.cp
        canonical = matrix.copy()
        swap = canonical[:, 0] < canonical[:, 1]
        bodies = canonical[:, :6].copy()
        canonical[:, 0] = cp.where(swap, bodies[:, 1], bodies[:, 0])
        canonical[:, 1] = cp.where(swap, bodies[:, 0], bodies[:, 1])
        canonical[:, 2] = cp.where(swap, bodies[:, 3], bodies[:, 2])
        canonical[:, 3] = cp.where(swap, bodies[:, 2], bodies[:, 3])
        canonical[:, 4] = cp.where(swap, bodies[:, 5], bodies[:, 4])
        canonical[:, 5] = cp.where(swap, bodies[:, 4], bodies[:, 5])
        return canonical

    def evaluate_device(self, parameters: object) -> tuple[object, object, object, object]:
        if self._closed:
            raise WaveformContractError("TaylorF2 workspace is closed")
        cp = self.cp
        if not isinstance(parameters, cp.ndarray):
            raise WaveformContractError(
                "TaylorF2 parameters must already be a CuPy device array"
            )
        if parameters.dtype != cp.float64:
            raise WaveformContractError("TaylorF2 parameters must already be float64")
        matrix = parameters[None, :] if parameters.ndim == 1 else parameters
        if matrix.ndim != 2 or matrix.shape[1] != len(self.parameter_order):
            raise WaveformContractError("TaylorF2 parameters must have shape [batch, 10]")
        canonical = self._canonicalize(matrix)
        batch, bins = int(canonical.shape[0]), int(self.frequency_hz.size)
        status = cp.full(batch, int(WaveformStatusCode.OK), dtype=cp.int32)
        plus = cp.full((batch, bins), cp.nan + 1j * cp.nan, dtype=cp.complex128)
        cross = cp.full_like(plus, cp.nan + 1j * cp.nan)
        finite = cp.all(cp.isfinite(canonical), axis=1)
        positive_mass = (canonical[:, 0] > 0.0) & (canonical[:, 1] > 0.0)
        safe_mass2 = cp.where(positive_mass, canonical[:, 1], 1.0)
        ratio = canonical[:, 0] / safe_mass2
        domain = (
            positive_mass
            & (canonical[:, 0] >= TAYLORF2_MIN_COMPONENT_MASS_MSUN)
            & (canonical[:, 0] <= TAYLORF2_MAX_COMPONENT_MASS_MSUN)
            & (canonical[:, 1] >= TAYLORF2_MIN_COMPONENT_MASS_MSUN)
            & (canonical[:, 1] <= TAYLORF2_MAX_COMPONENT_MASS_MSUN)
            & (ratio <= TAYLORF2_MAX_MASS_RATIO)
            & (cp.abs(canonical[:, 2]) <= TAYLORF2_MAX_ALIGNED_SPIN)
            & (cp.abs(canonical[:, 3]) <= TAYLORF2_MAX_ALIGNED_SPIN)
            & (canonical[:, 4] >= 0.0)
            & (canonical[:, 4] <= TAYLORF2_MAX_TIDAL_LAMBDA)
            & (canonical[:, 5] >= 0.0)
            & (canonical[:, 5] <= TAYLORF2_MAX_TIDAL_LAMBDA)
            & (canonical[:, 6] > 0.0)
            & (canonical[:, 8] >= 0.0)
            & (canonical[:, 8] <= np.pi)
        )
        status[~finite] = int(WaveformStatusCode.INVALID_INPUT)
        status[finite & ~domain] = int(WaveformStatusCode.OUTSIDE_DOMAIN)
        valid = finite & domain
        if bool(cp.any(valid)):
            indices = cp.flatnonzero(valid)
            selected = cp.ascontiguousarray(canonical[indices])
            valid_batch = int(selected.shape[0])
            coefficients = cp.empty(
                (valid_batch, _COEFFICIENT_COUNT), dtype=cp.float64
            )
            threads = 128
            self.coefficient_kernel(
                ((valid_batch + threads - 1) // threads,),
                (threads,),
                (
                    selected,
                    np.int64(valid_batch),
                    np.float64(self.reference_frequency_hz),
                    coefficients,
                ),
            )
            reference_ok = coefficients[:, 15] >= self.reference_frequency_hz
            if bool(cp.any(reference_ok)):
                executable = cp.flatnonzero(reference_ok)
                executable_parameters = cp.ascontiguousarray(selected[executable])
                executable_coefficients = cp.ascontiguousarray(coefficients[executable])
                executable_batch = int(executable.shape[0])
                valid_plus = cp.empty(
                    (executable_batch, bins), dtype=cp.complex128
                )
                valid_cross = cp.empty_like(valid_plus)
                work = executable_batch * bins
                self.polarization_kernel(
                    ((work + threads - 1) // threads,),
                    (threads,),
                    (
                        executable_parameters,
                        executable_coefficients,
                        self.frequency_hz,
                        np.int64(executable_batch),
                        np.int64(bins),
                        valid_plus,
                        valid_cross,
                    ),
                )
                output_indices = indices[executable]
                plus[output_indices] = valid_plus
                cross[output_indices] = valid_cross
                numerical = cp.all(cp.isfinite(valid_plus), axis=1) & cp.all(
                    cp.isfinite(valid_cross), axis=1
                )
                if bool(cp.any(~numerical)):
                    status[output_indices[~numerical]] = int(
                        WaveformStatusCode.NUMERICAL_FAILURE
                    )
            if bool(cp.any(~reference_ok)):
                status[indices[~reference_ok]] = int(WaveformStatusCode.OUTSIDE_DOMAIN)
        return plus, cross, status, canonical

    def close(self) -> None:
        for name in (
            "frequency_hz",
            "coefficient_kernel",
            "polarization_kernel",
        ):
            if hasattr(self, name):
                delattr(self, name)
        self._closed = True
