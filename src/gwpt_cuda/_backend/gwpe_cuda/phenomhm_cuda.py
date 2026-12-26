"""Strict-FP64 CUDA postprocessing for the BBHx 1.2.3 IMRPhenomHM modes.

BBHx evaluates the reviewed PhenomHM amplitude and phase ansatz on the GPU,
but version 1.2.3 fixes its reference frequency at the 22 amplitude peak and
uses the connected PhenomD merger-ringdown derivative as its time origin.
LAL uses the requested reference frequency and the pre-connection derivative.
The state-only terms below implement that exact change of origin.  No mode is
independently phase aligned: one common time translation and one orbital-phase
translation are applied to the complete mode set.

The CUDA kernels also synthesize general source-frame polarizations and, when
requested, expose the conventional LAL positive-frequency negative-m modes.
All production arrays and arithmetic are float64/complex128.
"""

from __future__ import annotations

import math

import numpy as np

from .phenomd_lal_convention import (
    _ALPHA1,
    _ALPHA2,
    _ALPHA3,
    _ALPHA4,
    _ALPHA5,
    _fit,
    lal_c2mrd,
)


_GAMMA2 = (
    1.010344404799477,
    0.0008993122007234548,
    0.283949116804459,
    -4.049752962958005,
    13.207828172665366,
    0.10396278486805426,
    -7.025059158961947,
    24.784892370130475,
    0.03093202475605892,
    -2.6924023896851663,
    9.609374464684983,
)
_GAMMA3 = (
    1.3081615607036106,
    -0.005537729694807678,
    -0.06782917938621007,
    -0.6689834970767117,
    3.403147966134083,
    -0.05296577374411866,
    -0.9923793203111362,
    4.820681208409587,
    -0.006134139870393713,
    -0.38429253308696365,
    1.7561754421985984,
)


def phenomd_peak_time_terms(
    mass1: object,
    mass2: object,
    chi1z: object,
    chi2z: object,
    fring: object,
    fdamp: object,
    *,
    xp: object = np,
) -> tuple[object, object, object, object]:
    """Return ``(f_peak, t0_lal, t0_bbhx, c2mrd)`` in geometric units.

    ``fring`` and ``fdamp`` are the PhenomD 22 ringdown quantities emitted by
    BBHx.  The function is array-module generic, so the W02 hot path keeps all
    state-dependent work on the CUDA device while CPU tests can audit the same
    equations independently.
    """

    total = mass1 + mass2
    eta = mass1 * mass2 / total**2
    delta = xp.sqrt(xp.maximum(0.0, 1.0 - 4.0 * eta))
    chipn = (
        0.5 * (chi1z + chi2z) * (1.0 - 76.0 * eta / 113.0)
        + 0.5 * delta * (chi1z - chi2z)
    )
    gamma2 = _fit(eta, chipn, _GAMMA2)
    gamma3 = _fit(eta, chipn, _GAMMA3)
    root = xp.sqrt(xp.maximum(0.0, 1.0 - gamma2**2))
    peak_offset = xp.where(gamma2 <= 1.0, root - 1.0, -1.0)
    f_peak = xp.abs(fring + fdamp * peak_offset * gamma3 / gamma2)

    alpha1, alpha2, alpha3, alpha4, alpha5 = (
        _fit(eta, chipn, coefficients)
        for coefficients in (_ALPHA1, _ALPHA2, _ALPHA3, _ALPHA4, _ALPHA5)
    )
    t0_lal = (
        alpha1
        + alpha2 / f_peak**2
        + alpha3 / xp.power(f_peak, 0.25)
        + alpha4
        / (
            fdamp
            * (1.0 + (f_peak - alpha5 * fring) ** 2 / fdamp**2)
        )
    ) / eta
    c2mrd = lal_c2mrd(mass1, mass2, chi1z, chi2z, fring, fdamp, xp=xp)
    return f_peak, t0_lal, t0_lal + c2mrd, c2mrd


_LAL_PHENOMD_RINGDOWN_SOURCE = r'''
extern "C" __global__ void lal_phenomd_ringdown_fp64(
    double* __restrict__ fringdown,
    double* __restrict__ fdamp,
    const double* __restrict__ mass1,
    const double* __restrict__ mass2,
    const double* __restrict__ chi1z,
    const double* __restrict__ chi2z,
    const double* __restrict__ spin_grid,
    const double* __restrict__ y_ring,
    const double* __restrict__ c1_ring,
    const double* __restrict__ c2_ring,
    const double* __restrict__ c3_ring,
    const double* __restrict__ y_damp,
    const double* __restrict__ c1_damp,
    const double* __restrict__ c2_damp,
    const double* __restrict__ c3_damp,
    const int grid_length,
    const int states)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;

    double m1 = mass1[state];
    double m2 = mass2[state];
    double spin1 = chi1z[state];
    double spin2 = chi2z[state];
    if (!(m1 > m2)) {
        const double mass_swap = m1;
        const double spin_swap = spin1;
        m1 = m2;
        m2 = mass_swap;
        spin1 = spin2;
        spin2 = spin_swap;
    }
    const double total = m1 + m2;
    const double eta = m1 * m2 / (total * total);
    const double eta2 = eta * eta;
    const double eta3 = eta2 * eta;
    const double seta = sqrt(1.0 - 4.0 * eta);
    const double normalized_m1 = 0.5 * (1.0 + seta);
    const double normalized_m2 = 0.5 * (1.0 - seta);
    const double normalized_m1_sq = normalized_m1 * normalized_m1;
    const double normalized_m2_sq = normalized_m2 * normalized_m2;
    const double final_spin_argument =
        normalized_m1_sq * spin1 + normalized_m2_sq * spin2;
    const double final_spin_argument2 = final_spin_argument * final_spin_argument;
    const double final_spin_argument3 = final_spin_argument2 * final_spin_argument;
    const double final_spin = eta * (
        3.4641016151377544
        - 4.399247300629289 * eta
        + 9.397292189321194 * eta2
        - 13.180949901606242 * eta3
        + final_spin_argument * (
            1.0 / eta
            - 0.0850917821418767
            - 5.837029316602263 * eta
            + (0.1014665242971878 - 2.0967746996832157 * eta)
                * final_spin_argument
            + (-1.3546806617824356 + 4.108962025369336 * eta)
                * final_spin_argument2
            + (-0.8676969352555539 + 2.064046835273906 * eta)
                * final_spin_argument3));

    const double mass_spin_argument = final_spin_argument /
        (normalized_m1_sq + normalized_m2_sq);
    const double eta4 = eta3 * eta;
    double radiated = (
        0.055974469826360077 * eta
        + 0.5809510763115132 * eta2
        - 0.9606726679372312 * eta3
        + 3.352411249771192 * eta4);
    radiated *= 1.0 + (
        -0.0030302335878845507
        - 2.0066110851351073 * eta
        + 7.7050567802399215 * eta2) * mass_spin_argument;
    radiated /= 1.0 + (
        -0.6714403054720589
        - 1.4756929437702908 * eta
        + 7.304676214885011 * eta2) * mass_spin_argument;
    const double final_mass = 1.0 - radiated;

    int lower = 0;
    int upper = grid_length - 1;
    if (final_spin <= spin_grid[0]) {
        lower = 0;
    } else if (final_spin >= spin_grid[upper]) {
        lower = upper - 1;
    } else {
        while (upper - lower > 1) {
            const int middle = lower + (upper - lower) / 2;
            if (final_spin < spin_grid[middle]) upper = middle;
            else lower = middle;
        }
    }
    const double offset = final_spin - spin_grid[lower];
    const double offset2 = offset * offset;
    const double offset3 = offset2 * offset;
    const double ring = y_ring[lower]
        + c1_ring[lower] * offset
        + c2_ring[lower] * offset2
        + c3_ring[lower] * offset3;
    const double damp = y_damp[lower]
        + c1_damp[lower] * offset
        + c2_damp[lower] * offset2
        + c3_damp[lower] * offset3;
    fringdown[state] = ring / final_mass;
    fdamp[state] = damp / final_mass;
}
'''


class LALPhenomDRingdownSpline:
    """CUDA evaluator for LAL's 1003-point natural PhenomD QNM spline."""

    def __init__(self, cp: object) -> None:
        from bbhx.waveforms.ringdownphenomd import (
            QNMData_a,
            QNMData_fdamp,
            QNMData_fring,
        )
        from scipy.interpolate import CubicSpline

        self.cp = cp
        grid = np.concatenate(
            (
                np.asarray(QNMData_a[:1], dtype=np.float64),
                np.asarray([-0.999], dtype=np.float64),
                np.asarray(QNMData_a[1:-1], dtype=np.float64),
                np.asarray([0.999], dtype=np.float64),
                np.asarray(QNMData_a[-1:], dtype=np.float64),
            )
        )
        ring = np.concatenate(
            (
                np.asarray(QNMData_fring[:1], dtype=np.float64),
                np.asarray([0.046411], dtype=np.float64),
                np.asarray(QNMData_fring[1:-1], dtype=np.float64),
                np.asarray([0.1521282], dtype=np.float64),
                np.asarray(QNMData_fring[-1:], dtype=np.float64),
            )
        )
        damp = np.concatenate(
            (
                np.asarray(QNMData_fdamp[:1], dtype=np.float64),
                np.asarray([0.0140102], dtype=np.float64),
                np.asarray(QNMData_fdamp[1:-1], dtype=np.float64),
                np.asarray([0.0016762], dtype=np.float64),
                np.asarray(QNMData_fdamp[-1:], dtype=np.float64),
            )
        )
        if (
            grid.dtype != np.float64
            or ring.dtype != np.float64
            or damp.dtype != np.float64
            or grid.size != 1003
            or ring.shape != grid.shape
            or damp.shape != grid.shape
            or np.any(np.diff(grid) <= 0.0)
        ):
            raise TypeError("invalid LAL PhenomD QNM spline constants")
        ring_spline = CubicSpline(grid, ring, bc_type="natural")
        damp_spline = CubicSpline(grid, damp, bc_type="natural")
        self.grid = cp.asarray(grid)
        self.ring = cp.asarray(ring)
        self.ring_c1 = cp.asarray(ring_spline.c[-2])
        self.ring_c2 = cp.asarray(ring_spline.c[-3])
        self.ring_c3 = cp.asarray(ring_spline.c[-4])
        self.damp = cp.asarray(damp)
        self.damp_c1 = cp.asarray(damp_spline.c[-2])
        self.damp_c2 = cp.asarray(damp_spline.c[-3])
        self.damp_c3 = cp.asarray(damp_spline.c[-4])
        self.kernel = cp.RawKernel(
            _LAL_PHENOMD_RINGDOWN_SOURCE,
            "lal_phenomd_ringdown_fp64",
            options=("--std=c++11",),
            backend="nvrtc",
        )

    def __call__(
        self,
        fringdown: object,
        fdamp: object,
        mass1: object,
        mass2: object,
        chi1z: object,
        chi2z: object,
        states: int,
        *unused_bbhx_spline_arguments: object,
    ) -> None:
        del unused_bbhx_spline_arguments
        states = int(states)
        if not states:
            return
        self.kernel(
            ((states + 255) // 256,),
            (256,),
            (
                fringdown,
                fdamp,
                mass1,
                mass2,
                chi1z,
                chi2z,
                self.grid,
                self.ring,
                self.ring_c1,
                self.ring_c2,
                self.ring_c3,
                self.damp,
                self.damp_c1,
                self.damp_c2,
                self.damp_c3,
                np.int32(self.grid.size),
                np.int32(states),
            ),
        )


_CUDA_SOURCE = r'''
struct Complex128 { double x; double y; };

__device__ __forceinline__ double factorial_small(const int value)
{
    const double table[9] = {
        1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0
    };
    return table[value];
}

/* _{-2}Y_lm(theta, 0) = sqrt((2l+1)/(4pi)) d^l_{m,2}(theta). */
__device__ __forceinline__ double swsh_minus2_phi_zero(
    const int ell, const int mm, const double theta)
{
    const double ch = cos(0.5 * theta);
    const double sh = sin(0.5 * theta);
    const double prefactor = sqrt(
        ((2.0 * ell + 1.0) / (4.0 * 3.141592653589793238462643383279502884))
        * factorial_small(ell + 2) * factorial_small(ell - 2)
        * factorial_small(ell + mm) * factorial_small(ell - mm));
    const int lower = max(0, 2 - mm);
    const int upper = min(ell + 2, ell - mm);
    double result = 0.0;
    for (int k = lower; k <= upper; ++k) {
        const int cosine_power = 2 * ell + 2 - mm - 2 * k;
        const int sine_power = mm - 2 + 2 * k;
        const double denominator =
            factorial_small(ell + 2 - k) * factorial_small(k)
            * factorial_small(mm - 2 + k) * factorial_small(ell - mm - k);
        const double sign = ((mm - 2 + k) & 1) ? -1.0 : 1.0;
        result += sign * pow(ch, cosine_power) * pow(sh, sine_power) / denominator;
    }
    return prefactor * result;
}

__device__ __forceinline__ Complex128 multiply(
    const double ar, const double ai, const double br, const double bi)
{
    Complex128 value;
    value.x = ar * br - ai * bi;
    value.y = ar * bi + ai * br;
    return value;
}

extern "C" __global__ void phenomhm_polarizations_fp64(
    const double* __restrict__ amplitude,
    const double* __restrict__ phase,
    const double* __restrict__ frequency,
    const double* __restrict__ points,
    const double* __restrict__ f_peak,
    const double* __restrict__ t0_bbhx,
    const double* __restrict__ c2mrd,
    const int* __restrict__ mode_ell,
    const int* __restrict__ mode_m,
    const int* __restrict__ work_mode_index,
    const int count,
    const int states,
    const int dimensions,
    const int selected_modes,
    const int work_modes,
    const int reference_mode_index,
    const int reference_frequency_index,
    const int mass1_index,
    const int mass2_index,
    const int coa_phase_index,
    const int inclination_index,
    const double reference_hz,
    const double mtsun,
    Complex128* __restrict__ plus,
    Complex128* __restrict__ cross)
{
    const long long output_index = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    if (output_index >= ((long long)states) * count) return;
    const int state = output_index / count;
    const int bin = output_index - ((long long)state) * count;
    const double* point = points + ((long long)state) * dimensions;
    const double total_mass_seconds =
        (point[mass1_index] + point[mass2_index]) * mtsun;
    const double reference_mf = total_mass_seconds * reference_hz;
    const double bridge = t0_bbhx[state] * (reference_mf - f_peak[state]);
    const long long reference_index =
        (((long long)state) * work_modes + reference_mode_index) * count
        + reference_frequency_index;
    const double phase22_reference = phase[reference_index];
    const double inclination = point[inclination_index];
    const double coa_phase = point[coa_phase_index];
    double plus_real = 0.0;
    double plus_imag = 0.0;
    double cross_real = 0.0;
    double cross_imag = 0.0;
    for (int selected = 0; selected < selected_modes; ++selected) {
        const int ell = mode_ell[selected];
        const int mm = mode_m[selected];
        const int work = work_mode_index[selected];
        const long long source_index =
            (((long long)state) * work_modes + work) * count + bin;
        const double correction =
            c2mrd[state] * total_mass_seconds * (frequency[bin] - reference_hz)
            - 0.5 * mm * phase22_reference
            + (1.0 - 0.5 * mm) * bridge
            - mm * coa_phase;
        double wave_sine, wave_cosine;
        sincos(-(phase[source_index] + correction), &wave_sine, &wave_cosine);
        const double real = amplitude[source_index] * wave_cosine;
        const double imag = amplitude[source_index] * wave_sine;
        const double parity = (ell & 1) ? -1.0 : 1.0;
        const double y_positive = swsh_minus2_phi_zero(ell, mm, inclination);
        const double y_negative = swsh_minus2_phi_zero(ell, -mm, inclination);
        const double plus_factor = 0.5 * (y_positive + parity * y_negative);
        const double cross_factor = 0.5 * (parity * y_negative - y_positive);
        plus_real += plus_factor * real;
        plus_imag += plus_factor * imag;
        cross_real += -cross_factor * imag;
        cross_imag += cross_factor * real;
    }
    plus[output_index].x = plus_real;
    plus[output_index].y = plus_imag;
    cross[output_index].x = cross_real;
    cross[output_index].y = cross_imag;
}

extern "C" __global__ void phenomhm_modes_fp64(
    const double* __restrict__ amplitude,
    const double* __restrict__ phase,
    const double* __restrict__ frequency,
    const double* __restrict__ points,
    const double* __restrict__ f_peak,
    const double* __restrict__ t0_bbhx,
    const double* __restrict__ c2mrd,
    const int* __restrict__ mode_ell,
    const int* __restrict__ mode_m,
    const int* __restrict__ work_mode_index,
    const int count,
    const int states,
    const int dimensions,
    const int selected_modes,
    const int work_modes,
    const int reference_mode_index,
    const int reference_frequency_index,
    const int mass1_index,
    const int mass2_index,
    const int coa_phase_index,
    const double reference_hz,
    const double mtsun,
    Complex128* __restrict__ output)
{
    const long long index = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    const long long size = ((long long)states) * selected_modes * count;
    if (index >= size) return;
    const int bin = index % count;
    const long long mode_state = index / count;
    const int selected = mode_state % selected_modes;
    const int state = mode_state / selected_modes;
    const double* point = points + ((long long)state) * dimensions;
    const double total_mass_seconds =
        (point[mass1_index] + point[mass2_index]) * mtsun;
    const double reference_mf = total_mass_seconds * reference_hz;
    const double bridge = t0_bbhx[state] * (reference_mf - f_peak[state]);
    const long long reference_index =
        (((long long)state) * work_modes + reference_mode_index) * count
        + reference_frequency_index;
    const double phase22_reference = phase[reference_index];
    const int ell = mode_ell[selected];
    const int mm = mode_m[selected];
    const int work = work_mode_index[selected];
    const long long source_index =
        (((long long)state) * work_modes + work) * count + bin;
    const double correction =
        c2mrd[state] * total_mass_seconds * (frequency[bin] - reference_hz)
        - 0.5 * mm * phase22_reference
        + (1.0 - 0.5 * mm) * bridge
        - mm * point[coa_phase_index];
    double wave_sine, wave_cosine;
    sincos(-(phase[source_index] + correction), &wave_sine, &wave_cosine);
    const double wave_real = amplitude[source_index] * wave_cosine;
    const double wave_imag = amplitude[source_index] * wave_sine;

    /* LAL full-frequency convention at f>0: support is carried by (l,-m). */
    const double parity = (ell & 1) ? -1.0 : 1.0;
    double factor_sine, factor_cosine;
    sincos(mm * (0.5 * 3.141592653589793238462643383279502884
                 - point[coa_phase_index]), &factor_sine, &factor_cosine);
    const Complex128 value = multiply(
        wave_real, wave_imag, parity * factor_cosine, parity * factor_sine);
    output[index] = value;
}
'''


class PhenomHMPostprocessor:
    """Fused CUDA mode-convention conversion and polarization synthesis."""

    def __init__(self, cp: object) -> None:
        self.cp = cp
        options = ("--std=c++11",)
        self.polarization_kernel = cp.RawKernel(
            _CUDA_SOURCE,
            "phenomhm_polarizations_fp64",
            options=options,
            backend="nvrtc",
        )
        self.mode_kernel = cp.RawKernel(
            _CUDA_SOURCE,
            "phenomhm_modes_fp64",
            options=options,
            backend="nvrtc",
        )

    @staticmethod
    def _common_arguments(
        amplitude: object,
        phase: object,
        frequency: object,
        points: object,
        f_peak: object,
        t0_bbhx: object,
        c2mrd: object,
        mode_ell: object,
        mode_m: object,
        work_mode_index: object,
        *,
        reference_mode_index: int,
        reference_frequency_index: int,
        mass1_index: int,
        mass2_index: int,
        coa_phase_index: int,
        reference_hz: float,
        mtsun: float,
    ) -> tuple[object, ...]:
        states, work_modes, count = phase.shape
        selected_modes = int(mode_ell.size)
        return (
            amplitude,
            phase,
            frequency,
            points,
            f_peak,
            t0_bbhx,
            c2mrd,
            mode_ell,
            mode_m,
            work_mode_index,
            np.int32(count),
            np.int32(states),
            np.int32(points.shape[1]),
            np.int32(selected_modes),
            np.int32(work_modes),
            np.int32(reference_mode_index),
            np.int32(reference_frequency_index),
            np.int32(mass1_index),
            np.int32(mass2_index),
            np.int32(coa_phase_index),
            np.float64(reference_hz),
            np.float64(mtsun),
        )

    def polarizations(self, *args: object, inclination_index: int, **kwargs: object):
        cp = self.cp
        states, _, count = args[1].shape
        plus = cp.empty((states, count), dtype=cp.complex128)
        cross = cp.empty_like(plus)
        common = self._common_arguments(*args, **kwargs)
        size = states * count
        if size:
            self.polarization_kernel(
                ((size + 255) // 256,),
                (256,),
                common[:-2]
                + (np.int32(inclination_index),)
                + common[-2:]
                + (plus, cross),
            )
        return plus, cross

    def modes(self, *args: object, **kwargs: object):
        cp = self.cp
        states, _, count = args[1].shape
        selected_modes = int(args[7].size)
        output = cp.empty((states, selected_modes, count), dtype=cp.complex128)
        common = self._common_arguments(*args, **kwargs)
        size = states * selected_modes * count
        if size:
            self.mode_kernel(
                ((size + 255) // 256,),
                (256,),
                common + (output,),
            )
        return output


def spin_weighted_minus2_harmonic_phi_zero(
    inclination: float,
    ell: int,
    m: int,
) -> float:
    """Small CPU audit helper for the fixed CUDA spherical-harmonic formula."""

    ch = math.cos(0.5 * inclination)
    sh = math.sin(0.5 * inclination)
    prefactor = math.sqrt(
        (2.0 * ell + 1.0)
        / (4.0 * math.pi)
        * math.factorial(ell + 2)
        * math.factorial(ell - 2)
        * math.factorial(ell + m)
        * math.factorial(ell - m)
    )
    result = 0.0
    for k in range(max(0, 2 - m), min(ell + 2, ell - m) + 1):
        sign = -1.0 if (m - 2 + k) % 2 else 1.0
        denominator = (
            math.factorial(ell + 2 - k)
            * math.factorial(k)
            * math.factorial(m - 2 + k)
            * math.factorial(ell - m - k)
        )
        result += (
            sign
            * ch ** (2 * ell + 2 - m - 2 * k)
            * sh ** (m - 2 + 2 * k)
            / denominator
        )
    return prefactor * result
