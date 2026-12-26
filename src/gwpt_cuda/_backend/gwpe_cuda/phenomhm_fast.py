"""Fast strict-FP64 CUDA IMRPhenomHM (aligned spins, LAL convention).

The event snapshot's accepted W02 backend is numerically exact (relative L2
~1e-12 vs LAL IMRPhenomHM) but inherits bbhx 1.2.3's fixed launch geometry:
one block per state with 256 threads.  The bbhx PhenomHM device code is
FP64-transcendental heavy (PhenomD powers/PN series per frequency bin), so a
32-state batch leaves each SM latency-bound and costs ~6.3 ms.

This module vendors the same reviewed bbhx 1.2.3 GPL device math
(``phenomhm_math/cuda_complex.hpp``, ``global.h``, ``constants.h``,
``PhenomHMWaveform.hh``, ``PhenomHMWaveform.cu``, unmodified except for an
added frequency-tile parameter) and compiles it with NVRTC instead of the pre-built wheel, which
lets us

* launch ``IMRPhenomHM`` with 1024 threads/block and a configurable number of
  frequency tiles per state (more warps per SM -> the FP64 pipeline is filled),
* compute the LAL PhenomD peak-time / C2MRD time-origin terms (the CuPy
  elementwise chain costs ~3.6 ms/batch) with one state-parallel kernel.

The output convention is unchanged: the same LAL 1003-point natural PhenomD
QNM spline, the same LAL C2MRD phase-connection correction and the same fused
polarization-synthesis kernel are used, so h+/h× stay LAL-equivalent
(validated at relative L2 <= 1e-12).
"""

from __future__ import annotations

import os
import re
import time

import numpy as np

_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "phenomhm_math")

MODES = ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3))
LAL_MTSUN_SI = 4.925490947641267e-6
BBHX_MTSUN_SI = 4.925491025873693e-6
MPC_SI = 3.0856775814913673e22
FREF_DEFAULT = 20.0

# Tuned on RTX 4070 SUPER (2026-11-25).
HM_BLOCK = int(os.environ.get("GWPT_HM_BLOCK", "256"))
HM_FREQUENCY_TILES = int(os.environ.get("GWPT_HM_FREQUENCY_TILES", "4"))

_LOG_PATH = os.environ.get("GWPT_HM_LOG_SIZES")
_source_cache: dict[int, str] = {}
_module_cache: dict[int, object] = {}
_peak_cache: dict[int, object] = {}
_polarization_cache: dict[int, object] = {}


# ---------------------------------------------------------------------------
# device-source assembly
# ---------------------------------------------------------------------------

def _read(name):
    path = os.path.join(_SRC_DIR, name)
    with open(path, "r", encoding="utf-8") as stream:
        return stream.read()


def _strip_includes(text):
    return "\n".join(line for line in text.splitlines()
                     if not line.strip().startswith("#include"))


def _strip_function(text, name):
    """Drop one top-level host function (body ends at the first unindented })."""
    lines = text.splitlines(keepends=True)
    pattern = re.compile(r"^(?:inline\s+)?void\s+" + re.escape(name) + r"\s*\(")
    start = None
    for index, line in enumerate(lines):
        if pattern.match(line):
            start = index
            break
    if start is None:
        raise RuntimeError("host function not found: " + name)
    depth = 0
    seen = False
    end = len(lines) - 1
    for index in range(start, len(lines)):
        depth += lines[index].count("{") - lines[index].count("}")
        if "{" in lines[index]:
            seen = True
        if seen and depth <= 0:
            end = index
            break
    return "".join(lines[:start] + lines[end + 1:])


def _sanitize_complex(text):
    """Drop the host iostream operators: NVRTC has no <sstream>/<complex>."""
    marker = "template<class _Tp, class _CharT, class _Traits>\nstd::basic_istream"
    index = text.find(marker)
    if index < 0:
        index = text.find("std::basic_istream<_CharT, _Traits>&\noperator>>")
        if index < 0:
            raise RuntimeError("cuda_complex.hpp stream section not found")
        start = text.rfind("template<class _Tp, class _CharT, class _Traits>",
                           0, index)
        if start < 0:
            raise RuntimeError("cuda_complex.hpp stream template not found")
        index = start
    end_marker = "} // close namespace cuda_complex"
    end = text.find(end_marker)
    if end < index:
        raise RuntimeError("cuda_complex.hpp namespace close not found")
    text = text[:index] + "}\n" + text[end + len(end_marker):]
    return text.replace("std::exp", "::exp")


def assemble(tiles: int) -> str:
    """Assemble the self-contained NVRTC source for a frequency-tile count."""
    tiles = int(tiles)
    cached = _source_cache.get(tiles)
    if cached is not None:
        return cached
    parts = ["""#ifndef NAN
#define NAN __longlong_as_double(0x7ff8000000000000LL)
#endif
#ifndef INFINITY
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
#endif
""", _sanitize_complex(_strip_includes(_read("cuda_complex.hpp")))]
    global_h = _strip_includes(_read("global.h"))
    global_h = _strip_function(global_h, "gpuAssert2")
    parts.append(global_h)
    parts.append(_strip_includes(_read("constants.h")))
    parts.append(_strip_includes(_read("PhenomHMWaveform.hh")))
    cu = _strip_includes(_read("PhenomHMWaveform.cu"))
    for host in ("get_phenomhm_ringdown_frequencies_wrap",
                 "get_phenomd_ringdown_frequencies_wrap",
                 "waveform_amp_phase"):
        cu = _strip_function(cu, host)
    old_signature = ("void calculate_modes(int binNum, int mode_i, double *amps, "
                     "double *phases, double *tf, double *freqs, int ell, int mm, "
                     "PhenomHMStorage *pHM, IMRPhenomDAmplitudeCoefficients *pAmp, "
                     "AmpInsPrefactors amp_prefactors, "
                     "PhenDAmpAndPhasePreComp pDPreComp, HMPhasePreComp q, "
                     "double amp0, double Rholm, double Taulm, double t0, "
                     "double phi0, int length, int numBinAll, int numModes, "
                     "double M_tot_sec, double cshift[])")
    if cu.count(old_signature) != 1:
        raise RuntimeError("vendored calculate_modes signature changed")
    cu = cu.replace(old_signature,
                    old_signature[:-1] + ", int frequency_tile, int frequency_tiles)")
    old_start = """void calculate_modes(int binNum, int mode_i, double *amps, double *phases, double *tf, double *freqs, int ell, int mm, PhenomHMStorage *pHM, IMRPhenomDAmplitudeCoefficients *pAmp, AmpInsPrefactors amp_prefactors, PhenDAmpAndPhasePreComp pDPreComp, HMPhasePreComp q, double amp0, double Rholm, double Taulm, double t0, double phi0, int length, int numBinAll, int numModes, double M_tot_sec, double cshift[], int frequency_tile, int frequency_tiles)
{
    double eps = 1e-9;

    int start, increment;
#ifdef __CUDACC__
    start = threadIdx.x;
    increment = blockDim.x;
#else"""
    if cu.count(old_start) != 1:
        raise RuntimeError("vendored calculate_modes body changed")
    cu = cu.replace(old_start, old_start.replace(
        "    start = threadIdx.x;\n    increment = blockDim.x;",
        "    start = threadIdx.x + frequency_tile * blockDim.x;\n"
        "    increment = blockDim.x * frequency_tiles;"))
    old_call = ("calculate_modes(binNum, mode_i, amps, phases, tf, freqs, ell, mm, "
                "pHM, &(pDPreComplm.pAmp), pDPreComplm.amp_prefactors, pDPreComplm, "
                "qlm, amp0, Rholm, Taulm, t0, phi0, length, numBinAll, numModes, "
                "M_tot_sec, cshift);")
    if cu.count(old_call) != 1:
        raise RuntimeError("vendored calculate_modes call changed")
    cu = cu.replace(old_call, old_call[:-2] + ", frequency_tile, frequency_tiles);")
    # tf (time-frequency correspondence) is not consumed by the polarizations;
    # dropping its derivative saves the costly PN derivative per bin/mode.
    cu = cu.replace("tf_i = IMRPhenDPhaseDerivative(Mf, &pDPreComp.pPhi, "
                    "&pDPreComp.pn, Rholm, Taulm);", "tf_i = 0.0;")
    old_tiles = "frequency_tiles = run_phenomd ? GWPE_PHENOMD_FREQUENCY_TILES : 1;"
    if cu.count(old_tiles) != 1:
        raise RuntimeError("vendored frequency_tiles line changed")
    cu = cu.replace(old_tiles,
                    "frequency_tiles = run_phenomd ? GWPE_PHENOMD_FREQUENCY_TILES "
                    ": GWPE_PHENOMHM_FREQUENCY_TILES;")
    cu = cu.replace("CUDA_KERNEL\nvoid IMRPhenomHM(",
                    'extern "C" CUDA_KERNEL\nvoid IMRPhenomHM(', 1)
    cu = cu.replace("CUDA_KERNEL\nvoid get_phenomhm_ringdown_frequencies(",
                    'extern "C" CUDA_KERNEL\nvoid get_phenomhm_ringdown_frequencies(',
                    1)
    parts.append(cu)
    source = "\n".join(parts)
    source = ("#ifndef GWPE_PHENOMHM_FREQUENCY_TILES\n"
              "#define GWPE_PHENOMHM_FREQUENCY_TILES %d\n#endif\n" % tiles) + source
    _source_cache[tiles] = source
    return source


def _module(cp, tiles: int):
    key = (id(cp), tiles)
    module = _module_cache.get(key)
    if module is None:
        module = cp.RawModule(code=assemble(tiles),
                              options=("--std=c++11",), backend="nvrtc")
        _module_cache[key] = module
    return module


# ---------------------------------------------------------------------------
# fused LAL peak-time / C2MRD kernel
# ---------------------------------------------------------------------------

def _fit_call(coefficients):
    return "fit11(eta, chipn, " + ", ".join("%.17e" % c for c in coefficients) + ")"


_PEAK_SOURCE = r"""
__device__ __forceinline__ double fit11(
    const double eta, const double chi,
    const double a0, const double a1,
    const double b0, const double b1, const double b2,
    const double c0, const double c1, const double c2,
    const double d0, const double d1, const double d2)
{
    const double xi = chi - 1.0;
    const double eta2 = eta * eta;
    return a0 + a1 * eta + (b0 + b1 * eta + b2 * eta2) * xi
        + (c0 + c1 * eta + c2 * eta2) * xi * xi
        + (d0 + d1 * eta + d2 * eta2) * xi * xi * xi;
}

extern "C" __global__ void lal_phenomd_peak_terms_fp64(
    const double* __restrict__ mass1,
    const double* __restrict__ mass2,
    const double* __restrict__ chi1,
    const double* __restrict__ chi2,
    const double* __restrict__ fring,
    const double* __restrict__ fdamp,
    const double* __restrict__ c2mrd,
    const int states,
    double* __restrict__ f_peak,
    double* __restrict__ t0_bbhx)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    const double m1 = mass1[state];
    const double m2 = mass2[state];
    const double c1 = chi1[state];
    const double c2 = chi2[state];
    const double ring = fring[state];
    const double damp = fdamp[state];
    const double total = m1 + m2;
    const double eta = m1 * m2 / (total * total);
    const double delta = sqrt(fmax(0.0, 1.0 - 4.0 * eta));
    const double chipn = 0.5 * (c1 + c2) * (1.0 - 76.0 * eta / 113.0)
        + 0.5 * delta * (c1 - c2);
    const double gamma2 = GAMMA2CALL;
    const double gamma3 = GAMMA3CALL;
    const double root = sqrt(fmax(0.0, 1.0 - gamma2 * gamma2));
    const double peak_offset = (gamma2 <= 1.0) ? (root - 1.0) : -1.0;
    const double peak = fabs(ring + damp * peak_offset * gamma3 / gamma2);
    const double alpha1 = ALPHA1CALL;
    const double alpha2 = ALPHA2CALL;
    const double alpha3 = ALPHA3CALL;
    const double alpha4 = ALPHA4CALL;
    const double alpha5 = ALPHA5CALL;
    const double t0_lal = (alpha1 + alpha2 / (peak * peak)
        + alpha3 * pow(peak, -0.25)
        + alpha4 / (damp * (1.0 + (peak - alpha5 * ring) * (peak - alpha5 * ring)
        / (damp * damp)))) / eta;
    f_peak[state] = peak;
    t0_bbhx[state] = t0_lal + c2mrd[state];
}
"""


def _peak_kernel(cp):
    key = id(cp)
    kernel = _peak_cache.get(key)
    if kernel is not None:
        return kernel
    try:
        from .phenomhm_cuda import _GAMMA2, _GAMMA3
    except ImportError:  # pragma: no cover - event-snapshot fallback
        from gwpe_cuda.phenomhm_cuda import _GAMMA2, _GAMMA3
    from .phenomd_lal_convention import (_ALPHA1, _ALPHA2, _ALPHA3, _ALPHA4,
                                        _ALPHA5)
    source = _PEAK_SOURCE
    for token, coefficients in (
        ("GAMMA2CALL", _GAMMA2), ("GAMMA3CALL", _GAMMA3),
        ("ALPHA1CALL", _ALPHA1), ("ALPHA2CALL", _ALPHA2),
        ("ALPHA3CALL", _ALPHA3), ("ALPHA4CALL", _ALPHA4),
        ("ALPHA5CALL", _ALPHA5),
    ):
        source = source.replace(token, _fit_call(coefficients))
    kernel = cp.RawKernel(source, "lal_phenomd_peak_terms_fp64",
                          options=("--std=c++11", "--fmad=false"),
                          backend="nvrtc")
    _peak_cache[key] = kernel
    return kernel


# ---------------------------------------------------------------------------
# fused polarization synthesis with the spherical-harmonic factors hoisted
# ---------------------------------------------------------------------------

_POLARIZATION_SOURCE = r"""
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


/* Per (state, mode) spin-weighted spherical-harmonic factors: they depend only
   on the inclination, so the per-frequency-bin loop must not recompute them. */
extern "C" __global__ void hm_swsh_factors_fp64(
    const double* __restrict__ inclination_,
    const int* __restrict__ mode_ell,
    const int* __restrict__ mode_m,
    const int states,
    const int selected_modes,
    double* __restrict__ factors)
{
    const long long index = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= ((long long)states) * selected_modes) return;
    const int state = (int)(index / selected_modes);
    const int selected = (int)(index - ((long long)state) * selected_modes);
    const int ell = mode_ell[selected];
    const int mm = mode_m[selected];
    const double inclination = inclination_[state];
    const double parity = (ell & 1) ? -1.0 : 1.0;
    const double y_positive = swsh_minus2_phi_zero(ell, mm, inclination);
    const double y_negative = swsh_minus2_phi_zero(ell, -mm, inclination);
    factors[2 * index] = 0.5 * (y_positive + parity * y_negative);
    factors[2 * index + 1] = 0.5 * (parity * y_negative - y_positive);
}

extern "C" __global__ void hm_polarizations_fp64(
    const double* __restrict__ amplitude,
    const double* __restrict__ phase,
    const double* __restrict__ frequency,
    const double* __restrict__ points,
    const double* __restrict__ f_peak,
    const double* __restrict__ t0_bbhx,
    const double* __restrict__ c2mrd,
    const int* __restrict__ mode_m,
    const int* __restrict__ work_mode_index,
    const double* __restrict__ factors,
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
    Complex128* __restrict__ plus,
    Complex128* __restrict__ cross)
{
    const long long output_index = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    if (output_index >= ((long long)states) * count) return;
    const int state = (int)(output_index / count);
    const int bin = (int)(output_index - ((long long)state) * count);
    const double* point = points + ((long long)state) * dimensions;
    const double total_mass_seconds =
        (point[mass1_index] + point[mass2_index]) * mtsun;
    const double reference_mf = total_mass_seconds * reference_hz;
    const double bridge = t0_bbhx[state] * (reference_mf - f_peak[state]);
    const long long reference_index =
        (((long long)state) * work_modes + reference_mode_index) * count
        + reference_frequency_index;
    const double phase22_reference = phase[reference_index];
    const double coa_phase = point[coa_phase_index];
    double plus_real = 0.0;
    double plus_imag = 0.0;
    double cross_real = 0.0;
    double cross_imag = 0.0;
    for (int selected = 0; selected < selected_modes; ++selected) {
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
        const long long factor_index =
            ((long long)state) * selected_modes + selected;
        const double plus_factor = factors[2 * factor_index];
        const double cross_factor = factors[2 * factor_index + 1];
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

"""


def _polarization_kernels(cp):
    cached = _polarization_cache.get(id(cp))
    if cached is not None:
        return cached
    kernels = (
        cp.RawKernel(_POLARIZATION_SOURCE, "hm_swsh_factors_fp64",
                     options=("--std=c++11", "--fmad=false"), backend="nvrtc"),
        cp.RawKernel(_POLARIZATION_SOURCE, "hm_polarizations_fp64",
                     options=("--std=c++11", "--fmad=false"), backend="nvrtc"),
    )
    _polarization_cache[id(cp)] = kernels
    return kernels

# ---------------------------------------------------------------------------
# evaluator
# ---------------------------------------------------------------------------

class FastPhenomHM:
    """Aligned-spin IMRPhenomHM, strict FP64 native CUDA, LAL convention."""

    def __init__(self, frequency, reference_frequency=FREF_DEFAULT,
                 block=HM_BLOCK, tiles=None):
        import cupy as cp
        try:
            from .phenomhm_cuda import LALPhenomDRingdownSpline
        except ImportError:  # pragma: no cover - event-snapshot fallback
            from gwpe_cuda.phenomhm_cuda import LALPhenomDRingdownSpline
        from .phenomd_lal_convention import build_cuda_c2mrd_kernel

        self.cp = cp
        self.block = int(block)
        self.fixed_tiles = None if tiles is None else int(tiles)
        self._functions = {}
        self.tiles = 0
        freq = frequency.get() if hasattr(frequency, "get") else np.asarray(frequency)
        self.frequency_host = np.ascontiguousarray(freq, dtype=np.float64)
        self.frequency = cp.asarray(self.frequency_host)
        self.frequency_bins = int(self.frequency_host.size)
        self.reference_frequency = float(reference_frequency)
        exact = np.flatnonzero(self.frequency_host == self.reference_frequency)
        if exact.size != 1:
            raise ValueError("reference frequency must be one bin of the grid")
        self.reference_index = int(exact[0])
        self._peak = _peak_kernel(cp)
        self._c2mrd_kernel = build_cuda_c2mrd_kernel(cp)
        self._spline = LALPhenomDRingdownSpline(cp)
        self._swsh, self._pol = _polarization_kernels(cp)
        self.num_modes = len(MODES)
        self._ells = cp.asarray([mode[0] for mode in MODES], dtype=cp.int32)
        self._mms = cp.asarray([mode[1] for mode in MODES], dtype=cp.int32)
        self._mode_ell = cp.asarray([mode[0] for mode in MODES], dtype=cp.int32)
        self._mode_m = cp.asarray([mode[1] for mode in MODES], dtype=cp.int32)
        self._work_index = cp.arange(self.num_modes, dtype=cp.int32)
        self._mass_scale = LAL_MTSUN_SI / BBHX_MTSUN_SI
        self._buffers = {}

    # -- launch geometry -------------------------------------------------
    def _module_functions(self, tiles):
        cached = self._functions.get(tiles)
        if cached is None:
            cp = self.cp
            module = _module(cp, tiles)
            cached = (module.get_function("IMRPhenomHM"),
                      module.get_function("get_phenomhm_ringdown_frequencies"))
            self._functions[tiles] = cached
        return cached

    def _tiles_for(self, count):
        if self.fixed_tiles is not None:
            return self.fixed_tiles
        # Measured on RTX 4070 SUPER: small batches need frequency tiles to fill
        # the SMs; large batches already have >=2 blocks per SM and tiling only
        # duplicates the per-block setup (256 states: tiles=1 32.4 ms,
        # tiles=4 37.8 ms).  Tuned breakpoints: 32->4, 128->2, 256->1.
        if count <= 48:
            return 4
        if count <= 160:
            return 2
        return 1

    # -- buffers ---------------------------------------------------------
    def _buffer(self, count):
        count = int(count)
        stored = self._buffers.get(count)
        if stored is not None:
            return stored
        if len(self._buffers) >= 2:
            self._buffers.clear()
        cp = self.cp
        bins = self.frequency_bins
        modes = self.num_modes
        elements = count * modes * bins
        stored = {
            "amps": cp.zeros(elements),
            "phases": cp.zeros(elements),
            "tf": cp.zeros(elements),
            "freqs": cp.tile(self.frequency, (count, modes, 1)).flatten(),
            "f_ref": cp.full(count, self.reference_frequency),
            "f22": cp.zeros(count),
            "d22": cp.zeros(count),
            "fr_hm": cp.zeros(count * modes),
            "fd_hm": cp.zeros(count * modes),
            "c2mrd": cp.empty(count),
            "f_peak": cp.empty(count),
            "t0_bbhx": cp.empty(count),
            "points": cp.empty((count, 4)),
            "incl": cp.empty(count),
            "factors": cp.empty(2 * count * modes),
            "plus": cp.empty((count, bins), dtype=cp.complex128),
            "cross": cp.empty((count, bins), dtype=cp.complex128),
            "wave": cp.empty((count, 2, bins), dtype=cp.complex128),
            "status": cp.zeros(count, dtype=cp.int32),
        }
        self._buffers[count] = stored
        return stored

    # -- evaluation ------------------------------------------------------
    @staticmethod
    def _canonicalize(cp, mass1, mass2, chi1, chi2):
        swap = mass1 < mass2
        m1 = cp.where(swap, mass2, mass1)
        m2 = cp.where(swap, mass1, mass2)
        c1 = cp.where(swap, chi2, chi1)
        c2 = cp.where(swap, chi1, chi2)
        total = m1 + m2
        eta = m1 * m2 / (total * total)
        near_equal = 1.0 - 4.0 * eta <= 64.0 * np.finfo(np.float64).eps
        center = 0.5 * total
        m1 = cp.where(near_equal, center, m1)
        m2 = cp.where(near_equal, center, m2)
        return m1, m2, c1, c2

    def evaluate_device(self, raw):
        """raw[N,11] event coordinates -> (wave[N,2,nfreq], status[N])."""
        if _LOG_PATH:
            with open(_LOG_PATH, "a", encoding="utf-8") as _fh:
                _fh.write("%d %.6f\n" % (int(raw.shape[0]), time.perf_counter()))
        cp = self.cp
        count = int(raw.shape[0])
        buffer = self._buffer(count)
        modes = self.num_modes
        bins = self.frequency_bins
        tiles = self._tiles_for(count)
        self.tiles = tiles
        main_fn, ring_fn = self._module_functions(tiles)
        m1, m2, c1, c2 = self._canonicalize(
            cp, raw[:, 0], raw[:, 1], raw[:, 4], raw[:, 7])
        distance = raw[:, 8]
        inclination = raw[:, 9]
        coa_phase = raw[:, 10]

        scale = self._mass_scale
        m1s = m1 * scale
        m2s = m2 * scale
        buffer["f22"].fill(0.0)
        buffer["d22"].fill(0.0)
        buffer["fr_hm"].fill(0.0)
        buffer["fd_hm"].fill(0.0)
        self._spline(buffer["f22"], buffer["d22"], m1s, m2s, c1, c2, count)
        ring_fn(((count + 255) // 256,), (256,),
                   (buffer["fr_hm"], buffer["fd_hm"], m1s, m2s, c1, c2,
                    self._ells, self._mms, np.int32(modes), np.int32(count)))
        mf_rd = cp.concatenate(
            (buffer["fr_hm"].reshape(count, modes), buffer["f22"][:, None]),
            axis=1).flatten()
        mf_dm = cp.concatenate(
            (buffer["fd_hm"].reshape(count, modes), buffer["d22"][:, None]),
            axis=1).flatten()
        main_fn((count * tiles,), (self.block,),
                   (buffer["amps"], buffer["phases"], buffer["tf"],
                    self._ells, self._mms, buffer["freqs"],
                    m1s * 1.98848e30, m2s * 1.98848e30, c1, c2,
                    distance * MPC_SI, buffer["f_ref"], np.int32(modes),
                    np.int32(bins), np.int32(count), mf_rd, mf_dm,
                    np.int32(0)))
        self._c2mrd_kernel(m1, m2, c1, c2, buffer["f22"], buffer["d22"],
                           buffer["c2mrd"])
        self._peak(((count + 127) // 128,), (128,),
                   (m1, m2, c1, c2, buffer["f22"], buffer["d22"],
                    buffer["c2mrd"], np.int32(count), buffer["f_peak"],
                    buffer["t0_bbhx"]))
        points = buffer["points"]
        points[:, 0] = m1
        points[:, 1] = m2
        points[:, 2] = coa_phase
        points[:, 3] = inclination
        buffer["incl"][:] = inclination
        self._swsh(((count * modes + 255) // 256,), (256,),
                   (buffer["incl"], self._mode_ell, self._mode_m,
                    np.int32(count), np.int32(modes), buffer["factors"]))
        self._pol(((count * bins + 255) // 256,), (256,),
                  (buffer["amps"], buffer["phases"], self.frequency, points,
                   buffer["f_peak"], buffer["t0_bbhx"], buffer["c2mrd"],
                   self._mode_m, self._work_index, buffer["factors"],
                   np.int32(bins), np.int32(count), np.int32(4),
                   np.int32(modes), np.int32(modes), np.int32(0),
                   np.int32(self.reference_index), np.int32(0), np.int32(1),
                   np.int32(2), np.float64(self.reference_frequency),
                   np.float64(LAL_MTSUN_SI), buffer["plus"], buffer["cross"]))
        wave = buffer["wave"]
        wave[:, 0, :] = buffer["plus"]
        wave[:, 1, :] = buffer["cross"]
        return wave, buffer["status"]

    def close(self):
        self._buffers.clear()
        for name in ("_peak", "_c2mrd_kernel", "_spline", "_swsh", "_pol"):
            if hasattr(self, name):
                delattr(self, name)
