"""FP64 BBHx-to-LAL adapter with state-only factors computed once per state.

The extra six doubles per state replace repeated orientation trigonometry at
every frequency. No cross-proposal cache or sampler lifecycle is involved.
"""
from __future__ import annotations

_SOURCE = r'''
struct Complex128 { double x; double y; };
extern "C" __global__ void phenomd_state_factors_fp64(
    const double* __restrict__ phase, const double* __restrict__ points,
    const int count, const int states, const int dimension,
    const int reference_index, const double mtsun,
    double* __restrict__ factors)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    const double* point = points + ((long long)state) * dimension;
    double source_s, source_c;
    sincos(2.0 * point[7], &source_s, &source_c);
    const double cosine = cos(point[8]);
    double* item = factors + ((long long)state) * 6;
    item[0] = source_s;
    item[1] = source_c;
    item[2] = cosine;
    item[3] = 0.5 * (1.0 + cosine * cosine);
    item[4] = (point[0] + point[1]) * mtsun;
    item[5] = phase[((long long)state) * count + reference_index];
}

extern "C" __global__ void phenomd_polarizations_fp64(
    const double* __restrict__ amplitude, const double* __restrict__ phase,
    const double* __restrict__ frequency, const double* __restrict__ factors,
    const double* __restrict__ c2mrd, const int count, const int states,
    const double reference_hz, const double normalization,
    Complex128* __restrict__ plus, Complex128* __restrict__ cross)
{
    const long long index = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= ((long long)states) * count) return;
    const int state = index / count;
    const int bin = index - ((long long)state) * count;
    const double* item = factors + ((long long)state) * 6;
    double adjusted = phase[index] - item[5];
    const double geometric = item[4] * (frequency[bin] - reference_hz);
    adjusted += c2mrd[state] * geometric;
    double s, c;
    sincos(-adjusted, &s, &c);
    const double amplitude_scale = normalization * amplitude[index];
    const double real0 = amplitude_scale * c;
    const double imag0 = amplitude_scale * s;
    const double real = real0 * item[1] - imag0 * item[0];
    const double imag = real0 * item[0] + imag0 * item[1];
    plus[index].x = item[3] * real;
    plus[index].y = item[3] * imag;
    cross[index].x = item[2] * imag;
    cross[index].y = -item[2] * real;
}
'''


class PhenomDPostprocessor:
    def __init__(self, cp):
        self.cp = cp
        self.kernel = cp.RawKernel(_SOURCE, "phenomd_polarizations_fp64",
                                   options=("--std=c++11",), backend="nvrtc")
        self.prepare_kernel = cp.RawKernel(_SOURCE, "phenomd_state_factors_fp64",
                                           options=("--std=c++11",), backend="nvrtc")

    def __call__(self, amplitude, phase, frequency, points, c2mrd, *,
                 reference_index, reference_hz, mtsun, normalization):
        import numpy as np
        cp = self.cp
        states, count = phase.shape
        plus = cp.empty((states, count), dtype=cp.complex128)
        cross = cp.empty_like(plus)
        if states and count:
            amplitude = cp.ascontiguousarray(amplitude, dtype=cp.float64)
            phase = cp.ascontiguousarray(phase, dtype=cp.float64)
            factors = cp.empty((states, 6), dtype=cp.float64)
            self.prepare_kernel(((states + 127) // 128,), (128,),
                                (phase, points, np.int32(count), np.int32(states),
                                 np.int32(points.shape[1]), np.int32(reference_index),
                                 np.float64(mtsun), factors))
            self.kernel(((states * count + 255) // 256,), (256,),
                        (amplitude, phase, frequency, factors, c2mrd,
                         np.int32(count), np.int32(states), np.float64(reference_hz),
                         np.float64(normalization), plus, cross))
        return plus, cross
