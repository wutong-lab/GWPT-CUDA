"""Strict-FP64 native CUDA building blocks for W05 IMRPhenomPv2.

The first accepted W05 sub-gate is the source-frame map used by LALSuite's
public IMRPhenomPv2 entry point.  It maps masses, both complete spin vectors,
orbital phase and source inclination to the seven internal PhenomPv2
coordinates.  The implementation is deliberately independent of LAL,
JAX and ripple at runtime and keeps both input and output on the CUDA device.

The complete waveform backend is not declared ready by this module alone.
The source-frame map is followed here by the generalized-final-spin QNM,
aligned IMRPhenomD base and NNLO Euler/Wigner workspaces.  A fused twist-up
workspace evaluates the spin-weighted harmonics, Wigner rotation and source
polarizations without retaining four frequency-sized angle grids.  The
complete workspace additionally restores LAL's phase/time origin without a
second frequency-sized phase grid.  Registration as the public full-waveform
backend remains a separate W05 stage.
"""

from __future__ import annotations

import numpy as np


PHENOMPV2_SOURCE_PARAMETER_ORDER = (
    "mass1",
    "mass2",
    "spin1x",
    "spin1y",
    "spin1z",
    "spin2x",
    "spin2y",
    "spin2z",
    "coa_phase",
    "inclination",
)

PHENOMPV2_INTERNAL_PARAMETER_ORDER = (
    "chi1_l",
    "chi2_l",
    "chip",
    "theta_jn",
    "alpha0",
    "phi_aligned",
    "zeta_polarization",
)


_SOURCE_FRAME_MAP_CUDA = r'''
/*
 * Equation-for-equation FP64 port of
 * XLALSimIMRPhenomPCalculateModelParametersFromSourceFrame for Pv2.
 * The public input masses are in solar masses rather than SI; their common
 * conversion cancels everywhere except M seconds in v_ref.
 */

__device__ __forceinline__ double clamp_unit(const double value)
{
    return fmax(-1.0, fmin(1.0, value));
}

__device__ __forceinline__ double atan2_tol(
    const double y, const double x)
{
    return (fabs(y) < 1.0e-15 && fabs(x) < 1.0e-15)
        ? 0.0 : atan2(y, x);
}

__device__ __forceinline__ void rotate_z(
    const double angle, double* x, double* y)
{
    const double cosine = cos(angle);
    const double sine = sin(angle);
    const double old_x = *x;
    const double old_y = *y;
    *x = old_x * cosine - old_y * sine;
    *y = old_x * sine + old_y * cosine;
}

__device__ __forceinline__ void rotate_y(
    const double angle, double* x, double* z)
{
    const double cosine = cos(angle);
    const double sine = sin(angle);
    const double old_x = *x;
    const double old_z = *z;
    *x = old_x * cosine + old_z * sine;
    *z = -old_x * sine + old_z * cosine;
}

__device__ __forceinline__ double l2pnr(
    const double velocity, const double eta)
{
    const double eta2 = eta * eta;
    const double x = velocity * velocity;
    const double x2 = x * x;
    return eta * (
        1.0 + (1.5 + eta / 6.0) * x
        + (3.375 - 19.0 * eta / 8.0 - eta2 / 24.0) * x2) / sqrt(x);
}

extern "C" __global__ void phenompv2_source_frame_map_fp64(
    const double* __restrict__ source,
    const int states,
    const double reference_hz,
    const double mtsun,
    double* __restrict__ mapped,
    int* __restrict__ status)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    const double* point = source + ((long long)state) * 10;
    double* result = mapped + ((long long)state) * 7;

    const double m1 = point[0];
    const double m2 = point[1];
    const double s1x = point[2];
    const double s1y = point[3];
    const double s1z = point[4];
    const double s2x = point[5];
    const double s2y = point[6];
    const double s2z = point[7];
    const double phi_ref = point[8];
    const double inclination = point[9];
    const double norm1 = s1x*s1x + s1y*s1y + s1z*s1z;
    const double norm2 = s2x*s2x + s2y*s2y + s2z*s2z;

    bool finite = isfinite(reference_hz);
    for (int coordinate = 0; coordinate < 10; ++coordinate)
        finite = finite && isfinite(point[coordinate]);
    const bool valid = finite && reference_hz > 0.0 && m1 > 0.0 && m2 > 0.0
        && norm1 <= 1.0 && norm2 <= 1.0
        && inclination >= 0.0
        && inclination <= 3.141592653589793238462643383279502884;
    if (!valid) {
        status[state] = finite ? 1 : 3;
        for (int coordinate = 0; coordinate < 7; ++coordinate)
            result[coordinate] = nan("");
        return;
    }

    const double total = m1 + m2;
    const double m1_sq = m1 * m1;
    const double m2_sq = m2 * m2;
    const double eta = m1 * m2 / (total * total);
    const double s1_perp = m1_sq * hypot(s1x, s1y);
    const double s2_perp = m2_sq * hypot(s2x, s2y);
    const double a1 = 2.0 + 1.5 * m2 / m1;
    const double a2 = 2.0 + 1.5 * m1 / m2;
    const double numerator = fmax(a1 * s1_perp, a2 * s2_perp);
    const double denominator = m2 > m1 ? a2 * m2_sq : a1 * m1_sq;
    const double chip = numerator / denominator;

    const double velocity = cbrt(
        3.141592653589793238462643383279502884
        * total * mtsun * reference_hz);
    const double l0 = total * total * l2pnr(velocity, eta);
    const double jx = m1_sq * s1x + m2_sq * s2x;
    const double jy = m1_sq * s1y + m2_sq * s2y;
    const double jz = l0 + m1_sq * s1z + m2_sq * s2z;
    const double jnorm = sqrt(jx*jx + jy*jy + jz*jz);
    const double theta_j_source = jnorm < 1.0e-10
        ? 0.0 : acos(clamp_unit(jz / jnorm));
    const double phi_j_source =
        (fabs(jx) < 1.0e-15 && fabs(jy) < 1.0e-15)
        ? 0.5 * 3.141592653589793238462643383279502884 - phi_ref
        : atan2(jy, jx);

    const double sin_inclination = sin(inclination);
    double nx = sin_inclination * cos(
        0.5 * 3.141592653589793238462643383279502884 - phi_ref);
    double ny = sin_inclination * sin(
        0.5 * 3.141592653589793238462643383279502884 - phi_ref);
    double nz = cos(inclination);
    double tmp_x = nx;
    double tmp_y = ny;
    double tmp_z = nz;
    rotate_z(-phi_j_source, &tmp_x, &tmp_y);
    rotate_y(-theta_j_source, &tmp_x, &tmp_z);
    const double kappa = -atan2_tol(tmp_y, tmp_x);

    tmp_x = 0.0;
    tmp_y = 0.0;
    tmp_z = 1.0;
    rotate_z(-phi_j_source, &tmp_x, &tmp_y);
    rotate_y(-theta_j_source, &tmp_x, &tmp_z);
    rotate_z(kappa, &tmp_x, &tmp_y);
    const double alpha0 =
        (fabs(tmp_x) < 1.0e-15 && fabs(tmp_y) < 1.0e-15)
        ? 3.141592653589793238462643383279502884
        : atan2(tmp_y, tmp_x);

    tmp_x = nx;
    tmp_y = ny;
    tmp_z = nz;
    rotate_z(-phi_j_source, &tmp_x, &tmp_y);
    rotate_y(-theta_j_source, &tmp_x, &tmp_z);
    rotate_z(kappa, &tmp_x, &tmp_y);
    const double nx_j = tmp_x;
    const double nz_j = tmp_z;
    const double theta_jn = acos(clamp_unit(nz_j));

    double xx = -cos(inclination) * sin(phi_ref);
    double xy = -cos(inclination) * cos(phi_ref);
    double xz = sin_inclination;
    rotate_z(-phi_j_source, &xx, &xy);
    rotate_y(-theta_j_source, &xx, &xz);
    rotate_z(kappa, &xx, &xy);
    const double x_dot_p = -xy;
    const double x_dot_q = xx * nz_j - xz * nx_j;
    const double zeta = atan2(x_dot_q, x_dot_p);

    result[0] = s1z;
    result[1] = s2z;
    result[2] = chip;
    result[3] = theta_jn;
    result[4] = alpha0;
    result[5] = -phi_j_source;
    result[6] = zeta;
    status[state] = 0;
}
'''


_PV2_RINGDOWN_CUDA = r'''
extern "C" __global__ void phenompv2_ringdown_fp64(
    const double* __restrict__ mass1,
    const double* __restrict__ mass2,
    const double* __restrict__ chi1_l,
    const double* __restrict__ chi2_l,
    const double* __restrict__ chip,
    const int states,
    double* __restrict__ final_spin_raw,
    double* __restrict__ final_spin_used,
    double* __restrict__ final_mass,
    double* __restrict__ fringdown,
    double* __restrict__ fdamp,
    int* __restrict__ status)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    double larger = mass1[state];
    double smaller = mass2[state];
    double spin_larger = chi1_l[state];
    double spin_smaller = chi2_l[state];
    const double in_plane = chip[state];
    const bool finite = isfinite(larger) && isfinite(smaller)
        && isfinite(spin_larger) && isfinite(spin_smaller)
        && isfinite(in_plane);
    if (!(larger >= smaller)) {
        const double mass_swap = larger;
        const double spin_swap = spin_larger;
        larger = smaller;
        smaller = mass_swap;
        spin_larger = spin_smaller;
        spin_smaller = spin_swap;
    }
    const bool positive_mass = larger > 0.0 && smaller > 0.0;
    const double ratio = positive_mass ? larger / smaller : 0.0;
    const bool valid = finite && positive_mass && ratio <= 18.0
        && fabs(spin_larger) <= 0.99 && fabs(spin_smaller) <= 0.99
        && in_plane >= 0.0 && in_plane <= 0.99;
    if (!valid) {
        status[state] = finite ? 1 : 3;
        final_spin_raw[state] = nan("");
        final_spin_used[state] = nan("");
        final_mass[state] = nan("");
        fringdown[state] = nan("");
        fdamp[state] = nan("");
        return;
    }

    const double total = __dadd_rn(larger, smaller);
    const double eta = __ddiv_rn(
        __dmul_rn(larger, smaller), __dmul_rn(total, total));
    const double eta2 = __dmul_rn(eta, eta);
    const double eta3 = __dmul_rn(eta2, eta);
    const double eta4 = __dmul_rn(eta3, eta);
    const double delta = sqrt(fmax(0.0, __dsub_rn(1.0, __dmul_rn(4.0, eta))));
    const double x_larger = __dmul_rn(0.5, __dadd_rn(1.0, delta));
    const double x_smaller = __dmul_rn(0.5, __dsub_rn(1.0, delta));
    const double x_larger2 = __dmul_rn(x_larger, x_larger);
    const double x_smaller2 = __dmul_rn(x_smaller, x_smaller);
    const double aligned_argument = __dadd_rn(
        __dmul_rn(x_larger2, spin_larger),
        __dmul_rn(x_smaller2, spin_smaller));
    const double aligned2 = __dmul_rn(aligned_argument, aligned_argument);
    const double aligned3 = __dmul_rn(aligned2, aligned_argument);
    double final_spin_bracket = __dsub_rn(
        __dsub_rn(__ddiv_rn(1.0, eta), 0.0850917821418767),
        __dmul_rn(5.837029316602263, eta));
    final_spin_bracket = __dadd_rn(
        final_spin_bracket,
        __dmul_rn(
            __dsub_rn(0.1014665242971878, __dmul_rn(2.0967746996832157, eta)),
            aligned_argument));
    final_spin_bracket = __dadd_rn(
        final_spin_bracket,
        __dmul_rn(
            __dadd_rn(-1.3546806617824356, __dmul_rn(4.108962025369336, eta)),
            aligned2));
    final_spin_bracket = __dadd_rn(
        final_spin_bracket,
        __dmul_rn(
            __dadd_rn(-0.8676969352555539, __dmul_rn(2.064046835273906, eta)),
            aligned3));
    double final_spin_series = __dsub_rn(
        3.4641016151377544, __dmul_rn(4.399247300629289, eta));
    final_spin_series = __dadd_rn(
        final_spin_series, __dmul_rn(9.397292189321194, eta2));
    final_spin_series = __dsub_rn(
        final_spin_series, __dmul_rn(13.180949901606242, eta3));
    final_spin_series = __dadd_rn(
        final_spin_series, __dmul_rn(aligned_argument, final_spin_bracket));
    const double af_parallel = __dmul_rn(eta, final_spin_series);
    /* The public PhenomPv2 helper uses the original larger-body mass
     * fraction here, not the eta-reconstructed PhenomD fraction.  The two
     * differ measurably near equal mass because the latter loses digits. */
    const double q_factor = __ddiv_rn(larger, total);
    const double perpendicular = __dmul_rn(
        __dmul_rn(in_plane, q_factor), q_factor);
    const double raw_spin = __dmul_rn(
        copysign(1.0, af_parallel),
        sqrt(__dadd_rn(
            __dmul_rn(perpendicular, perpendicular),
            __dmul_rn(af_parallel, af_parallel))));
    const double used_spin = fabs(raw_spin) > 1.0
        ? copysign(1.0, raw_spin) : raw_spin;

    const double mass_spin_argument = aligned_argument /
        (x_larger2 + x_smaller2);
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
    const double remnant_mass = 1.0 - radiated;

    /* LALSimRingdownCW.c, SimRingdownCW_KAPPA and the (2,2,0) branch of
     * SimRingdownCW_CW07102016.  Evaluating the fixed fit directly avoids
     * resident spline tables and preserves the exact extremal-spin limit. */
    const double kappa = sqrt(log(2.0 - used_spin) / log(3.0));
    const double kappa2 = kappa * kappa;
    const double kappa3 = kappa2 * kappa;
    const double kappa4 = kappa3 * kappa;
    const double ring_omega = 1.0 + kappa * (
        1.557847 * cos(2.903124)
        + 1.95097051 * cos(5.920970) * kappa
        + 2.09971716 * cos(2.760585) * kappa2
        + 1.41094660 * cos(5.914340) * kappa3
        + 0.41063923 * cos(2.795235) * kappa4);
    const double damp_omega = kappa * (
        1.557847 * sin(2.903124)
        + 1.95097051 * sin(5.920970) * kappa
        + 2.09971716 * sin(2.760585) * kappa2
        + 1.41094660 * sin(5.914340) * kappa3
        + 0.41063923 * sin(2.795235) * kappa4);
    const double inv_two_pi =
        0.159154943091895335768883763372514362;

    final_spin_raw[state] = raw_spin;
    final_spin_used[state] = used_spin;
    final_mass[state] = remnant_mass;
    fringdown[state] = inv_two_pi * ring_omega / remnant_mass;
    fdamp[state] = inv_two_pi * damp_omega / remnant_mass;
    status[state] = 0;
}
'''


_PV2_QNM_SPLINE_CUDA = r'''
extern "C" __global__ void phenompv2_qnm_spline_fp64(
    const double* __restrict__ final_spin,
    const double* __restrict__ final_mass,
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
    const int states,
    double* __restrict__ fringdown,
    double* __restrict__ fdamp)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states || !isfinite(final_spin[state])) return;
    int lower = 0;
    int upper = grid_length - 1;
    const double spin = final_spin[state];
    if (spin <= spin_grid[0]) lower = 0;
    else if (spin >= spin_grid[upper]) lower = upper - 1;
    else {
        while (upper - lower > 1) {
            const int middle = lower + (upper - lower) / 2;
            if (spin < spin_grid[middle]) upper = middle;
            else lower = middle;
        }
    }
    const double offset = spin - spin_grid[lower];
    const double offset2 = offset * offset;
    const double offset3 = offset2 * offset;
    const double ring = y_ring[lower] + c1_ring[lower] * offset
        + c2_ring[lower] * offset2 + c3_ring[lower] * offset3;
    const double damp = y_damp[lower] + c1_damp[lower] * offset
        + c2_damp[lower] * offset2 + c3_damp[lower] * offset3;
    fringdown[state] = ring / final_mass[state];
    fdamp[state] = damp / final_mass[state];
}
'''


_PV2_EULER_CUDA = r'''
__device__ __forceinline__ double pv2_l2pnr(
    const double velocity, const double eta)
{
    const double eta2 = eta * eta;
    const double x = velocity * velocity;
    const double x2 = x * x;
    return eta * (
        1.0 + (1.5 + eta / 6.0) * x
        + (3.375 - 19.0 * eta / 8.0 - eta2 / 24.0) * x2) / sqrt(x);
}

extern "C" __global__ void phenompv2_euler_coefficients_fp64(
    const double* __restrict__ mass1,
    const double* __restrict__ mass2,
    const double* __restrict__ chi1_l,
    const double* __restrict__ chi2_l,
    const double* __restrict__ chip,
    const double* __restrict__ alpha0,
    const int states,
    const double reference_hz,
    const double mtsun,
    double* __restrict__ coefficients,
    int* __restrict__ status)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    if (state >= states) return;
    double larger = mass1[state];
    double smaller = mass2[state];
    double spin_larger = chi1_l[state];
    double spin_smaller = chi2_l[state];
    const double in_plane = chip[state];
    const bool finite = isfinite(larger) && isfinite(smaller)
        && isfinite(spin_larger) && isfinite(spin_smaller)
        && isfinite(in_plane) && isfinite(alpha0[state])
        && isfinite(reference_hz);
    if (!(larger > smaller)) {
        const double mass_swap = larger;
        const double spin_swap = spin_larger;
        larger = smaller;
        smaller = mass_swap;
        spin_larger = spin_smaller;
        spin_smaller = spin_swap;
    }
    const bool positive_mass = larger > 0.0 && smaller > 0.0;
    const double q = positive_mass ? larger / smaller : 0.0;
    const bool valid = finite && positive_mass && q <= 18.0
        && fabs(spin_larger) <= 0.99 && fabs(spin_smaller) <= 0.99
        && in_plane >= 0.0 && in_plane <= 0.99 && reference_hz > 0.0;
    double* result = coefficients + ((long long)state) * 15;
    if (!valid) {
        status[state] = finite ? 1 : 3;
        for (int index = 0; index < 15; ++index) result[index] = nan("");
        return;
    }

    const double small_fraction = 1.0 / (1.0 + q);
    const double large_fraction = q / (1.0 + q);
    const double dm = small_fraction - large_fraction;
    const double eta = small_fraction * large_fraction;
    const double eta2 = eta * eta;
    const double eta3 = eta2 * eta;
    const double eta4 = eta3 * eta;
    const double chi_eff = small_fraction * spin_smaller
        + large_fraction * spin_larger;
    const double chil = (1.0 + q) * chi_eff / q;
    const double chil2 = chil * chil;
    const double chip2 = in_plane * in_plane;
    const double chip4 = chip2 * chip2;
    const double dm2 = dm * dm;
    const double dm3 = dm2 * dm;
    const double m2_2 = large_fraction * large_fraction;
    const double m2_3 = m2_2 * large_fraction;
    const double m2_4 = m2_3 * large_fraction;
    const double m2_5 = m2_4 * large_fraction;
    const double m2_6 = m2_5 * large_fraction;
    const double m2_7 = m2_6 * large_fraction;
    const double m2_8 = m2_7 * large_fraction;
    const double pi = 3.141592653589793238462643383279502884;

    result[0] = -0.18229166666666666 - 5.0 * dm / (64.0 * large_fraction);
    result[1] = -15.0 * dm * large_fraction * chil / (128.0 * eta)
        - 35.0 * m2_2 * chil / (128.0 * eta);
    result[2] = -1.7952473958333333
        - 4555.0 * dm / (7168.0 * large_fraction)
        - 15.0 * chip2 * dm * m2_3 / (128.0 * eta2)
        - 35.0 * chip2 * m2_4 / (128.0 * eta2)
        - 515.0 * eta / 384.0
        - 15.0 * dm2 * eta / (256.0 * m2_2)
        - 175.0 * dm * eta / (256.0 * large_fraction);
    result[3] = -35.0 * pi / 48.0
        - 5.0 * dm * pi / (16.0 * large_fraction)
        + 5.0 * dm2 * chil / 16.0
        + 5.0 * dm * large_fraction * chil / 3.0
        + 2545.0 * m2_2 * chil / 1152.0
        - 5.0 * chip2 * dm * m2_5 * chil / (128.0 * eta3)
        - 35.0 * chip2 * m2_6 * chil / (384.0 * eta3)
        + 2035.0 * dm * large_fraction * chil / (21504.0 * eta)
        + 2995.0 * m2_2 * chil / (9216.0 * eta);
    result[4] = 4.318908476114694
        + 27895885.0 * dm / (2.1676032e7 * large_fraction)
        - 15.0 * chip4 * dm * m2_7 / (512.0 * eta4)
        - 35.0 * chip4 * m2_8 / (512.0 * eta4)
        - 485.0 * chip2 * dm * m2_3 / (14336.0 * eta2)
        + 475.0 * chip2 * m2_4 / (6144.0 * eta2)
        + 15.0 * chip2 * dm2 * m2_2 / (256.0 * eta)
        + 145.0 * chip2 * dm * m2_3 / (512.0 * eta)
        + 575.0 * chip2 * m2_4 / (1536.0 * eta)
        + 39695.0 * eta / 86016.0
        + 1615.0 * dm2 * eta / (28672.0 * m2_2)
        - 265.0 * dm * eta / (14336.0 * large_fraction)
        + 955.0 * eta2 / 576.0
        + 15.0 * dm3 * eta2 / (1024.0 * m2_3)
        + 35.0 * dm2 * eta2 / (256.0 * m2_2)
        + 2725.0 * dm * eta2 / (3072.0 * large_fraction)
        - 15.0 * dm * large_fraction * pi * chil / (16.0 * eta)
        - 35.0 * m2_2 * pi * chil / (16.0 * eta)
        + 15.0 * chip2 * dm * m2_7 * chil2 / (128.0 * eta4)
        + 35.0 * chip2 * m2_8 * chil2 / (128.0 * eta4)
        + 375.0 * dm2 * m2_2 * chil2 / (256.0 * eta)
        + 1815.0 * dm * m2_3 * chil2 / (256.0 * eta)
        + 1645.0 * m2_4 * chil2 / (192.0 * eta);

    result[5] = result[0];
    result[6] = result[1];
    result[7] = -1.7952473958333333
        - 4555.0 * dm / (7168.0 * large_fraction)
        - 515.0 * eta / 384.0
        - 15.0 * dm2 * eta / (256.0 * m2_2)
        - 175.0 * dm * eta / (256.0 * large_fraction);
    result[8] = -35.0 * pi / 48.0
        - 5.0 * dm * pi / (16.0 * large_fraction)
        + 5.0 * dm2 * chil / 16.0
        + 5.0 * dm * large_fraction * chil / 3.0
        + 2545.0 * m2_2 * chil / 1152.0
        + 2035.0 * dm * large_fraction * chil / (21504.0 * eta)
        + 2995.0 * m2_2 * chil / (9216.0 * eta);
    result[9] = 4.318908476114694
        + 27895885.0 * dm / (2.1676032e7 * large_fraction)
        + 39695.0 * eta / 86016.0
        + 1615.0 * dm2 * eta / (28672.0 * m2_2)
        - 265.0 * dm * eta / (14336.0 * large_fraction)
        + 955.0 * eta2 / 576.0
        + 15.0 * dm3 * eta2 / (1024.0 * m2_3)
        + 35.0 * dm2 * eta2 / (256.0 * m2_2)
        + 2725.0 * dm * eta2 / (3072.0 * large_fraction)
        - 15.0 * dm * large_fraction * pi * chil / (16.0 * eta)
        - 35.0 * m2_2 * pi * chil / (16.0 * eta)
        + 375.0 * dm2 * m2_2 * chil2 / (256.0 * eta)
        + 1815.0 * dm * m2_3 * chil2 / (256.0 * eta)
        + 1645.0 * m2_4 * chil2 / (192.0 * eta);
    /* PhenomPCore passes the symmetric mass ratio formed directly from the
     * physical masses to the per-frequency Wigner calculation.  The NNLO
     * coefficient setup above instead forms eta from unit-mass fractions.
     * Preserve both roundings; they differ by one ulp for q=18. */
    const double total_mass_physical = larger + smaller;
    // Positive masses imply eta <= 1/4. The rounded product and sum can
    // exceed it by one ulp, which would make the Wigner square root NaN.
    const double eta_wigner = fmin(0.25, larger * smaller
        / (total_mass_physical * total_mass_physical));
    result[10] = eta_wigner;
    /* LAL's per-frequency twist-up deliberately reconstructs q from eta,
     * rather than reusing the source-frame q used for the NNLO coefficients.
     * The distinction is normally a few ulps, but matters near destructive
     * polarization cancellation at the q=18 calibration boundary. */
    const double q_wigner = (
        1.0 + sqrt(1.0 - 4.0 * eta_wigner) - 2.0 * eta_wigner)
        / (2.0 * eta_wigner);
    const double wigner_small = 1.0 / (1.0 + q_wigner);
    const double wigner_large = q_wigner / (1.0 + q_wigner);
    const double wigner_large2 = wigner_large * wigner_large;
    result[11] = spin_smaller * wigner_small * wigner_small
        + spin_larger * wigner_large * wigner_large;
    result[12] = in_plane * wigner_large2;
    const double mass_seconds = (larger + smaller) * mtsun;
    const double omega_ref = (pi * mass_seconds) * reference_hz;
    const double omega_ref_cbrt = cbrt(omega_ref);
    const double omega_ref_cbrt2 = omega_ref_cbrt * omega_ref_cbrt;
    const double logomega_ref = log(omega_ref);
    result[13] = result[0] / omega_ref
        + result[1] / omega_ref_cbrt2
        + result[2] / omega_ref_cbrt
        + result[3] * logomega_ref
        + result[4] * omega_ref_cbrt;
    result[14] = result[5] / omega_ref
        + result[6] / omega_ref_cbrt2
        + result[7] / omega_ref_cbrt
        + result[8] * logomega_ref
        + result[9] * omega_ref_cbrt;
    status[state] = 0;
}

extern "C" __global__ void phenompv2_euler_angles_fp64(
    const double* __restrict__ frequency_hz,
    const int bins,
    const double* __restrict__ total_mass,
    const double* __restrict__ alpha0,
    const int states,
    const double mtsun,
    const double* __restrict__ coefficients,
    double* __restrict__ output)
{
    const long long sample = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    const long long count = ((long long)states) * bins;
    if (sample >= count) return;
    const int state = (int)(sample / bins);
    const int bin = (int)(sample - ((long long)state) * bins);
    const double* coeff = coefficients + ((long long)state) * 15;
    const double mf = (frequency_hz[bin] * mtsun) * total_mass[state];
    const double omega = 3.141592653589793238462643383279502884 * mf;
    const double omega_cbrt = cbrt(omega);
    const double omega_cbrt2 = omega_cbrt * omega_cbrt;
    const double logomega = log(omega);
    const double alpha = coeff[0] / omega
        + coeff[1] / omega_cbrt2
        + coeff[2] / omega_cbrt
        + coeff[3] * logomega
        + coeff[4] * omega_cbrt
        - coeff[13] + alpha0[state];
    const double epsilon = coeff[5] / omega
        + coeff[6] / omega_cbrt2
        + coeff[7] / omega_cbrt
        + coeff[8] * logomega
        + coeff[9] * omega_cbrt
        - coeff[14];
    const double orbital_l = pv2_l2pnr(omega_cbrt, coeff[10]);
    const double ratio = coeff[12] / (orbital_l + coeff[11]);
    const double cos_beta = 1.0 / sqrt(1.0 + ratio * ratio);
    output[sample] = alpha;
    output[count + sample] = epsilon;
    output[2 * count + sample] = sqrt(0.5 * (1.0 + cos_beta));
    output[3 * count + sample] = sqrt(0.5 * (1.0 - cos_beta));
}
'''


_PV2_TWIST_UP_CUDA = r'''
struct pv2_complex128 {
    double real;
    double imag;
};

__device__ __forceinline__ pv2_complex128 pv2_add(
    const pv2_complex128 left, const pv2_complex128 right)
{
    pv2_complex128 result = {
        left.real + right.real, left.imag + right.imag};
    return result;
}

__device__ __forceinline__ pv2_complex128 pv2_subtract(
    const pv2_complex128 left, const pv2_complex128 right)
{
    pv2_complex128 result = {
        left.real - right.real, left.imag - right.imag};
    return result;
}

__device__ __forceinline__ pv2_complex128 pv2_scale(
    const pv2_complex128 value, const double scale)
{
    pv2_complex128 result = {value.real * scale, value.imag * scale};
    return result;
}

__device__ __forceinline__ pv2_complex128 pv2_multiply(
    const pv2_complex128 left, const pv2_complex128 right)
{
    pv2_complex128 result = {
        left.real * right.real - left.imag * right.imag,
        left.real * right.imag + left.imag * right.real};
    return result;
}

__device__ __forceinline__ double pv2_twist_l2pnr(
    const double velocity, const double eta)
{
    const double eta2 = eta * eta;
    const double x = velocity * velocity;
    const double x2 = x * x;
    return eta * (
        1.0 + (1.5 + eta / 6.0) * x
        + (3.375 - 19.0 * eta / 8.0 - eta2 / 24.0) * x2) / sqrt(x);
}

extern "C" __global__ void phenompv2_twist_up_polarizations_fp64(
    const double* __restrict__ frequency_hz,
    const int bins,
    const double* __restrict__ total_mass,
    const double* __restrict__ mapped,
    const int states,
    const double mtsun,
    const double* __restrict__ coefficients,
    const double* __restrict__ amplitude,
    const double* __restrict__ phase,
    const double* __restrict__ raw_phase_anchor,
    const double* __restrict__ f_peak,
    const double* __restrict__ t0_bbhx,
    const double* __restrict__ peak_time_correction,
    const int apply_full_convention,
    pv2_complex128* __restrict__ plus,
    pv2_complex128* __restrict__ cross)
{
    const long long sample = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    const long long count = ((long long)states) * bins;
    if (sample >= count) return;
    const int state = (int)(sample / bins);
    const int bin = (int)(sample - ((long long)state) * bins);
    const double* coeff = coefficients + ((long long)state) * 15;
    const double* internal = mapped + ((long long)state) * 7;
    const double mf = (frequency_hz[bin] * mtsun) * total_mass[state];
    const double omega = 3.141592653589793238462643383279502884
        * mf;
    const double omega_cbrt = cbrt(omega);
    const double omega_cbrt2 = omega_cbrt * omega_cbrt;
    const double logomega = log(omega);
    const double alpha_offset = coeff[13] - internal[4];
    const double alpha = (coeff[0] / omega
        + coeff[1] / omega_cbrt2
        + coeff[2] / omega_cbrt
        + coeff[3] * logomega
        + coeff[4] * omega_cbrt) - alpha_offset;
    const double epsilon = (coeff[5] / omega
        + coeff[6] / omega_cbrt2
        + coeff[7] / omega_cbrt
        + coeff[8] * logomega
        + coeff[9] * omega_cbrt) - coeff[14];
    const double orbital_l = pv2_twist_l2pnr(omega_cbrt, coeff[10]);
    const double ratio = coeff[12] / (orbital_l + coeff[11]);
    const double cos_beta = 1.0 / sqrt(1.0 + ratio * ratio);
    const double c = sqrt((1.0 + cos_beta) / 2.0);
    const double s = sqrt((1.0 - cos_beta) / 2.0);
    const double c2 = c * c;
    const double c3 = c2 * c;
    const double c4 = c3 * c;
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double s4 = s3 * s;
    const double d2[5] = {
        s4,
        2.0 * c * s3,
        2.44948974278317788 * s2 * c2,
        2.0 * c3 * s,
        c4};
    const double dm2[5] = {
        d2[4], -d2[3], d2[2], -d2[1], d2[0]};

    /* LAL's -2 spin-weighted l=2 harmonics at azimuth zero. */
    const double cosine_theta = cos(internal[3]);
    const double sine_theta = sin(internal[3]);
    const double one_minus_cosine = 1.0 - cosine_theta;
    const double one_plus_cosine = 1.0 + cosine_theta;
    const double harmonics[5] = {
        0.15769578262626002 * one_minus_cosine * one_minus_cosine,
        0.31539156525252005 * sine_theta * one_minus_cosine,
        0.38627420202318958 * sine_theta * sine_theta,
        0.31539156525252005 * sine_theta * one_plus_cosine,
        0.15769578262626002 * one_plus_cosine * one_plus_cosine};

    pv2_complex128 plus_sum = {0.0, 0.0};
    pv2_complex128 cross_sum = {0.0, 0.0};
    /* Match LAL's numerically significant construction: reduce alpha once,
     * obtain +/-2 harmonics by complex multiplication, and obtain the
     * negative-frequency phasor through complex division.  Evaluating
     * cos(m*alpha) independently is mathematically equivalent but loses
     * observable accuracy for large-alpha, nearly cancelling polarizations. */
    const pv2_complex128 exp_i_alpha = {cos(alpha), sin(alpha)};
    const double exp_i_alpha_norm = exp_i_alpha.real * exp_i_alpha.real
        + exp_i_alpha.imag * exp_i_alpha.imag;
    const pv2_complex128 exp_minus_i_alpha = {
        exp_i_alpha.real / exp_i_alpha_norm,
        -exp_i_alpha.imag / exp_i_alpha_norm};
    const pv2_complex128 exp_i_2alpha = pv2_multiply(
        exp_i_alpha, exp_i_alpha);
    const pv2_complex128 exp_minus_i_2alpha = pv2_multiply(
        exp_minus_i_alpha, exp_minus_i_alpha);
    const pv2_complex128 exp_im_alpha[5] = {
        exp_minus_i_2alpha,
        exp_minus_i_alpha,
        {1.0, 0.0},
        exp_i_alpha,
        exp_i_2alpha};
    for (int index = 0; index < 5; ++index) {
        const int m = index - 2;
        const pv2_complex128 t2m = pv2_scale(
            pv2_scale(exp_im_alpha[2 - m], dm2[index]),
            harmonics[index]);
        const pv2_complex128 tm2m = pv2_scale(
            pv2_scale(exp_im_alpha[2 + m], d2[index]),
            harmonics[index]);
        plus_sum = pv2_add(plus_sum, pv2_add(t2m, tm2m));
        const pv2_complex128 difference = pv2_subtract(t2m, tm2m);
        const pv2_complex128 i_difference = {
            -difference.imag, difference.real};
        cross_sum = pv2_add(cross_sum, i_difference);
    }

    /* BBHx returns the zero-reference-orbital-phase PhenomD phase.  LAL's
     * PhenomP core first applies phPhenom -= 2*phi_aligned, then constructs
     * hPhenom = amplitude*exp(-i*phPhenom). */
    double aligned_phase = phase[sample];
    if (apply_full_convention) {
        /* Reverse BBHx's final phase_term1 + phase_term2 construction in
         * reverse dependency order, then follow LAL's explicit
         * phPhenom -= 2*phic statement.  Reassociating these additions is
         * observably inaccurate for nearly cancelling q=18 polarizations. */
        aligned_phase += t0_bbhx[state] * (mf - f_peak[state]);
        aligned_phase += raw_phase_anchor[state];
    }
    aligned_phase -= 2.0 * internal[5];
    const pv2_complex128 h_phenom = {
        amplitude[sample] * cos(aligned_phase),
        -amplitude[sample] * sin(aligned_phase)};
    const pv2_complex128 epsilon_phase = {
        cos(2.0 * epsilon), -sin(2.0 * epsilon)};
    const pv2_complex128 prefactor = pv2_scale(
        pv2_multiply(epsilon_phase, h_phenom), 0.5);
    const pv2_complex128 core_plus = pv2_multiply(prefactor, plus_sum);
    const pv2_complex128 core_cross = pv2_multiply(prefactor, cross_sum);

    /* Public source-frame polarization-basis rotation from LALSimInspiral. */
    const double two_zeta = 2.0 * internal[6];
    const double cosine_zeta = cos(two_zeta);
    const double sine_zeta = sin(two_zeta);
    pv2_complex128 source_plus = pv2_add(
        pv2_scale(core_plus, cosine_zeta),
        pv2_scale(core_cross, sine_zeta));
    pv2_complex128 source_cross = pv2_subtract(
        pv2_scale(core_cross, cosine_zeta),
        pv2_scale(core_plus, sine_zeta));
    if (apply_full_convention) {
        /* IMRPhenomPv2 is based on IMRPhenomD, whose public LAL cutoff is
         * f_CUT=0.2.  The 0.3 cutoff belongs to the PhenomX family. */
        if (mf > 0.2) {
            plus[sample] = {0.0, 0.0};
            cross[sample] = {0.0, 0.0};
            return;
        }
        const double correction_phase = 2.0
            * 3.141592653589793238462643383279502884
            * frequency_hz[bin] * peak_time_correction[state];
        const pv2_complex128 correction = {
            cos(correction_phase), -sin(correction_phase)};
        source_plus = pv2_multiply(source_plus, correction);
        source_cross = pv2_multiply(source_cross, correction);
    }
    plus[sample] = source_plus;
    cross[sample] = source_cross;
}
'''


class PhenomPv2SourceFrameMapper:
    """Device-only source-frame map for LALSuite IMRPhenomPv2 conventions."""

    def __init__(self, cp: object, *, reference_frequency_hz: float = 20.0) -> None:
        reference = float(reference_frequency_hz)
        if not np.isfinite(reference) or reference <= 0.0:
            raise ValueError("IMRPhenomPv2 reference frequency must be finite and positive")
        self.cp = cp
        self.reference_frequency_hz = reference
        self.kernel = cp.RawKernel(
            _SOURCE_FRAME_MAP_CUDA,
            "phenompv2_source_frame_map_fp64",
            options=("--std=c++11", "--fmad=false"),
            backend="nvrtc",
        )
        self._capacity_states = 0
        self._mapped = None
        self._status = None

    def __call__(self, source_parameters: object) -> tuple[object, object]:
        cp = self.cp
        if not isinstance(source_parameters, cp.ndarray):
            raise TypeError("IMRPhenomPv2 source parameters must be a CuPy device array")
        if source_parameters.dtype != cp.float64:
            raise TypeError("IMRPhenomPv2 source parameters must be float64")
        matrix = (
            source_parameters[None, :]
            if source_parameters.ndim == 1
            else source_parameters
        )
        if matrix.ndim != 2 or matrix.shape[1] != len(PHENOMPV2_SOURCE_PARAMETER_ORDER):
            raise ValueError(
                "IMRPhenomPv2 source parameters must have shape "
                f"[batch, {len(PHENOMPV2_SOURCE_PARAMETER_ORDER)}]"
            )
        matrix = cp.ascontiguousarray(matrix)
        states = int(matrix.shape[0])
        if not states:
            return (
                cp.empty((0, len(PHENOMPV2_INTERNAL_PARAMETER_ORDER)), dtype=cp.float64),
                cp.empty(0, dtype=cp.int32),
            )
        if states > self._capacity_states:
            self._mapped = cp.empty(
                (states, len(PHENOMPV2_INTERNAL_PARAMETER_ORDER)), dtype=cp.float64
            )
            self._status = cp.empty(states, dtype=cp.int32)
            self._capacity_states = states
        mapped = self._mapped[:states]
        status = self._status[:states]
        if states:
            self.kernel(
                ((states + 255) // 256,),
                (256,),
                (
                    matrix,
                    np.int32(states),
                    np.float64(self.reference_frequency_hz),
                    np.float64(4.925490947641267e-6),
                    mapped,
                    status,
                ),
            )
        return mapped, status

    def capabilities(self) -> dict[str, object]:
        return {
            "component": "IMRPhenomPv2_source_frame_map",
            "implementation": "native_cuda_rawkernel_fp64",
            "source_parameter_order": list(PHENOMPV2_SOURCE_PARAMETER_ORDER),
            "internal_parameter_order": list(PHENOMPV2_INTERNAL_PARAMETER_ORDER),
            "reference_frequency_hz": self.reference_frequency_hz,
            "output_workspace_reused": True,
            "runtime_dependencies": {"lal": False, "jax": False, "ripple": False},
            "full_waveform_ready": False,
        }

    def close(self) -> None:
        for name in ("kernel", "_mapped", "_status"):
            if hasattr(self, name):
                delattr(self, name)


class PhenomPv2RingdownWorkspace:
    """Pv2 generalized-final-spin and LAL-QNM evaluator on the CUDA device."""

    def __init__(self, cp: object, *, use_phenomd_qnm_spline: bool = False) -> None:
        self.cp = cp
        self.use_phenomd_qnm_spline = bool(use_phenomd_qnm_spline)
        self.kernel = cp.RawKernel(
            _PV2_RINGDOWN_CUDA,
            "phenompv2_ringdown_fp64",
            options=("--std=c++11", "--fmad=false"),
            backend="nvrtc",
        )
        self.qnm_spline = None
        self.qnm_spline_kernel = None
        if self.use_phenomd_qnm_spline:
            from .phenomhm_cuda import LALPhenomDRingdownSpline

            self.qnm_spline = LALPhenomDRingdownSpline(cp)
            self.qnm_spline_kernel = cp.RawKernel(
                _PV2_QNM_SPLINE_CUDA,
                "phenompv2_qnm_spline_fp64",
                options=("--std=c++11", "--fmad=false"),
                backend="nvrtc",
            )
        self._bound_chip = None
        self._aux_capacity = 0
        self._raw_spin_buffer = None
        self._used_spin_buffer = None
        self._final_mass_buffer = None
        self._status_buffer = None
        self.last_final_spin_raw = None
        self.last_final_spin_used = None
        self.last_final_mass = None
        self.last_status = None

    def _vector(self, value: object, name: str) -> object:
        cp = self.cp
        if not isinstance(value, cp.ndarray) or value.dtype != cp.float64:
            raise TypeError(f"{name} must be a float64 CuPy device array")
        if value.ndim != 1:
            raise ValueError(f"{name} must have shape [batch]")
        return cp.ascontiguousarray(value)

    def evaluate_device(
        self,
        mass1: object,
        mass2: object,
        chi1_l: object,
        chi2_l: object,
        chip: object,
        *,
        fringdown: object | None = None,
        fdamp: object | None = None,
    ) -> tuple[object, object, object, object, object, object]:
        cp = self.cp
        vectors = tuple(
            self._vector(value, name)
            for value, name in (
                (mass1, "mass1"),
                (mass2, "mass2"),
                (chi1_l, "chi1_l"),
                (chi2_l, "chi2_l"),
                (chip, "chip"),
            )
        )
        states = int(vectors[0].size)
        if any(int(value.size) != states for value in vectors[1:]):
            raise ValueError("all IMRPhenomPv2 ringdown vectors must share length")
        if fringdown is None:
            fringdown = cp.empty(states, dtype=cp.float64)
        else:
            fringdown = self._vector(fringdown, "fringdown")
        if fdamp is None:
            fdamp = cp.empty(states, dtype=cp.float64)
        else:
            fdamp = self._vector(fdamp, "fdamp")
        if int(fringdown.size) != states or int(fdamp.size) != states:
            raise ValueError("ringdown output vectors must match the input length")
        if states == 0:
            raw_spin = cp.empty(0, dtype=cp.float64)
            used_spin = cp.empty(0, dtype=cp.float64)
            final_mass = cp.empty(0, dtype=cp.float64)
            status = cp.empty(0, dtype=cp.int32)
        elif states > self._aux_capacity:
            self._raw_spin_buffer = cp.empty(states, dtype=cp.float64)
            self._used_spin_buffer = cp.empty(states, dtype=cp.float64)
            self._final_mass_buffer = cp.empty(states, dtype=cp.float64)
            self._status_buffer = cp.empty(states, dtype=cp.int32)
            self._aux_capacity = states
        if states:
            raw_spin = self._raw_spin_buffer[:states]
            used_spin = self._used_spin_buffer[:states]
            final_mass = self._final_mass_buffer[:states]
            status = self._status_buffer[:states]
        if states:
            self.kernel(
                ((states + 255) // 256,),
                (256,),
                vectors
                + (
                    np.int32(states),
                    raw_spin,
                    used_spin,
                    final_mass,
                    fringdown,
                    fdamp,
                    status,
                ),
            )
            if self.use_phenomd_qnm_spline:
                spline = self.qnm_spline
                self.qnm_spline_kernel(
                    ((states + 255) // 256,),
                    (256,),
                    (
                        used_spin,
                        final_mass,
                        spline.grid,
                        spline.ring,
                        spline.ring_c1,
                        spline.ring_c2,
                        spline.ring_c3,
                        spline.damp,
                        spline.damp_c1,
                        spline.damp_c2,
                        spline.damp_c3,
                        np.int32(spline.grid.size),
                        np.int32(states),
                        fringdown,
                        fdamp,
                    ),
                )
        self.last_final_spin_raw = raw_spin
        self.last_final_spin_used = used_spin
        self.last_final_mass = final_mass
        self.last_status = status
        return raw_spin, used_spin, final_mass, fringdown, fdamp, status

    def bind_chip(self, chip: object) -> None:
        """Bind the current padded ``chip`` batch for the BBHx callback."""

        self._bound_chip = self._vector(chip, "chip")

    def __call__(
        self,
        fringdown: object,
        fdamp: object,
        mass1: object,
        mass2: object,
        chi1_l: object,
        chi2_l: object,
        states: int,
        *unused_bbhx_spline_arguments: object,
    ) -> None:
        del unused_bbhx_spline_arguments
        count = int(states)
        if self._bound_chip is None or int(self._bound_chip.size) < count:
            raise RuntimeError("bind the padded Pv2 chip batch before BBHx evaluation")
        state_mass1 = mass1[:count]
        state_mass2 = mass2[:count]
        if self.use_phenomd_qnm_spline:
            # BBHx masses are scaled so its MTSUN reproduces LAL's geometric
            # frequency.  Public PhenomP computes the final state after a
            # separate SI/solar-mass round trip; reproduce that rounding here
            # because the QNM spline can amplify a one-ulp spin difference.
            mass_scale = np.float64(
                4.925490947641267e-6 / 4.925491025873693e-6
            )
            lal_msun = np.float64(1.9884098706980507e30)
            state_mass1 = (state_mass1 / mass_scale) * lal_msun / lal_msun
            state_mass2 = (state_mass2 / mass_scale) * lal_msun / lal_msun
        self.evaluate_device(
            state_mass1,
            state_mass2,
            chi1_l[:count],
            chi2_l[:count],
            self._bound_chip[:count],
            fringdown=fringdown[:count],
            fdamp=fdamp[:count],
        )

    def capabilities(self) -> dict[str, object]:
        return {
            "component": "IMRPhenomPv2_generalized_final_spin_qnm",
            "implementation": "native_cuda_rawkernel_fp64",
            "qnm_evaluation": (
                "LAL_PhenomD_1003_point_natural_cubic_spline"
                if self.use_phenomd_qnm_spline
                else "LAL_SimRingdownCW_220_direct_fit"
            ),
            "final_spin": "FinalSpin0815_plus_chip_on_larger_body",
            "final_mass": "EradRational0815_aligned_spin",
            "final_spin_clipping": "signed_unit_interval_before_qnm",
            "runtime_dependencies": {"lal": False, "jax": False, "ripple": False},
            "bbhx_callback_available": True,
            "auxiliary_workspace_reused": True,
            "full_waveform_ready": False,
        }

    def close(self) -> None:
        for name in (
            "kernel",
            "_bound_chip",
            "_raw_spin_buffer",
            "_used_spin_buffer",
            "_final_mass_buffer",
            "_status_buffer",
            "last_final_spin_raw",
            "last_final_spin_used",
            "last_final_mass",
            "last_status",
            "qnm_spline",
            "qnm_spline_kernel",
        ):
            if hasattr(self, name):
                delattr(self, name)


class PhenomPv2AlignedBaseWorkspace:
    """Device-resident PhenomD amplitude/phase base with the Pv2 final state.

    The returned arrays are views into reusable storage and must be consumed
    before the next evaluation.  This is an internal valid-input workspace;
    the complete W05 backend will own domain classification and twist-up.
    """

    _LAL_MTSUN_SI = 4.925490947641267e-6
    _BBHX_MTSUN_SI = 4.925491025873693e-6

    def __init__(
        self,
        cp: object,
        frequency_hz: object,
        *,
        reference_frequency_hz: float = 20.0,
        use_phenomd_qnm_spline: bool = False,
    ) -> None:
        from bbhx.waveforms.phenomhm import PhenomHMAmpPhase

        if not isinstance(frequency_hz, cp.ndarray):
            raise TypeError("PhenomPv2 base frequencies must be a CuPy device array")
        if frequency_hz.dtype != cp.float64 or frequency_hz.ndim != 1:
            raise TypeError("PhenomPv2 base frequencies must be float64 [frequency]")
        reference = float(reference_frequency_hz)
        if not np.isfinite(reference) or reference <= 0.0:
            raise ValueError("PhenomPv2 base reference frequency must be positive")
        self.cp = cp
        self.frequency = cp.ascontiguousarray(frequency_hz)
        if not int(self.frequency.size) or not bool(
            cp.all(cp.isfinite(self.frequency) & (self.frequency > 0.0))
        ):
            raise ValueError("PhenomPv2 base frequencies must be finite and positive")
        self.reference_frequency_hz = reference
        self.ringdown = PhenomPv2RingdownWorkspace(
            cp, use_phenomd_qnm_spline=use_phenomd_qnm_spline
        )
        self.waveform = PhenomHMAmpPhase(force_backend="cuda12x", run_phenomd=True)
        self._original_ringdown_callback = (
            self.waveform.backend.get_phenomd_ringdown_frequencies
        )
        self.waveform.backend.get_phenomd_ringdown_frequencies = self.ringdown

        def trusted_device_parameters(m1, m2, chi1z, chi2z):
            return tuple(
                cp.asarray(value, dtype=cp.float64)
                for value in (m1, m2, chi1z, chi2z)
            )

        self.waveform._sanity_check_params = trusted_device_parameters
        self._parameter_capacity_states = 0
        self._parameter_buffer = None
        self._carrier_capacity_states = 0
        self._carrier = None

    def _vector(self, value: object, name: str) -> object:
        cp = self.cp
        if not isinstance(value, cp.ndarray) or value.dtype != cp.float64:
            raise TypeError(f"{name} must be a float64 CuPy device array")
        if value.ndim != 1:
            raise ValueError(f"{name} must have shape [batch]")
        return cp.ascontiguousarray(value)

    def evaluate_device(
        self,
        mass1: object,
        mass2: object,
        chi1_l: object,
        chi2_l: object,
        chip: object,
        distance_m: object,
    ) -> tuple[object, object, object, object]:
        cp = self.cp
        vectors = tuple(
            self._vector(value, name)
            for value, name in (
                (mass1, "mass1"),
                (mass2, "mass2"),
                (chi1_l, "chi1_l"),
                (chi2_l, "chi2_l"),
                (chip, "chip"),
                (distance_m, "distance_m"),
            )
        )
        requested = int(vectors[0].size)
        bins = int(self.frequency.size)
        if not requested:
            empty = cp.empty((0, bins), dtype=cp.float64)
            return empty, empty.copy(), empty.copy(), cp.empty(0, dtype=cp.int32)
        if any(int(value.size) != requested for value in vectors[1:]):
            raise ValueError("all PhenomPv2 base vectors must share length")
        padding = (-requested) % 4
        states = requested + padding
        if states > self._parameter_capacity_states:
            self._parameter_buffer = cp.empty((8, states), dtype=cp.float64)
            self._parameter_capacity_states = states
        parameters = self._parameter_buffer[:, :states]
        mass_scale = self._LAL_MTSUN_SI / self._BBHX_MTSUN_SI
        # BBHx reconstructs sqrt(1 - 4 eta) from SI masses. Use the
        # equal-mass carrier only in the FP64 roundoff region. The actual
        # input, source mapping and Euler angles keep their original masses.
        m1, m2 = vectors[:2]
        total = m1 + m2
        equal = abs(m1 - m2) <= (4.0 * np.sqrt(np.finfo(np.float64).eps)) * total
        center = 0.5 * total
        parameters[0, :requested] = cp.where(equal, center, m1) * mass_scale
        parameters[1, :requested] = cp.where(equal, center, m2) * mass_scale
        for index in range(2, 6):
            parameters[index, :requested] = vectors[index]
        parameters[6, :requested] = 0.0
        parameters[7, :requested] = self.reference_frequency_hz
        if padding:
            parameters[:, requested:states] = parameters[:, requested - 1 : requested]
        carrier_length = 3 * states * bins
        if states > self._carrier_capacity_states:
            self._carrier = cp.empty(carrier_length, dtype=cp.float64)
            self._carrier_capacity_states = states
        carrier = self._carrier[:carrier_length]
        # BBHx exposes this hook on its backend module, so constructing another
        # PhenomHMAmpPhase instance can replace the callback seen by this
        # workspace.  Rebind immediately before the synchronous run to keep
        # sequential W05 likelihood instances isolated from one another.
        self.waveform.backend.get_phenomd_ringdown_frequencies = self.ringdown
        self.ringdown.bind_chip(parameters[4])
        self.waveform.run_wave(
            parameters[0],
            parameters[1],
            parameters[2],
            parameters[3],
            parameters[5],
            parameters[6],
            parameters[7],
            parameters[6],
            length=bins,
            freqs=self.frequency,
            out_buffer=carrier,
            modes=[(2, 2)],
        )
        return (
            self.waveform.amp[:requested, 0, :],
            self.waveform.phase[:requested, 0, :],
            self.waveform.tf[:requested, 0, :],
            self.ringdown.last_status[:requested],
        )

    def capabilities(self) -> dict[str, object]:
        return {
            "component": "IMRPhenomPv2_aligned_PhenomD_base",
            "implementation": "BBHx_native_cuda_PhenomD_with_Pv2_FP64_callback",
            "precision": {"real": "float64", "fast_math": False},
            "frequency_layout": "device_float64_one_dimensional",
            "output": ["amplitude", "phase", "time_frequency", "status"],
            "carrier_workspace_reused": True,
            "parameter_workspace_reused": True,
            "auxiliary_workspace_reused": True,
            "runtime_dependencies": {
                "bbhx_cuda": "1.2.3",
                "lal": False,
                "jax": False,
                "ripple": False,
            },
            "valid_input_only": True,
            "full_waveform_ready": False,
        }

    def close(self) -> None:
        if (
            hasattr(self, "waveform")
            and hasattr(self, "ringdown")
            and self.waveform.backend.get_phenomd_ringdown_frequencies
            is self.ringdown
        ):
            self.waveform.backend.get_phenomd_ringdown_frequencies = (
                self._original_ringdown_callback
            )
        self.ringdown.close()
        for name in (
            "waveform",
            "ringdown",
            "_original_ringdown_callback",
            "frequency",
            "_parameter_buffer",
            "_carrier",
        ):
            if hasattr(self, name):
                delattr(self, name)


class PhenomPv2EulerWorkspace:
    """Strict-FP64 Pv2 NNLO Euler angles and full Wigner half angles.

    Coefficients are evaluated once per state.  Frequency-grid outputs are
    reusable diagnostic views; the complete W05 polarization backend will
    consume the same formulas inside its fused twist-up kernel instead of
    retaining these four grids.
    """

    _LAL_MTSUN_SI = 4.925490947641267e-6

    def __init__(
        self,
        cp: object,
        frequency_hz: object,
        *,
        reference_frequency_hz: float = 20.0,
    ) -> None:
        if not isinstance(frequency_hz, cp.ndarray):
            raise TypeError("PhenomPv2 Euler frequencies must be a CuPy device array")
        if frequency_hz.dtype != cp.float64 or frequency_hz.ndim != 1:
            raise TypeError("PhenomPv2 Euler frequencies must be float64 [frequency]")
        reference = float(reference_frequency_hz)
        if not np.isfinite(reference) or reference <= 0.0:
            raise ValueError("PhenomPv2 Euler reference frequency must be positive")
        self.cp = cp
        self.frequency = cp.ascontiguousarray(frequency_hz)
        if not int(self.frequency.size) or not bool(
            cp.all(cp.isfinite(self.frequency) & (self.frequency > 0.0))
        ):
            raise ValueError("PhenomPv2 Euler frequencies must be finite and positive")
        self.reference_frequency_hz = reference
        self.coefficient_kernel = cp.RawKernel(
            _PV2_EULER_CUDA,
            "phenompv2_euler_coefficients_fp64",
            options=("--std=c++11", "--fmad=false"),
            backend="nvrtc",
        )
        self.angle_kernel = cp.RawKernel(
            _PV2_EULER_CUDA,
            "phenompv2_euler_angles_fp64",
            options=("--std=c++11", "--fmad=false"),
            backend="nvrtc",
        )
        self._capacity_states = 0
        self._coefficients = None
        self._total_mass = None
        self._status = None
        self._angle_capacity_states = 0
        self._angles = None
        self.last_coefficients = None
        self.last_status = None

    def _vector(self, value: object, name: str) -> object:
        cp = self.cp
        if not isinstance(value, cp.ndarray) or value.dtype != cp.float64:
            raise TypeError(f"{name} must be a float64 CuPy device array")
        if value.ndim != 1:
            raise ValueError(f"{name} must have shape [batch]")
        return cp.ascontiguousarray(value)

    def evaluate_device(
        self,
        mass1: object,
        mass2: object,
        chi1_l: object,
        chi2_l: object,
        chip: object,
        alpha0: object,
    ) -> tuple[object, object, object, object, object]:
        cp = self.cp
        coefficients, total_mass, status = self.prepare_coefficients_device(
            mass1, mass2, chi1_l, chi2_l, chip, alpha0
        )
        states = int(coefficients.shape[0])
        bins = int(self.frequency.size)
        if not states:
            empty = cp.empty((0, bins), dtype=cp.float64)
            return empty, empty.copy(), empty.copy(), empty.copy(), status
        alpha0_vector = self._vector(alpha0, "alpha0")
        count = states * bins
        if states > self._angle_capacity_states:
            self._angles = cp.empty(4 * count, dtype=cp.float64)
            self._angle_capacity_states = states
        angles = self._angles[: 4 * count].reshape(4, states, bins)
        self.angle_kernel(
            ((count + 255) // 256,),
            (256,),
            (
                self.frequency,
                np.int32(bins),
                total_mass,
                alpha0_vector,
                np.int32(states),
                np.float64(self._LAL_MTSUN_SI),
                coefficients,
                angles,
            ),
        )
        return angles[0], angles[1], angles[2], angles[3], status

    def prepare_coefficients_device(
        self,
        mass1: object,
        mass2: object,
        chi1_l: object,
        chi2_l: object,
        chip: object,
        alpha0: object,
    ) -> tuple[object, object, object]:
        """Prepare only the per-state NNLO block for a fused consumer.

        No frequency-sized angle arrays are allocated or written by this
        method.  Returned arrays are reusable views and must be consumed
        before the next call on the same workspace.
        """

        cp = self.cp
        vectors = tuple(
            self._vector(value, name)
            for value, name in (
                (mass1, "mass1"),
                (mass2, "mass2"),
                (chi1_l, "chi1_l"),
                (chi2_l, "chi2_l"),
                (chip, "chip"),
                (alpha0, "alpha0"),
            )
        )
        states = int(vectors[0].size)
        if any(int(value.size) != states for value in vectors[1:]):
            raise ValueError("all PhenomPv2 Euler vectors must share length")
        if not states:
            coefficients = cp.empty((0, 15), dtype=cp.float64)
            total_mass = cp.empty(0, dtype=cp.float64)
            status = cp.empty(0, dtype=cp.int32)
            self.last_coefficients = coefficients
            self.last_status = status
            return coefficients, total_mass, status
        if states > self._capacity_states:
            self._coefficients = cp.empty((states, 15), dtype=cp.float64)
            self._total_mass = cp.empty(states, dtype=cp.float64)
            self._status = cp.empty(states, dtype=cp.int32)
            self._capacity_states = states
        coefficients = self._coefficients[:states]
        total_mass = self._total_mass[:states]
        status = self._status[:states]
        cp.add(vectors[0], vectors[1], out=total_mass)
        self.coefficient_kernel(
            ((states + 255) // 256,),
            (256,),
            vectors
            + (
                np.int32(states),
                np.float64(self.reference_frequency_hz),
                np.float64(self._LAL_MTSUN_SI),
                coefficients,
                status,
            ),
        )
        self.last_coefficients = coefficients
        self.last_status = status
        return coefficients, total_mass, status

    def capabilities(self) -> dict[str, object]:
        return {
            "component": "IMRPhenomPv2_NNLO_Euler_Wigner_half_angles",
            "implementation": "native_cuda_two_stage_fp64",
            "coefficient_storage_bytes_per_state": 120,
            "coefficient_workspace_reused": True,
            "diagnostic_angle_workspace_reused": True,
            "coefficient_only_entry_point": True,
            "final_twist_up_policy": "fuse_angles_wigner_and_polarizations",
            "precision": {"real": "float64", "fast_math": False},
            "runtime_dependencies": {"lal": False, "jax": False, "ripple": False},
            "full_waveform_ready": False,
        }

    def close(self) -> None:
        for name in (
            "coefficient_kernel",
            "angle_kernel",
            "frequency",
            "_coefficients",
            "_total_mass",
            "_status",
            "_angles",
            "last_coefficients",
            "last_status",
        ):
            if hasattr(self, name):
                delattr(self, name)


def _build_phenomd_convention_kernel(cp: object) -> object:
    """Fuse the state-only PhenomD peak and raw-phase convention terms."""
    from .phenomd_lal_convention import (
        _ALPHA1,
        _ALPHA2,
        _ALPHA3,
        _ALPHA4,
        _ALPHA5,
        _BETA1,
        _BETA2,
        _BETA3,
        _SIGMA1,
        _SIGMA2,
        _SIGMA3,
        _SIGMA4,
    )
    from .phenomhm_cuda import _GAMMA2, _GAMMA3

    def fit(coefficients: tuple[float, ...]) -> str:
        return "fit11(eta, chipn, " + ", ".join(
            f"{value:.17g}" for value in coefficients
        ) + ")"

    def literal(value: float) -> str:
        return f"{float(value):.17g}"

    pi_value = float(np.pi)
    f_ins_value = 0.018
    v_join_value = float(np.cbrt(pi_value * f_ins_value))
    cbrt_pi_value = float(np.cbrt(pi_value))

    source = f'''
    __device__ __forceinline__ double fit11(
        const double eta, const double chi,
        const double a0, const double a1,
        const double b0, const double b1, const double b2,
        const double c0, const double c1, const double c2,
        const double d0, const double d1, const double d2)
    {{
        const double xi = chi - 1.0;
        const double eta2 = eta * eta;
        return a0 + a1 * eta + (b0 + b1 * eta + b2 * eta2) * xi
            + (c0 + c1 * eta + c2 * eta2) * xi * xi
            + (d0 + d1 * eta + d2 * eta2) * xi * xi * xi;
    }}

    extern "C" __global__ void phenomd_pv2_convention_fp64(
        const double* __restrict__ mass1,
        const double* __restrict__ mass2,
        const double* __restrict__ chi1,
        const double* __restrict__ chi2,
        const double* __restrict__ fring,
        const double* __restrict__ fdamp,
        const int states,
        double* __restrict__ f_peak_out,
        double* __restrict__ t0_bbhx_out,
        double* __restrict__ c2mrd_out,
        double* __restrict__ raw_phase_anchor_out)
    {{
        const int state = blockIdx.x * blockDim.x + threadIdx.x;
        if (state >= states) return;
        const double pi = {literal(pi_value)};
        const double m1 = mass1[state];
        const double m2 = mass2[state];
        const double s1 = chi1[state];
        const double s2 = chi2[state];
        const double ring = fring[state];
        const double damp = fdamp[state];
        const double total = m1 + m2;
        const double eta = m1 * m2 / pow(total, 2.0);
        const double eta2 = pow(eta, 2.0);
        const double eta3 = pow(eta, 3.0);
        const double m1m = m1 / total;
        const double m2m = m2 / total;
        const double delta = (m1 - m2) / total;
        const double spin_l = pow(m1m, 2.0) * s1 + pow(m2m, 2.0) * s2;
        const double delta_sigma_l = delta * (m2m * s2 - m1m * s1);
        const double chipn = 0.5 * (s1 + s2) * (1.0 - 76.0 * eta / 113.0)
            + 0.5 * sqrt(fmax(0.0, 1.0 - 4.0 * eta)) * (s1 - s2);

        const double gamma2 = {fit(_GAMMA2)};
        const double gamma3 = {fit(_GAMMA3)};
        const double root = sqrt(fmax(0.0, 1.0 - pow(gamma2, 2.0)));
        const double peak_offset = gamma2 <= 1.0 ? root - 1.0 : -1.0;
        const double f_peak = fabs(ring + damp * peak_offset * gamma3 / gamma2);

        const double alpha1 = {fit(_ALPHA1)};
        const double alpha2 = {fit(_ALPHA2)};
        const double alpha3 = {fit(_ALPHA3)};
        const double alpha4 = {fit(_ALPHA4)};
        const double alpha5 = {fit(_ALPHA5)};
        const double peak_delta = f_peak - alpha5 * ring;
        const double t0_lal = (
            alpha1 + alpha2 / pow(f_peak, 2.0)
            + alpha3 / pow(f_peak, 0.25)
            + alpha4 / (damp * (1.0 + pow(peak_delta, 2.0) / pow(damp, 2.0))))
            / eta;

        const double normal = 3.0 / (128.0 * eta);
        const double v0 = normal;
        const double v1 = 0.0 * eta;
        const double v2 = normal * (5.0 * (743.0 / 84.0 + 11.0 * eta) / 9.0);
        double v3 = normal * (-16.0 * pi);
        double v4 = normal * (
            5.0 * (3058.673 / 7.056 + 5429.0 * eta / 7.0 + 617.0 * eta2) / 72.0);
        double v5 = normal * (5.0 / 9.0 * (7729.0 / 84.0 - 13.0 * eta) * pi);
        double vlogv5 = normal * (5.0 / 3.0 * (7729.0 / 84.0 - 13.0 * eta) * pi);
        double v6 = normal * (
            11583.231236531 / 4.694215680 - 640.0 * {literal(pi_value**2)} / 3.0
            - 6848.0 * 0.577215664901532860606512090082402431 / 21.0
            + eta * (-15737.765635 / 3.048192 + 2255.0 * {literal(pi_value**2)} / 12.0)
            + eta2 * 76055.0 / 1728.0 - eta3 * 127825.0 / 1296.0
            - 6848.0 * {literal(np.log(4.0))} / 21.0);
        const double vlogv6 = normal * (-6848.0 / 21.0);
        double v7 = normal * pi * (
            77096675.0 / 254016.0 + 378515.0 * eta / 1512.0
            - 74045.0 * eta2 / 756.0);
        double spin_sigma = eta * (
            721.0 / 48.0 * s1 * s2 - 247.0 / 48.0 * s1 * s2);
        spin_sigma += (719.0 / 96.0 - 233.0 / 96.0)
            * pow(m1m, 2.0) * pow(s1, 2.0);
        spin_sigma += (719.0 / 96.0 - 233.0 / 96.0)
            * pow(m2m, 2.0) * pow(s2, 2.0);
        const double spin_gamma = (
            (554345.0 / 1134.0 + 110.0 * eta / 9.0) * spin_l
            + (13915.0 / 84.0 - 10.0 * eta / 3.0) * delta_sigma_l);
        v7 += normal * ((
            -8980424995.0 / 762048.0 + 6586595.0 * eta / 756.0
            - 305.0 * eta2 / 36.0) * spin_l - (
            170978035.0 / 48384.0 - 2876425.0 * eta / 672.0
            - 4735.0 * eta2 / 144.0) * delta_sigma_l);
        v6 += normal * pi * (3760.0 * spin_l + 1490.0 * delta_sigma_l) / 3.0;
        v5 += normal * (-spin_gamma);
        vlogv5 += normal * (-3.0 * spin_gamma);
        v4 += normal * (-10.0 * spin_sigma);
        v3 += normal * (188.0 * spin_l / 3.0 + 25.0 * delta_sigma_l);

        const double sigma1 = {fit(_SIGMA1)};
        const double sigma2 = {fit(_SIGMA2)};
        const double sigma3 = {fit(_SIGMA3)};
        const double sigma4 = {fit(_SIGMA4)};
        const double beta1 = {fit(_BETA1)};
        const double beta2 = {fit(_BETA2)};
        const double beta3 = {fit(_BETA3)};
        const double f_ins = {literal(f_ins_value)};
        const double f_mrd = 0.5 * ring;
        const double v_join = {literal(v_join_value)};
        const double logv_join = {literal(np.log(v_join_value))};
        const double v_join2 = {literal(v_join_value**2)};
        const double v_join3 = {literal(v_join_value**3)};
        const double v_join4 = {literal(v_join_value**4)};
        const double v_join5 = {literal(v_join_value**5)};
        const double v_join6 = {literal(v_join_value**6)};
        const double v_join7 = {literal(v_join_value**7)};
        const double v_join8 = {literal(v_join_value**8)};
        double dphi_ins = (
            2.0 * v7 * v_join7
            + (v6 + vlogv6 * (1.0 + logv_join)) * v_join6
            + vlogv5 * v_join5 - v4 * v_join4 - 2.0 * v3 * v_join3
            - 3.0 * v2 * v_join2 - 4.0 * v1 * v_join - 5.0 * v0)
            / (v_join8 * 3.0 / pi);
        const double cbrt_pi = {literal(cbrt_pi_value)};
        dphi_ins += (
            sigma1 + sigma2 * v_join / cbrt_pi
            + sigma3 * v_join2 / {literal(cbrt_pi_value**2)}
            + sigma4 * v_join3 / pi) / eta;
        const double dphi_int_ins = (
            beta1 + beta3 / {literal(f_ins_value**4)} + beta2 / f_ins) / eta;
        const double c2int = dphi_ins - dphi_int_ins;
        const double dphi_int_mrd = (
            beta1 + beta3 / pow(f_mrd, 4.0) + beta2 / f_mrd) / eta;
        const double mrd_delta = f_mrd - alpha5 * ring;
        const double dphi_mrd = (
            alpha1 + alpha2 / pow(f_mrd, 2.0)
            + alpha3 / pow(f_mrd, 0.25)
            + alpha4 / (damp * (1.0 + pow(mrd_delta, 2.0) / pow(damp, 2.0))))
            / eta;
        const double c2mrd = c2int + dphi_int_mrd - dphi_mrd;

        const double phi_ins_join = (
            v5 - pi / 4.0 + v7 * v_join2
            + (v6 + vlogv6 * logv_join) * v_join
            + vlogv5 * logv_join + v4 / v_join + v3 / v_join2
            + v2 / v_join3 + v1 / v_join4 + v0 / v_join5
            + (sigma1 * f_ins + 0.75 * sigma2 * {literal(f_ins_value**(4.0/3.0))}
               + 0.6 * sigma3 * {literal(f_ins_value**(5.0/3.0))}
               + 0.5 * sigma4 * {literal(f_ins_value**2)}) / eta);
        const double phi_int_join = beta1 * f_ins
            - beta3 / (3.0 * {literal(f_ins_value**3)})
            + beta2 * {literal(np.log(f_ins_value))};
        const double c1int = phi_ins_join - phi_int_join / eta - c2int * f_ins;
        const double phi_int_mrd = beta1 * f_mrd
            - beta3 / (3.0 * pow(f_mrd, 3.0)) + beta2 * log(f_mrd);
        const double phi_mrd_join = -alpha2 / f_mrd
            + (4.0 / 3.0) * alpha3 * pow(f_mrd, 0.75)
            + alpha1 * f_mrd + alpha4 * atan(mrd_delta / damp);
        const double c1mrd = phi_int_mrd / eta + c1int + c2int * f_mrd
            - phi_mrd_join / eta - c2mrd * f_mrd;

        double raw_phase;
        if (f_peak < f_ins) {{
            const double v_peak = cbrt(pi * f_peak);
            const double logv_peak = log(v_peak);
            raw_phase = v5 - pi / 4.0 + v7 * v_peak * v_peak
                + (v6 + vlogv6 * logv_peak) * v_peak + vlogv5 * logv_peak
                + v4 / v_peak + v3 / (v_peak * v_peak)
                + v2 / pow(v_peak, 3.0) + v1 / pow(v_peak, 4.0)
                + v0 / pow(v_peak, 5.0)
                + (sigma1 * f_peak + 0.75 * sigma2 * pow(f_peak, 4.0 / 3.0)
                   + 0.6 * sigma3 * pow(f_peak, 5.0 / 3.0)
                   + 0.5 * sigma4 * f_peak * f_peak) / eta;
        }} else if (f_peak >= f_mrd) {{
            const double delta_peak = f_peak - alpha5 * ring;
            const double phi_mrd_peak = -alpha2 / f_peak
                + (4.0 / 3.0) * alpha3 * pow(f_peak, 0.75)
                + alpha1 * f_peak + alpha4 * atan(delta_peak / damp);
            raw_phase = phi_mrd_peak / eta + c1mrd + c2mrd * f_peak;
        }} else {{
            const double phi_int_peak = beta1 * f_peak
                - beta3 / (3.0 * pow(f_peak, 3.0)) + beta2 * log(f_peak);
            raw_phase = phi_int_peak / eta + c1int + c2int * f_peak;
        }}
        f_peak_out[state] = f_peak;
        t0_bbhx_out[state] = t0_lal + c2mrd;
        c2mrd_out[state] = c2mrd;
        raw_phase_anchor_out[state] = raw_phase;
    }}
    '''
    return cp.RawKernel(
        source,
        "phenomd_pv2_convention_fp64",
        options=("--std=c++11", "--fmad=false"),
        backend="nvrtc",
    )


class PhenomPv2ConventionWorkspace:
    """One-launch strict-FP64 PhenomD terms shared by Pv2 postprocessing."""

    def __init__(self, cp: object) -> None:
        self.cp = cp
        self.kernel = _build_phenomd_convention_kernel(cp)
        self._capacity_states = 0
        self._outputs = None

    def evaluate_device(
        self,
        mass1: object,
        mass2: object,
        chi1: object,
        chi2: object,
        fring: object,
        fdamp: object,
    ) -> tuple[object, object, object, object]:
        vectors = (mass1, mass2, chi1, chi2, fring, fdamp)
        states = int(mass1.size)
        if any(
            not isinstance(value, self.cp.ndarray)
            or value.dtype != self.cp.float64
            or value.ndim != 1
            or int(value.size) != states
            for value in vectors
        ):
            raise TypeError("Pv2 convention inputs must be equal-length float64 vectors")
        if states > self._capacity_states:
            self._outputs = self.cp.empty((4, states), dtype=self.cp.float64)
            self._capacity_states = states
        if not states:
            return tuple(self.cp.empty(0, dtype=self.cp.float64) for _ in range(4))
        outputs = self._outputs[:, :states]
        contiguous = tuple(self.cp.ascontiguousarray(value) for value in vectors)
        self.kernel(
            ((states + 127) // 128,),
            (128,),
            contiguous + (np.int32(states),) + tuple(outputs),
        )
        return tuple(outputs)

    def close(self) -> None:
        for name in ("kernel", "_outputs"):
            if hasattr(self, name):
                delattr(self, name)


class PhenomPv2PeakTimeWorkspace:
    """State-parallel LAL Pv2 ten-point natural-spline time correction."""

    _LAL_MTSUN_SI = 4.925490947641267e-6

    def __init__(self, cp: object) -> None:
        from .phenomd_lal_convention import build_cuda_peak_time_kernel

        self.cp = cp
        self.kernel = build_cuda_peak_time_kernel(cp)
        self._capacity_states = 0
        self._correction = None
        self.last_correction = None

    def _vector(self, value: object, name: str) -> object:
        cp = self.cp
        if not isinstance(value, cp.ndarray) or value.dtype != cp.float64:
            raise TypeError(f"{name} must be a float64 CuPy device array")
        if value.ndim != 1:
            raise ValueError(f"{name} must have shape [batch]")
        return cp.ascontiguousarray(value)

    def evaluate_device(
        self,
        mass1: object,
        mass2: object,
        chi1_l: object,
        chi2_l: object,
        fring: object,
        fdamp: object,
        c2mrd: object,
    ) -> object:
        vectors = tuple(
            self._vector(value, name)
            for value, name in (
                (mass1, "mass1"),
                (mass2, "mass2"),
                (chi1_l, "chi1_l"),
                (chi2_l, "chi2_l"),
                (fring, "fring"),
                (fdamp, "fdamp"),
                (c2mrd, "c2mrd"),
            )
        )
        states = int(vectors[0].size)
        if any(int(value.size) != states for value in vectors[1:]):
            raise ValueError("all Pv2 peak-time vectors must share length")
        if states > self._capacity_states:
            self._correction = self.cp.empty(states, dtype=self.cp.float64)
            self._capacity_states = states
        if not states:
            correction = self.cp.empty(0, dtype=self.cp.float64)
        else:
            correction = self._correction[:states]
            self.kernel(
                ((states + 127) // 128,),
                (128,),
                vectors
                + (
                    np.int32(states),
                    np.float64(self._LAL_MTSUN_SI),
                    correction,
                ),
            )
        self.last_correction = correction
        return correction

    def capabilities(self) -> dict[str, object]:
        return {
            "component": "IMRPhenomPv2_peak_time_correction",
            "implementation": "native_cuda_state_parallel_natural_cubic_spline_fp64",
            "spline_points": 10,
            "persistent_global_workspace_bytes_per_state": 8,
            "frequency_sized_workspaces": 0,
            "thread_local_fp64_values": 36,
            "thread_local_storage_policy": (
                "fixed_per_active_thread_compiler_may_use_registers_or_local_memory"
            ),
            "correction_workspace_reused": True,
            "runtime_dependencies": {"lal": False, "jax": False, "ripple": False},
        }

    def close(self) -> None:
        for name in ("kernel", "_correction", "last_correction"):
            if hasattr(self, name):
                delattr(self, name)


class PhenomPv2TwistUpWorkspace:
    """Fused strict-FP64 Pv2 harmonics, Wigner rotation and polarizations.

    Inputs use the ten public source-frame coordinates plus a device-resident
    luminosity-distance vector.  The aligned carrier and 120-byte/state NNLO
    block are reused, while alpha, epsilon and the two Wigner half angles are
    evaluated in registers inside the polarization kernel.  Returned complex
    arrays are views into reusable storage.

    This component deliberately stops before LAL's peak-time correction and
    therefore is not yet the public complete W05 waveform backend.
    """

    _LAL_MTSUN_SI = 4.925490947641267e-6

    def __init__(
        self,
        cp: object,
        frequency_hz: object,
        *,
        reference_frequency_hz: float = 20.0,
        use_phenomd_qnm_spline: bool = False,
    ) -> None:
        self.cp = cp
        self.mapper = PhenomPv2SourceFrameMapper(
            cp, reference_frequency_hz=reference_frequency_hz
        )
        self.aligned = PhenomPv2AlignedBaseWorkspace(
            cp,
            frequency_hz,
            reference_frequency_hz=reference_frequency_hz,
            use_phenomd_qnm_spline=use_phenomd_qnm_spline,
        )
        self.euler = PhenomPv2EulerWorkspace(
            cp,
            frequency_hz,
            reference_frequency_hz=reference_frequency_hz,
        )
        self.frequency = self.aligned.frequency
        self.kernel = cp.RawKernel(
            _PV2_TWIST_UP_CUDA,
            "phenompv2_twist_up_polarizations_fp64",
            options=("--std=c++11", "--fmad=false"),
            backend="nvrtc",
        )
        self._polarization_capacity_samples = 0
        self._polarizations = None
        self._status_capacity_states = 0
        self._status = None
        self.last_mapped = None
        self.last_coefficients = None
        self.last_status = None

    def _source_matrix(self, source_parameters: object) -> object:
        cp = self.cp
        if not isinstance(source_parameters, cp.ndarray):
            raise TypeError("IMRPhenomPv2 source parameters must be a CuPy device array")
        if source_parameters.dtype != cp.float64:
            raise TypeError("IMRPhenomPv2 source parameters must be float64")
        matrix = (
            source_parameters[None, :]
            if source_parameters.ndim == 1
            else source_parameters
        )
        if matrix.ndim != 2 or matrix.shape[1] != len(PHENOMPV2_SOURCE_PARAMETER_ORDER):
            raise ValueError(
                "IMRPhenomPv2 source parameters must have shape "
                f"[batch, {len(PHENOMPV2_SOURCE_PARAMETER_ORDER)}]"
            )
        return cp.ascontiguousarray(matrix)

    def _distance_vector(self, distance_m: object, states: int) -> object:
        cp = self.cp
        if not isinstance(distance_m, cp.ndarray) or distance_m.dtype != cp.float64:
            raise TypeError("distance_m must be a float64 CuPy device array")
        if distance_m.ndim != 1 or int(distance_m.size) != states:
            raise ValueError("distance_m must have shape [batch]")
        return cp.ascontiguousarray(distance_m)

    def _evaluate_device(
        self,
        source_parameters: object,
        distance_m: object,
        *,
        apply_full_convention: bool,
    ) -> tuple[object, object, object]:
        cp = self.cp
        source = self._source_matrix(source_parameters)
        states = int(source.shape[0])
        bins = int(self.frequency.size)
        distance = self._distance_vector(distance_m, states)
        if not states:
            empty = cp.empty((0, bins), dtype=cp.complex128)
            status = cp.empty(0, dtype=cp.int32)
            self.last_mapped = cp.empty((0, 7), dtype=cp.float64)
            self.last_coefficients = cp.empty((0, 15), dtype=cp.float64)
            self.last_status = status
            return empty, empty.copy(), status

        mapped, mapping_status = self.mapper(source)
        amplitude, phase, _, aligned_status = self.aligned.evaluate_device(
            source[:, 0],
            source[:, 1],
            mapped[:, 0],
            mapped[:, 1],
            mapped[:, 2],
            distance,
        )
        coefficient_mass1 = source[:, 0]
        coefficient_mass2 = source[:, 1]
        if apply_full_convention:
            lal_msun = np.float64(1.9884098706980507e30)
            coefficient_mass1 = coefficient_mass1 * lal_msun / lal_msun
            coefficient_mass2 = coefficient_mass2 * lal_msun / lal_msun
        coefficients, total_mass, coefficient_status = (
            self.euler.prepare_coefficients_device(
                coefficient_mass1,
                coefficient_mass2,
                mapped[:, 0],
                mapped[:, 1],
                mapped[:, 2],
                mapped[:, 4],
            )
        )
        raw_phase_anchor = total_mass
        f_peak = total_mass
        t0_bbhx = total_mass
        peak_time_correction = total_mass
        if apply_full_convention:
            swap = source[:, 0] < source[:, 1]
            phase_mass1 = cp.where(swap, source[:, 1], source[:, 0])
            phase_mass2 = cp.where(swap, source[:, 0], source[:, 1])
            phase_chi1 = cp.where(swap, mapped[:, 1], mapped[:, 0])
            phase_chi2 = cp.where(swap, mapped[:, 0], mapped[:, 1])
            fring = self.aligned.waveform.fringdown[:states]
            fdamp = self.aligned.waveform.fdamp[:states]
            f_peak, t0_bbhx, c2mrd, raw_phase_anchor = (
                self.convention.evaluate_device(
                    phase_mass1,
                    phase_mass2,
                    phase_chi1,
                    phase_chi2,
                    fring,
                    fdamp,
                )
            )
            # BBHx stores the same piecewise PhenomD phase after subtracting
            # its amplitude-peak value and a linear peak-time term.  Restore
            # LAL's raw phase inside the fused polarization kernel using only
            # these three state-sized vectors.  This avoids a second
            # [states, frequency] raw-phase grid and preserves the existing
            # device-resident BBHx phase carrier.
            peak_time_correction = self.peak_time.evaluate_device(
                phase_mass1,
                phase_mass2,
                phase_chi1,
                phase_chi2,
                fring,
                fdamp,
                c2mrd,
            )
        count = states * bins
        if count > self._polarization_capacity_samples:
            self._polarizations = cp.empty(2 * count, dtype=cp.complex128)
            self._polarization_capacity_samples = count
        polarizations = self._polarizations[: 2 * count].reshape(2, states, bins)
        if states > self._status_capacity_states:
            self._status = cp.empty(states, dtype=cp.int32)
            self._status_capacity_states = states
        status = self._status[:states]
        cp.maximum(mapping_status, aligned_status, out=status)
        cp.maximum(status, coefficient_status, out=status)
        self.kernel(
            ((count + 255) // 256,),
            (256,),
            (
                self.frequency,
                np.int32(bins),
                total_mass,
                mapped,
                np.int32(states),
                np.float64(self._LAL_MTSUN_SI),
                coefficients,
                amplitude,
                phase,
                raw_phase_anchor,
                f_peak,
                t0_bbhx,
                peak_time_correction,
                np.int32(bool(apply_full_convention)),
                polarizations[0],
                polarizations[1],
            ),
        )
        self.last_mapped = mapped
        self.last_coefficients = coefficients
        self.last_status = status
        return polarizations[0], polarizations[1], status

    def evaluate_device(
        self,
        source_parameters: object,
        distance_m: object,
    ) -> tuple[object, object, object]:
        return self._evaluate_device(
            source_parameters,
            distance_m,
            apply_full_convention=False,
        )

    def capabilities(self) -> dict[str, object]:
        return {
            "component": "IMRPhenomPv2_fused_twist_up_source_polarizations",
            "implementation": "native_cuda_fused_harmonics_wigner_polarizations_fp64",
            "precision": {"real": "float64", "complex": "complex128", "fast_math": False},
            "source_parameter_order": list(PHENOMPV2_SOURCE_PARAMETER_ORDER),
            "output": ["h_plus", "h_cross", "status"],
            "spin_weighted_harmonics": "LAL_minus2_Y2m_phi_zero_closed_form",
            "polarization_basis_rotation": "LAL_source_frame_zeta",
            "aligned_orbital_phase": "LAL_phPhenom_minus_2_phi_aligned",
            "coefficient_storage_bytes_per_state": 120,
            "frequency_sized_angle_grids_materialized": 0,
            "avoided_frequency_sized_fp64_angle_grids": 4,
            "polarization_workspace_reused": True,
            "status_workspace_reused": True,
            "runtime_dependencies": {
                "bbhx_cuda": "1.2.3",
                "lal": False,
                "jax": False,
                "ripple": False,
            },
            "peak_time_correction_applied": False,
            "valid_input_only": True,
            "full_waveform_ready": False,
        }

    def close(self) -> None:
        self.mapper.close()
        self.aligned.close()
        self.euler.close()
        for name in (
            "kernel",
            "mapper",
            "aligned",
            "euler",
            "frequency",
            "_polarizations",
            "_status",
            "last_mapped",
            "last_coefficients",
            "last_status",
        ):
            if hasattr(self, name):
                delattr(self, name)


class PhenomPv2FullWorkspace(PhenomPv2TwistUpWorkspace):
    """Complete source-frame Pv2 polarizations with LAL's peak-time origin.

    LAL's raw PhenomD phase is reconstructed from BBHx's existing phase
    carrier with three state-sized terms; no additional frequency-sized phase
    or angle grid is retained.
    """

    def __init__(
        self,
        cp: object,
        frequency_hz: object,
        *,
        reference_frequency_hz: float = 20.0,
    ) -> None:
        super().__init__(
            cp,
            frequency_hz,
            reference_frequency_hz=reference_frequency_hz,
            use_phenomd_qnm_spline=True,
        )
        self.convention = PhenomPv2ConventionWorkspace(cp)
        self.peak_time = PhenomPv2PeakTimeWorkspace(cp)

    def evaluate_device(
        self,
        source_parameters: object,
        distance_m: object,
    ) -> tuple[object, object, object]:
        return self._evaluate_device(
            source_parameters,
            distance_m,
            apply_full_convention=True,
        )

    def capabilities(self) -> dict[str, object]:
        result = super().capabilities()
        result.update(
            {
                "component": "IMRPhenomPv2_complete_source_polarizations",
                "aligned_phase_origin": "LAL_unshifted_PhenomD_peak_anchor",
                "peak_time_correction": "LAL_ten_point_natural_cubic_spline",
                "peak_time_persistent_workspace_scaling": "O(states)",
                "peak_time_persistent_global_workspace_bytes_per_state": 8,
                "peak_time_thread_local_fp64_values": 36,
                "peak_time_compiler_resource_usage": "device_dependent",
                "raw_phase_restoration": "BBHx_phase_plus_state_anchor_and_linear_term",
                "state_convention_terms": "single_native_cuda_fp64_launch",
                "positive_frequency_cutoff_Mf": 0.2,
                "additional_frequency_sized_phase_grids": 0,
                "peak_time_correction_applied": True,
                "full_waveform_ready": True,
            }
        )
        return result

    def close(self) -> None:
        self.convention.close()
        self.peak_time.close()
        super().close()
