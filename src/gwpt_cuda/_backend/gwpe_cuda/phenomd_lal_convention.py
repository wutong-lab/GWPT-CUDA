"""Device-resident correction from BBHx's PhenomD time origin to LAL's.

BBHx 1.2.3 evaluates the reviewed IMRPhenomD ansatz, but its CUDA source uses
the derivative of the *connected* MRD phase as ``t0``.  LAL intentionally uses
``DPhiMRD`` before the linear C2MRD connection term.  The difference is exactly
C2MRD and therefore appears as a parameter-dependent, linear-in-frequency
phase.  This module reproduces that connection coefficient using array
operations so no proposal is copied to the CPU.

Equations and constants are transcribed from the BBHx commit recorded by the
installed 1.2.3 wheel (042501a) and reviewed LAL IMRPhenomD implementation.
"""
from __future__ import annotations

import numpy as np


PHI_FJOIN_INS = 0.018
EULER_GAMMA = 0.577215664901532860606512090082402431


def _fit(eta, chi, coefficients):
    """Evaluate the common PhenomD cubic-in-(chi-1), quadratic-in-eta fit."""
    xi = chi - 1.0
    eta2 = eta * eta
    a0, a1, b0, b1, b2, c0, c1, c2, d0, d1, d2 = coefficients
    return (
        a0 + a1 * eta
        + (b0 + b1 * eta + b2 * eta2) * xi
        + (c0 + c1 * eta + c2 * eta2) * xi**2
        + (d0 + d1 * eta + d2 * eta2) * xi**3
    )


_BETA1 = (97.89747327985583, -42.659730877489224,
          153.48421037904913, -1417.0620760768954, 2752.8614143665027,
          138.7406469558649, -1433.6585075135881, 2857.7418952430758,
          41.025109467376126, -423.680737974639, 850.3594335657173)
_BETA2 = (-3.282701958759534, -9.051384468245866,
          -12.415449742258042, 55.4716447709787, -106.05109938966335,
          -11.953044553690658, 76.80704618365418, -155.33172948098394,
          -3.4129261592393263, 25.572377569952536, -54.408036707740465)
_BETA3 = (-0.000025156429818799565, 0.000019750256942201327,
          -0.000018370671469295915, 0.000021886317041311973, 0.00008250240316860033,
          7.157371250566708e-6, -0.000055780000112270685, 0.00019142082884072178,
          5.447166261464217e-6, -0.00003220610095021982, 0.00007974016714984341)
_SIGMA1 = (2096.551999295543, 1463.7493168261553,
           1312.5493286098522, 18307.330017082117, -43534.1440746107,
           -833.2889543511114, 32047.31997183187, -108609.45037520859,
           452.25136398112204, 8353.439546391714, -44531.3250037322)
_SIGMA2 = (-10114.056472621156, -44631.01109458185,
           -6541.308761668722, -266959.23419307504, 686328.3229317984,
           3405.6372187679685, -437507.7208209015, 1.6318171307344697e6,
           -7462.648563007646, -114585.25177153319, 674402.4689098676)
_SIGMA3 = (22933.658273436497, 230960.00814979506,
           14961.083974183695, 1.1940181342318142e6, -3.1042239693052764e6,
           -3038.166617199259, 1.8720322849093592e6, -7.309145012085539e6,
           42738.22871475411, 467502.018616601, -3.064853498512499e6)
_SIGMA4 = (-14621.71522218357, -377812.8579387104,
           -9608.682631509726, -1.7108925257214056e6, 4.332924601416521e6,
           -22366.683262266528, -2.5019716386377467e6, 1.0274495902259542e7,
           -85360.30079034246, -570025.3441737515, 4.396844346849777e6)
_ALPHA1 = (43.31514709695348, 638.6332679188081,
           -32.85768747216059, 2415.8938269370315, -5766.875169379177,
           -61.85459307173841, 2953.967762459948, -8986.29057591497,
           -21.571435779762044, 981.2158224673428, -3239.5664895930286)
_ALPHA2 = (-0.07020209449091723, -0.16269798450687084,
           -0.1872514685185499, 1.138313650449945, -2.8334196304430046,
           -0.17137955686840617, 1.7197549338119527, -4.539717148261272,
           -0.049983437357548705, 0.6062072055948309, -1.682769616644546)
_ALPHA3 = (9.5988072383479, -397.05438595557433,
           16.202126189517813, -1574.8286986717037, 3600.3410843831093,
           27.092429659075467, -1786.482357315139, 5152.919378666511,
           11.175710130033895, -577.7999423177481, 1808.730762932043)
_ALPHA4 = (-0.02989487384493607, 1.4022106448583738,
           -0.07356049468633846, 0.8337006542278661, 0.2240008282397391,
           -0.055202870001177226, 0.5667186343606578, 0.7186931973380503,
           -0.015507437354325743, 0.15750322779277187, 0.21076815715176228)
_ALPHA5 = (0.9974408278363099, -0.007884449714907203,
           -0.059046901195591035, 1.3958712396764088, -4.516631601676276,
           -0.05585343136869692, 1.7516580039343603, -5.990208965347804,
           -0.017945336522161195, 0.5965097794825992, -2.0608879367971804)


def lal_c2mrd(mass1, mass2, chi1, chi2, fring, fdamp, xp=np):
    """Return LAL's dimensionless linear MRD phase connection coefficient."""
    mtotal = mass1 + mass2
    eta = mass1 * mass2 / mtotal**2
    m1m, m2m = mass1 / mtotal, mass2 / mtotal
    delta = (mass1 - mass2) / mtotal
    spin_l = m1m**2 * chi1 + m2m**2 * chi2
    delta_sigma_l = delta * (m2m * chi2 - m1m * chi1)
    chipn = 0.5 * (chi1 + chi2) * (1.0 - 76.0 * eta / 113.0) + 0.5 * xp.sqrt(
        xp.maximum(0.0, 1.0 - 4.0 * eta)
    ) * (chi1 - chi2)

    normal = 3.0 / (128.0 * eta)
    v0 = normal
    v1 = 0.0 * eta
    v2 = normal * (5.0 * (743.0 / 84.0 + 11.0 * eta) / 9.0)
    v3 = normal * (-16.0 * np.pi)
    v4 = normal * (5.0 * (3058.673 / 7.056 + 5429.0 * eta / 7.0 + 617.0 * eta**2) / 72.0)
    vlogv5 = normal * (5.0 / 3.0 * (7729.0 / 84.0 - 13.0 * eta) * np.pi)
    v6 = normal * (
        11583.231236531 / 4.694215680 - 640.0 * np.pi**2 / 3.0
        - 6848.0 * EULER_GAMMA / 21.0
        + eta * (-15737.765635 / 3.048192 + 2255.0 * np.pi**2 / 12.0)
        + eta**2 * 76055.0 / 1728.0 - eta**3 * 127825.0 / 1296.0
        - 6848.0 * np.log(4.0) / 21.0
    )
    vlogv6 = normal * (-6848.0 / 21.0)
    v7 = normal * np.pi * (
        77096675.0 / 254016.0 + 378515.0 * eta / 1512.0
        - 74045.0 * eta**2 / 756.0
    )

    # Black-hole quadrupole parameters are one.  The 3PN spin-spin term is
    # deliberately absent from v6: BBHx/LAL add it in TaylorF2 and then remove
    # the same term because it was not present when PhenomD was calibrated.
    spin_sigma = eta * (721.0 / 48.0 * chi1 * chi2 - 247.0 / 48.0 * chi1 * chi2)
    spin_sigma += (719.0 / 96.0 - 233.0 / 96.0) * m1m**2 * chi1**2
    spin_sigma += (719.0 / 96.0 - 233.0 / 96.0) * m2m**2 * chi2**2
    spin_gamma = (554345.0 / 1134.0 + 110.0 * eta / 9.0) * spin_l
    spin_gamma += (13915.0 / 84.0 - 10.0 * eta / 3.0) * delta_sigma_l
    v7 += normal * (
        (-8980424995.0 / 762048.0 + 6586595.0 * eta / 756.0 - 305.0 * eta**2 / 36.0) * spin_l
        - (170978035.0 / 48384.0 - 2876425.0 * eta / 672.0 - 4735.0 * eta**2 / 144.0) * delta_sigma_l
    )
    v6 += normal * np.pi * (3760.0 * spin_l + 1490.0 * delta_sigma_l) / 3.0
    vlogv5 += normal * (-3.0 * spin_gamma)
    v4 += normal * (-10.0 * spin_sigma)
    v3 += normal * (188.0 * spin_l / 3.0 + 25.0 * delta_sigma_l)

    f_ins = PHI_FJOIN_INS
    v = np.cbrt(np.pi * f_ins)
    logv = np.log(v)
    dphi_ins = (
        2.0 * v7 * v**7
        + (v6 + vlogv6 * (1.0 + logv)) * v**6
        + vlogv5 * v**5 - v4 * v**4 - 2.0 * v3 * v**3
        - 3.0 * v2 * v**2 - 4.0 * v1 * v - 5.0 * v0
    ) / (v**8 * 3.0 / np.pi)
    dphi_ins += (
        _fit(eta, chipn, _SIGMA1)
        + _fit(eta, chipn, _SIGMA2) * v / np.cbrt(np.pi)
        + _fit(eta, chipn, _SIGMA3) * v**2 / np.cbrt(np.pi)**2
        + _fit(eta, chipn, _SIGMA4) * v**3 / np.pi
    ) / eta

    beta1, beta2, beta3 = (
        _fit(eta, chipn, _BETA1), _fit(eta, chipn, _BETA2), _fit(eta, chipn, _BETA3)
    )
    dphi_int = lambda f: (beta1 + beta3 / f**4 + beta2 / f) / eta
    c2int = dphi_ins - dphi_int(f_ins)
    f_mrd = 0.5 * fring
    alpha1, alpha2, alpha3, alpha4, alpha5 = (
        _fit(eta, chipn, _ALPHA1), _fit(eta, chipn, _ALPHA2),
        _fit(eta, chipn, _ALPHA3), _fit(eta, chipn, _ALPHA4),
        _fit(eta, chipn, _ALPHA5),
    )
    dphi_mrd = (
        alpha1 + alpha2 / f_mrd**2 + alpha3 / xp.power(f_mrd, 0.25)
        + alpha4 / (fdamp * (1.0 + (f_mrd - alpha5 * fring)**2 / fdamp**2))
    ) / eta
    return c2int + dphi_int(f_mrd) - dphi_mrd


def lal_phenomd_raw_phase_anchor(
    mass1,
    mass2,
    chi1,
    chi2,
    fring,
    fdamp,
    f_peak,
    xp=np,
    *,
    evaluate_frequency=None,
):
    """Return the unshifted LAL PhenomD phase at ``f_peak``.

    BBHx 1.2.3 subtracts this state-only constant when it normalizes the
    aligned carrier at its amplitude peak.  IMRPhenomPv2 instead keeps the
    original PhenomD phase and interprets ``phic`` as the orbital phase at
    that peak.  Reconstructing the constant once per state therefore restores
    the LAL carrier without materializing another frequency-sized phase grid.

    Frequencies are dimensionless ``Mf`` quantities.  The expression follows
    the three connected PhenomD phase ansatzes and is array-module generic for
    independent NumPy checks and device-resident CuPy evaluation.
    """
    pi = np.pi
    total = mass1 + mass2
    eta = mass1 * mass2 / total**2
    m1m, m2m = mass1 / total, mass2 / total
    delta = (mass1 - mass2) / total
    spin_l = m1m**2 * chi1 + m2m**2 * chi2
    delta_sigma_l = delta * (m2m * chi2 - m1m * chi1)
    chipn = 0.5 * (chi1 + chi2) * (1.0 - 76.0 * eta / 113.0) + 0.5 * xp.sqrt(
        xp.maximum(0.0, 1.0 - 4.0 * eta)
    ) * (chi1 - chi2)

    normal = 3.0 / (128.0 * eta)
    v0 = normal
    v1 = 0.0 * eta
    v2 = normal * (5.0 * (743.0 / 84.0 + 11.0 * eta) / 9.0)
    v3 = normal * (-16.0 * pi)
    v4 = normal * (
        5.0 * (3058.673 / 7.056 + 5429.0 * eta / 7.0 + 617.0 * eta**2) / 72.0
    )
    v5 = normal * (5.0 / 9.0 * (7729.0 / 84.0 - 13.0 * eta) * pi)
    vlogv5 = normal * (5.0 / 3.0 * (7729.0 / 84.0 - 13.0 * eta) * pi)
    v6 = normal * (
        11583.231236531 / 4.694215680
        - 640.0 * pi**2 / 3.0
        - 6848.0 * EULER_GAMMA / 21.0
        + eta * (-15737.765635 / 3.048192 + 2255.0 * pi**2 / 12.0)
        + eta**2 * 76055.0 / 1728.0
        - eta**3 * 127825.0 / 1296.0
        - 6848.0 * xp.log(4.0) / 21.0
    )
    vlogv6 = normal * (-6848.0 / 21.0)
    v7 = normal * pi * (
        77096675.0 / 254016.0
        + 378515.0 * eta / 1512.0
        - 74045.0 * eta**2 / 756.0
    )

    spin_sigma = eta * (721.0 / 48.0 - 247.0 / 48.0) * chi1 * chi2
    spin_sigma += (719.0 / 96.0 - 233.0 / 96.0) * m1m**2 * chi1**2
    spin_sigma += (719.0 / 96.0 - 233.0 / 96.0) * m2m**2 * chi2**2
    spin_gamma = (
        (554345.0 / 1134.0 + 110.0 * eta / 9.0) * spin_l
        + (13915.0 / 84.0 - 10.0 * eta / 3.0) * delta_sigma_l
    )
    v7 += normal * (
        (
            -8980424995.0 / 762048.0
            + 6586595.0 * eta / 756.0
            - 305.0 * eta**2 / 36.0
        )
        * spin_l
        - (
            170978035.0 / 48384.0
            - 2876425.0 * eta / 672.0
            - 4735.0 * eta**2 / 144.0
        )
        * delta_sigma_l
    )
    v6 += normal * pi * (3760.0 * spin_l + 1490.0 * delta_sigma_l) / 3.0
    v5 += normal * (-spin_gamma)
    vlogv5 += normal * (-3.0 * spin_gamma)
    v4 += normal * (-10.0 * spin_sigma)
    v3 += normal * (188.0 * spin_l / 3.0 + 25.0 * delta_sigma_l)

    sigma1, sigma2, sigma3, sigma4 = (
        _fit(eta, chipn, coefficients)
        for coefficients in (_SIGMA1, _SIGMA2, _SIGMA3, _SIGMA4)
    )
    beta1, beta2, beta3 = (
        _fit(eta, chipn, coefficients)
        for coefficients in (_BETA1, _BETA2, _BETA3)
    )
    alpha1, alpha2, alpha3, alpha4, alpha5 = (
        _fit(eta, chipn, coefficients)
        for coefficients in (_ALPHA1, _ALPHA2, _ALPHA3, _ALPHA4, _ALPHA5)
    )

    def phi_inspiral(frequency):
        v = xp.cbrt(pi * frequency)
        logv = xp.log(v)
        return (
            v5
            - pi / 4.0
            + v7 * pi ** (2.0 / 3.0) * frequency ** (2.0 / 3.0)
            + (v6 + vlogv6 * logv) * pi ** (1.0 / 3.0) * frequency ** (1.0 / 3.0)
            + vlogv5 * logv
            + v4 * pi ** (-1.0 / 3.0) * frequency ** (-1.0 / 3.0)
            + v3 * pi ** (-2.0 / 3.0) * frequency ** (-2.0 / 3.0)
            + v2 / (pi * frequency)
            + v1 * pi ** (-4.0 / 3.0) * frequency ** (-4.0 / 3.0)
            + v0 * pi ** (-5.0 / 3.0) * frequency ** (-5.0 / 3.0)
            + (
                sigma1 * frequency
                + 0.75 * sigma2 * frequency ** (4.0 / 3.0)
                + 0.6 * sigma3 * frequency ** (5.0 / 3.0)
                + 0.5 * sigma4 * frequency**2
            )
            / eta
        )

    def phi_intermediate(frequency):
        return beta1 * frequency - beta3 / (3.0 * frequency**3) + beta2 * xp.log(
            frequency
        )

    def phi_mrd(frequency):
        return (
            -alpha2 / frequency
            + (4.0 / 3.0) * alpha3 * frequency ** 0.75
            + alpha1 * frequency
            + alpha4 * xp.arctan((frequency - alpha5 * fring) / fdamp)
        )

    f_ins = PHI_FJOIN_INS
    f_mrd = 0.5 * fring
    v = xp.cbrt(pi * f_ins)
    logv = xp.log(v)
    dphi_ins = (
        2.0 * v7 * v**7
        + (v6 + vlogv6 * (1.0 + logv)) * v**6
        + vlogv5 * v**5
        - v4 * v**4
        - 2.0 * v3 * v**3
        - 3.0 * v2 * v**2
        - 4.0 * v1 * v
        - 5.0 * v0
    ) / (v**8 * 3.0 / pi)
    dphi_ins += (
        sigma1
        + sigma2 * v / np.cbrt(pi)
        + sigma3 * v**2 / np.cbrt(pi) ** 2
        + sigma4 * v**3 / pi
    ) / eta
    dphi_int_ins = (beta1 + beta3 / f_ins**4 + beta2 / f_ins) / eta
    c2int = dphi_ins - dphi_int_ins
    c2mrd = lal_c2mrd(mass1, mass2, chi1, chi2, fring, fdamp, xp=xp)

    c1int = phi_inspiral(f_ins) - phi_intermediate(f_ins) / eta - c2int * f_ins
    c1mrd = (
        phi_intermediate(f_mrd) / eta
        + c1int
        + c2int * f_mrd
        - phi_mrd(f_mrd) / eta
        - c2mrd * f_mrd
    )
    target = f_peak if evaluate_frequency is None else evaluate_frequency
    inspiral = phi_inspiral(target)
    intermediate = phi_intermediate(target) / eta + c1int + c2int * target
    merger_ringdown = phi_mrd(target) / eta + c1mrd + c2mrd * target
    return xp.where(
        target < f_ins,
        inspiral,
        xp.where(target >= f_mrd, merger_ringdown, intermediate),
    )


def lal_pv2_peak_time_correction(
    mass1,
    mass2,
    chi1,
    chi2,
    fring,
    fdamp,
    c2mrd,
    xp=np,
    *,
    mtsun=4.925490947641267e-6,
):
    """Reproduce the LAL Pv2 ten-point natural-spline peak-time shift.

    The fixed grid always lies in the PhenomD merger-ringdown phase region.
    Constants can therefore be omitted, while the linear ``C2MRD`` term must
    be retained.  The spline is solved in dimensionless ``Mf`` and converted
    to seconds only once at the end.  Storage is ``O(10 * states)`` and never
    scales with the requested waveform frequency grid.
    """
    total = mass1 + mass2
    eta = mass1 * mass2 / total**2
    chipn = 0.5 * (chi1 + chi2) * (1.0 - 76.0 * eta / 113.0) + 0.5 * xp.sqrt(
        xp.maximum(0.0, 1.0 - 4.0 * eta)
    ) * (chi1 - chi2)
    alpha1, alpha2, alpha3, alpha4, alpha5 = (
        _fit(eta, chipn, coefficients)
        for coefficients in (_ALPHA1, _ALPHA2, _ALPHA3, _ALPHA4, _ALPHA5)
    )
    start = 0.8 * fring
    stop = xp.minimum(1.2 * fring, 0.3)
    step = (stop - start) / 9.0

    x = xp.stack([start + index * step for index in range(10)], axis=0)
    phi_mrd = (
        -alpha2[None, :] / x
        + (4.0 / 3.0) * alpha3[None, :] * x**0.75
        + alpha1[None, :] * x
        + alpha4[None, :]
        * xp.arctan((x - alpha5[None, :] * fring[None, :]) / fdamp[None, :])
    )
    y = -(phi_mrd / eta[None, :] + c2mrd[None, :] * x)

    # Natural cubic spline.  Dividing each interior equation by the uniform
    # step gives M[i-1] + 4 M[i] + M[i+1] = 6*d2(y)/step**2.
    rhs = 6.0 * (y[2:] - 2.0 * y[1:-1] + y[:-2]) / step[None, :] ** 2
    diagonal = []
    solved_rhs = []
    for index in range(8):
        if index == 0:
            diagonal.append(4.0)
            solved_rhs.append(rhs[index])
        else:
            factor = 1.0 / diagonal[index - 1]
            diagonal.append(4.0 - factor)
            solved_rhs.append(rhs[index] - factor * solved_rhs[index - 1])
    interior = [None] * 8
    interior[-1] = solved_rhs[-1] / diagonal[-1]
    for index in range(6, -1, -1):
        interior[index] = (solved_rhs[index] - interior[index + 1]) / diagonal[index]
    zeros = xp.zeros_like(fring)
    second = xp.stack([zeros, *interior, zeros], axis=0)

    interval = xp.clip(xp.floor((fring - start) / step).astype(np.int32), 0, 8)
    columns = xp.arange(int(fring.size), dtype=np.int32)
    y0 = y[interval, columns]
    y1 = y[interval + 1, columns]
    m0 = second[interval, columns]
    m1 = second[interval + 1, columns]
    x0 = start + interval * step
    left = fring - x0
    right = step - left
    derivative_mf = (
        -m0 * right**2 / (2.0 * step)
        + m1 * left**2 / (2.0 * step)
        + (y1 - y0) / step
        - step * (m1 - m0) / 6.0
    )
    return total * mtsun * derivative_mf / (2.0 * np.pi)


def _cuda_fit_call(coefficients):
    return "fit11(eta, chipn, " + ", ".join(f"{value:.17g}" for value in coefficients) + ")"


def build_cuda_c2mrd_kernel(cp):
    """Build a single fused elementwise kernel; inputs and output are FP64."""
    operation = f"""
    const double pi = 3.141592653589793238462643383279502884;
    const double mtotal = mass1 + mass2;
    const double eta = mass1 * mass2 / (mtotal * mtotal);
    const double m1m = mass1 / mtotal;
    const double m2m = mass2 / mtotal;
    const double delta = (mass1 - mass2) / mtotal;
    const double spin_l = m1m*m1m*chi1 + m2m*m2m*chi2;
    const double delta_sigma_l = delta * (m2m*chi2 - m1m*chi1);
    const double chipn = 0.5*(chi1+chi2)*(1.0-76.0*eta/113.0)
        + 0.5*sqrt(fmax(0.0,1.0-4.0*eta))*(chi1-chi2);
    const double normal = 3.0/(128.0*eta);
    const double v0 = normal;
    const double v2 = normal*(5.0*(743.0/84.0+11.0*eta)/9.0);
    double v3 = normal*(-16.0*pi);
    double v4 = normal*(5.0*(3058.673/7.056+5429.0*eta/7.0+617.0*eta*eta)/72.0);
    double vlogv5 = normal*(5.0/3.0*(7729.0/84.0-13.0*eta)*pi);
    double v6 = normal*(11583.231236531/4.694215680-640.0*pi*pi/3.0
        -6848.0*0.577215664901532860606512090082402431/21.0
        +eta*(-15737.765635/3.048192+2255.0*pi*pi/12.0)
        +eta*eta*76055.0/1728.0-eta*eta*eta*127825.0/1296.0
        -6848.0*log(4.0)/21.0);
    const double vlogv6 = normal*(-6848.0/21.0);
    double v7 = normal*pi*(77096675.0/254016.0+378515.0*eta/1512.0
        -74045.0*eta*eta/756.0);
    double spin_sigma = eta*(721.0/48.0-247.0/48.0)*chi1*chi2;
    spin_sigma += (719.0/96.0-233.0/96.0)*m1m*m1m*chi1*chi1;
    spin_sigma += (719.0/96.0-233.0/96.0)*m2m*m2m*chi2*chi2;
    const double spin_gamma = (554345.0/1134.0+110.0*eta/9.0)*spin_l
        +(13915.0/84.0-10.0*eta/3.0)*delta_sigma_l;
    v7 += normal*((-8980424995.0/762048.0+6586595.0*eta/756.0
        -305.0*eta*eta/36.0)*spin_l-(170978035.0/48384.0
        -2876425.0*eta/672.0-4735.0*eta*eta/144.0)*delta_sigma_l);
    v6 += normal*pi*(3760.0*spin_l+1490.0*delta_sigma_l)/3.0;
    vlogv5 += normal*(-3.0*spin_gamma);
    v4 += normal*(-10.0*spin_sigma);
    v3 += normal*(188.0*spin_l/3.0+25.0*delta_sigma_l);
    const double fins = 0.018;
    const double v = cbrt(pi*fins);
    const double logv = log(v);
    double dphi_ins = (2.0*v7*pow(v,7.0)
        +(v6+vlogv6*(1.0+logv))*pow(v,6.0)+vlogv5*pow(v,5.0)
        -v4*pow(v,4.0)-2.0*v3*pow(v,3.0)-3.0*v2*v*v-5.0*v0)
        /(pow(v,8.0)*3.0/pi);
    const double sigma1 = {_cuda_fit_call(_SIGMA1)};
    const double sigma2 = {_cuda_fit_call(_SIGMA2)};
    const double sigma3 = {_cuda_fit_call(_SIGMA3)};
    const double sigma4 = {_cuda_fit_call(_SIGMA4)};
    dphi_ins += (sigma1+sigma2*v/cbrt(pi)+sigma3*v*v/pow(cbrt(pi),2.0)
        +sigma4*pow(v,3.0)/pi)/eta;
    const double beta1 = {_cuda_fit_call(_BETA1)};
    const double beta2 = {_cuda_fit_call(_BETA2)};
    const double beta3 = {_cuda_fit_call(_BETA3)};
    const double dphi_int_ins = (beta1+beta3/pow(fins,4.0)+beta2/fins)/eta;
    const double c2int = dphi_ins-dphi_int_ins;
    const double fmrd = 0.5*fring;
    const double dphi_int_mrd = (beta1+beta3/pow(fmrd,4.0)+beta2/fmrd)/eta;
    const double alpha1 = {_cuda_fit_call(_ALPHA1)};
    const double alpha2 = {_cuda_fit_call(_ALPHA2)};
    const double alpha3 = {_cuda_fit_call(_ALPHA3)};
    const double alpha4 = {_cuda_fit_call(_ALPHA4)};
    const double alpha5 = {_cuda_fit_call(_ALPHA5)};
    const double dphi_mrd = (alpha1+alpha2/(fmrd*fmrd)+alpha3/pow(fmrd,0.25)
        +alpha4/(fdamp*(1.0+(fmrd-alpha5*fring)*(fmrd-alpha5*fring)
        /(fdamp*fdamp))))/eta;
    c2mrd = c2int+dphi_int_mrd-dphi_mrd;
    """
    preamble = r"""
    __device__ __forceinline__ double fit11(
        const double eta, const double chi,
        const double a0, const double a1,
        const double b0, const double b1, const double b2,
        const double c0, const double c1, const double c2,
        const double d0, const double d1, const double d2) {
        const double xi = chi-1.0;
        const double eta2 = eta*eta;
        return a0+a1*eta+(b0+b1*eta+b2*eta2)*xi
            +(c0+c1*eta+c2*eta2)*xi*xi
            +(d0+d1*eta+d2*eta2)*xi*xi*xi;
    }
    """
    return cp.ElementwiseKernel(
        "float64 mass1, float64 mass2, float64 chi1, float64 chi2, float64 fring, float64 fdamp",
        "float64 c2mrd", operation, "lal_phenomd_c2mrd_fp64", preamble=preamble,
    )


def build_cuda_peak_time_kernel(cp):
    """Build the state-parallel Pv2 ten-point peak-time spline kernel.

    The ten abscissae, phase samples and tridiagonal solve live in thread-local
    storage.  Production therefore writes only one FP64 correction per state
    instead of materializing global ``[10, states]`` work arrays.
    """

    source = fr'''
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

    extern "C" __global__ void lal_pv2_peak_time_fp64(
        const double* __restrict__ mass1,
        const double* __restrict__ mass2,
        const double* __restrict__ chi1,
        const double* __restrict__ chi2,
        const double* __restrict__ fring,
        const double* __restrict__ fdamp,
        const double* __restrict__ c2mrd,
        const int states,
        const double mtsun,
        double* __restrict__ correction_seconds)
    {{
        const int state = blockIdx.x * blockDim.x + threadIdx.x;
        if (state >= states) return;
        const double total = mass1[state] + mass2[state];
        const double eta = mass1[state] * mass2[state] / (total * total);
        const double chipn = 0.5 * (chi1[state] + chi2[state])
            * (1.0 - 76.0 * eta / 113.0)
            + 0.5 * sqrt(fmax(0.0, 1.0 - 4.0 * eta))
            * (chi1[state] - chi2[state]);
        const double alpha1 = {_cuda_fit_call(_ALPHA1)};
        const double alpha2 = {_cuda_fit_call(_ALPHA2)};
        const double alpha3 = {_cuda_fit_call(_ALPHA3)};
        const double alpha4 = {_cuda_fit_call(_ALPHA4)};
        const double alpha5 = {_cuda_fit_call(_ALPHA5)};
        const double ring = fring[state];
        const double damp = fdamp[state];
        const double start = 0.8 * ring;
        const double stop = fmin(1.2 * ring, 0.3);
        const double step = (stop - start) / 9.0;
        double y[10];
        for (int index = 0; index < 10; ++index) {{
            const double frequency = start + ((double)index) * step;
            const double phi_mrd = -alpha2 / frequency
                + (4.0 / 3.0) * alpha3 * pow(frequency, 0.75)
                + alpha1 * frequency
                + alpha4 * atan((frequency - alpha5 * ring) / damp);
            y[index] = -(phi_mrd / eta + c2mrd[state] * frequency);
        }}
        double diagonal[8];
        double solved_rhs[8];
        for (int index = 0; index < 8; ++index) {{
            const double rhs = 6.0
                * (y[index + 2] - 2.0 * y[index + 1] + y[index])
                / (step * step);
            if (index == 0) {{
                diagonal[index] = 4.0;
                solved_rhs[index] = rhs;
            }} else {{
                const double factor = 1.0 / diagonal[index - 1];
                diagonal[index] = 4.0 - factor;
                solved_rhs[index] = rhs - factor * solved_rhs[index - 1];
            }}
        }}
        double second[10];
        second[0] = 0.0;
        second[9] = 0.0;
        second[8] = solved_rhs[7] / diagonal[7];
        for (int index = 6; index >= 0; --index)
            second[index + 1] = (
                solved_rhs[index] - second[index + 2]) / diagonal[index];
        int interval = (int)floor((ring - start) / step);
        interval = interval < 0 ? 0 : (interval > 8 ? 8 : interval);
        const double x0 = start + ((double)interval) * step;
        const double left = ring - x0;
        const double right = step - left;
        const double m0 = second[interval];
        const double m1 = second[interval + 1];
        const double derivative_mf = -m0 * right * right / (2.0 * step)
            + m1 * left * left / (2.0 * step)
            + (y[interval + 1] - y[interval]) / step
            - step * (m1 - m0) / 6.0;
        correction_seconds[state] = total * mtsun * derivative_mf
            / (2.0 * 3.141592653589793238462643383279502884);
    }}
    '''
    return cp.RawKernel(
        source,
        "lal_pv2_peak_time_fp64",
        options=("--std=c++11", "--fmad=false"),
        backend="nvrtc",
    )
