"""Waveform metadata and the parameter order of the prepared-event interface.

The portable interface replaces L1_time_offset with geocent_time_offset.
"""
from __future__ import annotations

CANONICAL_PARAMETERS = (
    ("chirp_mass", "detector-frame chirp mass [Msun]"),
    ("mass_ratio", "m2/m1, 0 < q <= 1"),
    ("a_1", "dimensionless spin magnitude 1"),
    ("a_2", "dimensionless spin magnitude 2"),
    ("tilt_1", "spin tilt angle 1 [rad]"),
    ("tilt_2", "spin tilt angle 2 [rad]"),
    ("phi_12", "azimuthal spin angle 1 [rad]"),
    ("phi_jl", "azimuthal spin angle 2 [rad]"),
    ("theta_jn", "inclination angle [rad]"),
    ("phase", "coalescence phase [rad]"),
    ("luminosity_distance", "luminosity distance [Mpc]"),
    ("L1_time_offset", "L1 arrival relative to trigger [s]"),
    ("ra", "right ascension [rad]"),
    ("dec", "declination [rad]"),
    ("psi", "polarization angle [rad]"),
)

ALIASES = {
    "mchirp": "chirp_mass", "mc": "chirp_mass", "chirp": "chirp_mass",
    "q": "mass_ratio", "m2/m1": "mass_ratio",
    "chi1": "a_1", "a1": "a_1", "spin1": "a_1",
    "chi2": "a_2", "a2": "a_2", "spin2": "a_2",
    "theta1": "tilt_1", "tilt1": "tilt_1", "s1_theta": "tilt_1",
    "theta2": "tilt_2", "tilt2": "tilt_2", "s2_theta": "tilt_2",
    "phi12": "phi_12", "phijl": "phi_jl",
    "inclination": "theta_jn", "iota": "theta_jn", "theta": "theta_jn",
    "phic": "phase", "phi_c": "phase", "coa_phase": "phase",
    "distance": "luminosity_distance", "dl": "luminosity_distance",
    "dist": "luminosity_distance", "d_l": "luminosity_distance",
    "tc": "L1_time_offset", "time_offset": "L1_time_offset",
    "right_ascension": "ra", "declination": "dec", "polarization": "psi",
}

# The portable aligned-spin adapters use projected aligned components
# and take theta_jn as inclination. Source column order is fixed.
EVENT_WAVEFORM_PARAMETERS = tuple(name for name, _ in CANONICAL_PARAMETERS[:11])
WAVEFORMS = {
    "IMRPhenomXPHM": {
        "lal": "IMRPhenomXPHM", "family": "precessing_bbh_hm",
        "precession": True, "higher_modes": True, "aligned_only": False,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "SpinTaylor-320 precession + higher modes; LAL or native CUDA",
    },
    "IMRPhenomXP": {
        "lal": "IMRPhenomXP", "family": "precessing_bbh",
        "precession": True, "higher_modes": False, "aligned_only": False,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "PhenomX precession, no higher modes",
    },
    "IMRPhenomPv2": {
        "lal": "IMRPhenomPv2", "family": "precessing_bbh",
        "precession": True, "higher_modes": False, "aligned_only": False,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "IMRPhenomPv2 precession; choose the CPU backend beyond the CUDA limit of 18:1",
    },
    "IMRPhenomXAS": {
        "lal": "IMRPhenomXAS", "family": "aligned_bbh",
        "precession": False, "higher_modes": False, "aligned_only": True,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "aligned spins; native CUDA 22-mode kernel (step 4)",
    },
    "IMRPhenomD": {
        "lal": "IMRPhenomD", "family": "aligned_bbh",
        "precession": False, "higher_modes": False, "aligned_only": True,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "aligned spins; native CUDA at 20 Hz, LAL at other reference frequencies",
    },
    "IMRPhenomXHM": {
        "lal": "IMRPhenomXHM", "family": "aligned_bbh_hm",
        "precession": False, "higher_modes": True, "aligned_only": True,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "aligned spins + higher modes",
    },
    "IMRPhenomHM": {
        "lal": "IMRPhenomHM", "family": "aligned_bbh_hm",
        "precession": False, "higher_modes": True, "aligned_only": True,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "aligned spins + higher modes (IMRPhenomHM)",
    },
    "TaylorF2": {
        "lal": "TaylorF2", "family": "aligned_bns_inspiral",
        "precession": False, "higher_modes": False, "aligned_only": True,
        "native_cuda": True,
        "params": EVENT_WAVEFORM_PARAMETERS,
        "notes": "Inspiral; 1-3 solar masses per component, |chi_z| <= 0.05, zero tidal deformabilities",
    },
}


def resolve_parameter(name: str) -> str:
    key = str(name).strip()
    if key in dict(CANONICAL_PARAMETERS):
        return key
    low = key.lower()
    for canon, _ in CANONICAL_PARAMETERS:
        if low == canon:
            return canon
    if low in ALIASES:
        return ALIASES[low]
    raise KeyError(
        "unknown parameter %r; canonical names: %s; aliases: %s"
        % (name, ", ".join(k for k, _ in CANONICAL_PARAMETERS), ", ".join(sorted(ALIASES)))
    )


def parameter_index(name: str) -> int:
    canon = resolve_parameter(name)
    return [k for k, _ in CANONICAL_PARAMETERS].index(canon)


def get_waveform(name: str) -> dict:
    key = str(name).strip()
    if key in WAVEFORMS:
        return dict(WAVEFORMS[key], name=key)
    low = key.lower()
    for wname, info in WAVEFORMS.items():
        if low in (wname.lower(), info["lal"].lower()):
            return dict(info, name=wname)
    raise KeyError(
        "unknown waveform %r; choose one of: %s" % (name, ", ".join(WAVEFORMS))
    )


def list_waveforms() -> list[dict]:
    return [dict(info, name=name) for name, info in WAVEFORMS.items()]
