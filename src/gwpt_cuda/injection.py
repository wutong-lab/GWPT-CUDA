"""CPU waveforms, detector projections and synthetic observations."""

import numpy as np
import lal
import lalsimulation as sim

from . import observation as obs
from .detectors import ET, HLVK, parse
from .hybrid_common import cpu_waveform_single, _lal_setup
from .waveforms_registry import get_waveform


def raw(x, model):
    mc, q = x[:2]
    m1 = mc * (1 + q) ** 0.2 * q ** (-0.6)
    m2 = q * m1
    if get_waveform(model)["aligned_only"]:
        # Aligned inference samples the projected isotropic-spin prior.
        # In-plane spin azimuths are nuisance coordinates, inclination is theta_jn.
        inc = x[8]
        spin = [0.0, 0.0, x[2] * np.cos(x[4]), 0.0, 0.0, x[3] * np.cos(x[5])]
    else:
        inc, *spin = sim.SimInspiralTransformPrecessingNewInitialConditions(
            x[8], x[7], x[4], x[5], x[6], x[2], x[3], m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 20.0, x[9]
        )
    return [m1, m2, *spin, x[10], inc, x[9]]


def polarizations(x, f, model):
    w = get_waveform(model)
    from contextlib import nullcontext
    from threadpoolctl import threadpool_limits

    # XP can use an OpenMP frequency loop even after LAL was imported in a notebook.
    guard = threadpool_limits(limits=1, user_api="openmp") if model == "IMRPhenomXP" else nullcontext()
    with guard:
        h = cpu_waveform_single(raw(x, model), _lal_setup(f, model), model, w["aligned_only"])
    obs.require(np.isfinite(h).all() and np.any(h != 0), "invalid or empty waveform")
    return h


def response(p, location, response, trigger, start):
    """Direct LAL antenna factors and geocentric arrival delay for stored tensors."""
    time = float(trigger + p[11])
    gps = lal.LIGOTimeGPS(time)
    ra, dec, psi = p[12:15]
    gmst = lal.GreenwichMeanSiderealTime(gps)
    return np.array(
        [
            [
                *lal.ComputeDetAMResponse(r, ra, dec, psi, gmst),
                time - start + lal.TimeDelayFromEarthCenter(site, ra, dec, gps),
            ]
            for site, r in zip(location, response, strict=True)
        ]
    )


def project(p, data, model, *, native=False):
    f = data["frequency"]
    if native:
        from .device import cuda
        from .wave_backend import Native, check_grid

        check_grid(model, f, p[1])
        cp = cuda()
        workspace = Native(cp, model, cp.asarray(f))
        try:
            hp, hc = cp.asnumpy(workspace.evaluate(cp.asarray(p[None, :]))[0])
        finally:
            workspace.close()
    else:
        hp, hc = polarizations(p, f, model)
    g = response(p, data["location"], data["response"], data["trigger_time"], data["start_time"])
    return (g[:, 0, None] * hp + g[:, 1, None] * hc) * np.exp(-2j * np.pi * g[:, 2, None] * f)


def psds(c):
    """Built-in LAL design curves for demos. Never substitute these for measured data."""
    f = obs.grid(c)
    live = obs.band(c)
    p = np.zeros(live.shape)
    curves = {
        "H1": sim.SimNoisePSDaLIGOZeroDetHighPower,
        "L1": sim.SimNoisePSDaLIGOZeroDetHighPower,
        "K1": sim.SimNoisePSDKAGRA,
        "V1": sim.SimNoisePSDAdvVirgo,
    }
    et = None
    for i, k in enumerate(parse(c["detectors"])):
        on = live[i]
        if k in ET:
            if et is None:
                idx = np.rint(f * c["duration"]).astype(int)
                series = lal.CreateREAL8FrequencySeries(
                    "ET",
                    lal.LIGOTimeGPS(0),
                    0.0,
                    1.0 / c["duration"],
                    lal.DimensionlessUnit,
                    int(idx[-1] + 2),
                )
                sim.SimNoisePSDEinsteinTelescopeP1600143(series, float(f[0]))
                et = series.data.data[idx].copy()
            p[i, on] = et[on]
        else:
            p[i, on] = [curves[k](v) for v in f[on]]
    obs.require(np.isfinite(p[live]).all() and (p[live] > 0).all(), "invalid design PSD in band")
    return p


def bilby_signal(c, x):
    """Use Bilby's own frequency-sequence waveform and detector implementations."""
    import bilby
    from bilby.gw.detector import get_empty_interferometer as get

    m1, m2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(*x[:2])
    f = obs.grid(c)
    hp = bilby.gw.source.binary_black_hole_frequency_sequence(
        frequency_array=f,
        frequencies=f,
        mass_1=m1,
        mass_2=m2,
        luminosity_distance=x[10],
        theta_jn=x[8],
        a_1=x[2],
        a_2=x[3],
        tilt_1=x[4],
        tilt_2=x[5],
        phi_12=x[6],
        phi_jl=x[7],
        phase=x[9],
        waveform_approximant="IMRPhenomXPHM",
        reference_frequency=20.0,
        PhenomXPrecVersion=320,
        PhenomXPFinalSpinMod=2,
        PhenomXHMReleaseVersion=122022,
        PhenomXHMThresholdMband=0.0,
        PhenomXPHMThresholdMband=0.0,
    )
    pars = dict(geocent_time=c["trigger_time"] + x[11], ra=x[12], dec=x[13], psi=x[14])
    detectors = dict(zip(ET, get("ET"), strict=True))
    data = []
    for k in parse(c["detectors"]):
        d = detectors[k] if k in ET else get(k)
        d.set_strain_data_from_zero_noise(
            sampling_frequency=2 * c["f_max"], duration=c["duration"], start_time=c["start_time"]
        )
        data.append(d.get_detector_response(hp, pars, frequencies=f))
    return np.asarray(data)


def inject(spec, source, *, waveform="IMRPhenomXPHM", noise_seed=None, engine="lal"):
    """Return a portable observation. Truth is intentionally excluded from the output."""
    c = obs.event(spec)
    name = obs.waveform(waveform)
    obs.require(engine in ("lal", "bilby", "cuda"), "expected injection engine lal, bilby or cuda")
    x = obs.source_vector(source, c)
    inputs = {**obs.metadata(c), **obs.geometry_arrays(c)}
    if engine == "bilby":
        obs.require(
            c["geometry"] == "bilby-native" and name == "IMRPhenomXPHM",
            "Bilby demo requires bilby-native geometry and IMRPhenomXPHM",
        )
        h = bilby_signal(c, x)
    else:
        h = project(x, inputs, name, native=engine == "cuda")
    p = psds(c)
    live = obs.band(c)
    strain = np.where(live, h, 0.0)
    if noise_seed is not None:
        obs.require(type(noise_seed) is int and 0 <= noise_seed < 2**63, "invalid noise seed")
        for i, k in enumerate(inputs["channels"]):
            rng = np.random.default_rng([noise_seed, (ET + HLVK).index(k)])
            on = live[i]
            a, b = rng.normal(size=(2, int(on.sum())))
            strain[i, on] += np.sqrt(c["duration"] * p[i, on] / 4.0) * (a + 1j * b)
    return obs.pack(
        c,
        dict(**inputs, strain=strain, psd=p),
        origin=dict(
            kind="simulation",
            waveform=name,
            engine=engine,
            noise_seed=noise_seed,
            psd="LAL design curves",
        ),
    )


def residual(data, source, model):
    c = obs.describe(data)["event"]
    x = obs.source_vector(source, c)
    obs.require(np.all(data["calibration_mean"] == 0), "expected unity injected calibration")
    h = project(x, data, model)
    norm = lambda z: np.sqrt(
        4.0 / c["duration"] * np.sum(abs(z) ** 2 * data["inverse_psd"], axis=1)
    )
    s = norm(h)
    e = norm(h - data["strain"])
    return dict(
        optimal_snr=float(np.linalg.norm(s)),
        residual_snr=float(np.linalg.norm(e)),
        relative_error=(e / np.maximum(s, 1.0e-100)).tolist(),
    )
