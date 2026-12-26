"""A self-contained binary black hole injection using LAL detector geometry."""
from dataclasses import astuple, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from gwpt_cuda._backend.generic_model import write, sha
from gwpt_cuda.hybrid_common import cpu_waveform_single, _lal_setup
from .api import prepare


@dataclass(frozen=True)
class Binary:
    """Detector-frame masses in solar units, distance in Mpc and angles in radians."""
    chirp_mass: float = 30.0
    mass_ratio: float = 0.8
    a_1: float = 0.35
    a_2: float = 0.2
    tilt_1: float = 1.0
    tilt_2: float = 1.5
    phi_12: float = 1.2
    phi_jl: float = 2.1
    theta_jn: float = 0.9
    phase: float = 0.7
    luminosity_distance: float = 600.0
    l1_time_offset: float = 0.0
    ra: float = 1.8
    dec: float = -0.35
    psi: float = 0.6


def _signal(s, f, start, trigger):
    import lal
    import lalsimulation as sim

    q = s.mass_ratio
    m1 = s.chirp_mass * (1 + q)**0.2 * q**(-0.6)
    m2 = m1 * q
    inc, *spins = sim.SimInspiralTransformPrecessingNewInitialConditions(
        s.theta_jn, s.phi_jl, s.tilt_1, s.tilt_2, s.phi_12, s.a_1, s.a_2,
        m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 20.0, s.phase)
    raw = [m1, m2, *spins, s.luminosity_distance, inc, s.phase]
    hp, hc = cpu_waveform_single(raw, setup=_lal_setup(f))
    db = {d.frDetector.prefix: d for d in lal.CachedDetectors}
    pos = np.array([db[k].location for k in ("H1", "L1")], dtype=float)
    response = np.array([db[k].response for k in ("H1", "L1")], dtype=float)

    # The sampler uses L1 arrival time. Solve for geocenter time before projection.
    arrival = trigger + s.l1_time_offset
    geo = arrival
    for _ in range(4):
        geo = arrival - lal.TimeDelayFromEarthCenter(pos[1], s.ra, s.dec, lal.LIGOTimeGPS(geo))
    gps = lal.LIGOTimeGPS(geo)
    gmst = lal.GreenwichMeanSiderealTime(gps)
    strain = []
    for site, tensor in zip(pos, response):
        fp, fc = lal.ComputeDetAMResponse(tensor, s.ra, s.dec, s.psi, gmst)
        dt = geo - start + lal.TimeDelayFromEarthCenter(site, s.ra, s.dec, gps)
        strain.append((fp * hp + fc * hc) * np.exp((-2j * np.pi * dt) * f))
    return np.array(strain), pos, response


def inject(out, *, source=Binary(), noise_seed=None):
    """Create a new H1/L1 event. Return its manifest. No CUDA device is required."""
    import lal
    import lalsimulation as sim

    if not isinstance(source, Binary):
        raise TypeError("source must be a gwpt.Binary")
    if noise_seed is not None and (type(noise_seed) is not int or not 0 <= noise_seed < 2**63):
        raise ValueError("noise_seed must be a nonnegative integer below 2**63")
    pi = np.pi
    bounds = [[25., 35.], [.25, 1.], [0., .99], [0., .99], [0., pi], [0., pi],
              [0., 2*pi], [0., 2*pi], [0., pi], [0., 2*pi], [10., 10000.],
              [-.1, .1], [0., 2*pi], [-pi/2, pi/2], [0., pi]]
    for field, x, (lo, hi) in zip(Binary.__annotations__, astuple(source), bounds):
        if not lo <= x <= hi:
            raise ValueError(f"{field} must be in [{lo}, {hi}] for this injection")
    duration, trigger = 8., 1400000000.
    start = trigger - 6.
    freq = np.arange(160, 3585, dtype=float) / duration
    strain, pos, response = _signal(source, freq, start, trigger)
    psd = np.tile([sim.SimNoisePSDaLIGOZeroDetHighPower(float(v)) for v in freq], (2, 1))
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        real, imag = rng.standard_normal((2, *psd.shape))
        strain += np.sqrt(psd * duration / 4) * (real + 1j * imag)
    # Ten cubic-spline nodes each for amplitude and phase per detector.
    log_f = np.log(freq)
    basis = CubicSpline(np.linspace(log_f[0], log_f[-1], 10), np.eye(10))(log_f).T
    names = [f"{site}_{kind}_{i}" for site in ("H1", "L1")
             for kind in ("amplitude", "phase") for i in range(10)]
    dist = np.geomspace(*bounds[10], 4097)
    density = dist**2
    density /= np.sum(np.diff(dist) * (density[1:] + density[:-1]) / 2)
    safe = np.mean(bounds, axis=1)
    safe[10] = 500.
    with TemporaryDirectory() as temp:
        npz, meta = Path(temp) / "signal.npz", Path(temp) / "signal.json"
        np.savez(npz, frequency=freq, strain=strain, psd=psd, mask=np.ones_like(psd),
                 response=response, location=pos, calibration_mean=np.zeros(40),
                 calibration_sigma=np.full(40, .01), calibration_names=np.array(names),
                 calibration_basis=np.stack([basis, basis]), distance_grid=dist,
                 distance_density=density, start_time=start, trigger_time=trigger,
                 gmst_trigger=lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(trigger)))
        write(meta, dict(event="synthetic-bbh", model="IMRPhenomXPHM-SpinTaylor",
                         detectors=["H1", "L1"], time_reference="L1", trigger_time=trigger,
                         start_time=start, duration=duration, waveform_minimum_frequency=20.,
                         reference_frequency=20., frequency_bins=len(freq), source_bounds=bounds,
                         safe_physical_point=safe.tolist(), prepared_input_sha256=sha(npz),
                         mass_ratio_normalizer=quad(lambda q: (1+q)**.4 * q**(-1.2), *bounds[1])[0],
                         distance_prior="uniform_volume", noise_seed=noise_seed))
        return prepare(npz, meta, out)
