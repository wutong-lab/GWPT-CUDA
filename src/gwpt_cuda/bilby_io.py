"""Import detector objects from a live Bilby analysis, without pickling them."""

import numpy as np
from .detectors import parse
from . import observation as obs


def from_interferometers(ifos, event, *, calibration=None, distance_prior=None):
    """Pack Bilby interferometers containing detector strain, preserving the actual geometry.

    Each input must already contain the desired data, including any injection and noise.
    The event mapping uses geocentric times. Supply calibration_basis, calibration_mean and
    calibration_sigma together as the calibration mapping for a calibrated analysis.
    """
    import bilby

    ifos = list(ifos)
    c = obs.event(event)
    obs.require(c["geometry"] == "bilby-native", "Bilby data require geometry: bilby-native")
    names = tuple(parse(d.name)[0] for d in ifos)
    obs.require(names == parse(c["detectors"]), "detector order differs from the configuration")
    fields = obs.metadata(c)
    f = fields["frequency"]
    mask = obs.band(c)
    strain = np.zeros(mask.shape, complex)
    inv = np.zeros(mask.shape, float)
    for i, d in enumerate(ifos):
        obs.require(
            d.start_time == c["start_time"] and d.duration == c["duration"],
            f"segment differs for {d.name}",
        )
        obs.require(
            getattr(d, "reference_time", None) is None,
            "fixed antenna reference times are unsupported",
        )
        freq = np.asarray(d.frequency_array)
        bins = np.rint(f * c["duration"]).astype(int)
        obs.require(
            bins[-1] < len(freq) and np.allclose(freq[bins], f, rtol=0.0, atol=1.0e-9),
            f"Fourier grid mismatch for {d.name}",
        )
        valid = mask[i] & np.asarray(d.frequency_mask, dtype=bool)[bins]
        psd = np.asarray(d.power_spectral_density_array)[bins]
        values = np.asarray(d.frequency_domain_strain)[bins]
        obs.require(
            np.iscomplexobj(values) and np.all(np.isfinite(values[valid])),
            f"invalid strain for {d.name}",
        )
        obs.require(
            np.all(np.isfinite(psd[valid])) and (psd[valid] > 0).all(),
            f"invalid one-sided PSD for {d.name}",
        )
        inv[i, valid] = 1.0 / psd[valid]
        strain[i, valid] = values[valid]
    if calibration is not None:
        obs.keys(calibration, obs.CAL, obs.CAL)
        fields.update(calibration)
    if distance_prior is not None:
        obs.keys(distance_prior, obs.DIST, obs.DIST)
        fields.update(distance_prior)
    fields.update(
        strain=strain,
        inverse_psd=inv,
        location=np.stack([d.vertex for d in ifos]),
        response=np.stack([d.detector_tensor for d in ifos]),
        detector_library="bilby-" + bilby.__version__,
    )
    return obs.pack(c, fields, origin="bilby-interferometers")
