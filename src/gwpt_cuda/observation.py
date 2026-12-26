"""Portable detector data and event priors. Only numeric and Unicode arrays."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from .detectors import parse, ET, HLVK
from .waveforms_registry import WAVEFORMS, get_waveform

FIELDS = (
    "chirp_mass",
    "mass_ratio",
    "a_1",
    "a_2",
    "tilt_1",
    "tilt_2",
    "phi_12",
    "phi_jl",
    "theta_jn",
    "phase",
    "luminosity_distance",
    "geocent_time_offset",
    "ra",
    "dec",
    "psi",
)
CAL = ("calibration_basis", "calibration_mean", "calibration_sigma")
META = ("frequency", "channels", "start_time", "trigger_time", "time_reference")
GEOM = ("location", "response")
DIST = ("distance_grid", "distance_density")
FORMAT = "gwpt-fd-1"
BBH = tuple(k for k in WAVEFORMS if k != "TaylorF2")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def keys(obj, allowed, required=()):
    require(isinstance(obj, dict), "expected a mapping")
    extra = set(obj) - set(allowed)
    missing = set(required) - set(obj)
    require(not extra, f"unknown fields {sorted(extra)}")
    require(not missing, f"missing fields {sorted(missing)}")


def scalar(x, name):
    a = np.asarray(x)
    require(a.ndim == 0 and a.dtype.kind in "iuf" and np.isfinite(a), f"invalid scalar {name}")
    return float(a)


def pair(x, name):
    a = np.asarray(x)
    require(
        a.shape == (2,) and a.dtype.kind in "iuf" and np.isfinite(a).all() and a[1] > a[0],
        f"expected increasing finite bounds for {name}",
    )
    return a.astype(float).tolist()


def waveform(name, *, recovery=True):
    try:
        w = get_waveform(name)
    except KeyError as e:
        raise ValueError(str(e)) from e
    require(
        not recovery or w["name"] in BBH,
        "TaylorF2 is available through the polarizations API only. The frozen sampler uses BBH spin priors.",
    )
    return w["name"]


def event(spec):
    """Normalize explicit event settings. No GPS epochs or priors are inherited from data examples."""
    required = {
        "name",
        "detectors",
        "geometry",
        "trigger_time",
        "start_time",
        "duration",
        "f_min",
        "f_max",
        "chirp_mass",
        "mass_ratio",
        "luminosity_distance",
        "time_offset",
    }
    keys(spec, required | {"distance_prior", "reference_frequency"}, required)
    c = spec.copy()
    require(isinstance(c["detectors"], str), "detectors must be a string")
    require(
        isinstance(c["name"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", c["name"]),
        "choose a simple nonempty event name",
    )
    channels = parse(c["detectors"])
    c["detectors"] = "+".join(channels)
    require(c["geometry"] in ("triangle", "bilby-native"), "use triangle or bilby-native")
    for k in ("trigger_time", "start_time", "duration", "f_max"):
        c[k] = scalar(c[k], k)
    c["reference_frequency"] = scalar(c.get("reference_frequency", 20.0), "reference_frequency")
    require(
        c["reference_frequency"] == 20.0, "the portable source transform requires a 20 Hz reference"
    )
    for k in ("chirp_mass", "mass_ratio", "luminosity_distance", "time_offset"):
        c[k] = pair(c[k], k)
    require(
        c["chirp_mass"][0] > 0 and 0 < c["mass_ratio"][0] < c["mass_ratio"][1] <= 1,
        "require positive chirp mass and 0 < q <= 1",
    )
    lo, hi = c["luminosity_distance"]
    require(
        0 < lo < 500.0 < hi, "distance prior must contain the 500 Mpc amplitude-transport anchor"
    )
    c.setdefault("distance_prior", "uniform_volume")
    require(
        c["distance_prior"] in ("uniform_volume", "uniform", "tabulated"), "unknown distance prior"
    )
    offset = c["trigger_time"] - c["start_time"]
    lo, hi = c["time_offset"]
    require(
        0 < c["duration"] and lo < 0 < hi and 0 < offset + lo < offset + hi < c["duration"],
        "time prior must straddle the trigger inside the segment",
    )
    f = c["f_min"]
    if isinstance(f, dict):
        keys(f, channels, channels)
    else:
        f = dict.fromkeys(channels, f)
    c["f_min"] = {k: scalar(f[k], "f_min") for k in channels}
    for freq in [*c["f_min"].values(), c["f_max"]]:
        v = freq * c["duration"]
        require(freq > 0 and abs(v - round(v)) < 1.0e-7, "band edges must be positive Fourier bins")
    require(max(c["f_min"].values()) < c["f_max"], "empty detector band")
    return c


def grid(c):
    t = c["duration"]
    return (
        np.arange(round(min(c["f_min"].values()) * t), round(c["f_max"] * t) + 1, dtype=float) / t
    )


def band(c):
    return grid(c)[None, :] >= np.array([c["f_min"][k] for k in parse(c["detectors"])])[:, None]


def bounds(c):
    pi = np.pi
    return [
        c["chirp_mass"],
        c["mass_ratio"],
        [0, 0.99],
        [0, 0.99],
        [0, pi],
        [0, pi],
        [0, 2 * pi],
        [0, 2 * pi],
        [0, pi],
        [0, 2 * pi],
        c["luminosity_distance"],
        c["time_offset"],
        [0, 2 * pi],
        [-pi / 2, pi / 2],
        [0, pi],
    ]


def contract(c, model):
    b = bounds(c)
    safe = np.mean(b, axis=1)
    safe[10] = 500.0
    safe[11] = 0.0
    return dict(
        event=c["name"],
        source_bounds=b,
        safe_physical_point=safe.tolist(),
        mass_ratio_normalizer=quad(lambda q: (1 + q) ** 0.4 / q**1.2, *b[1])[0],
        model=model,
        reference_frequency=20.0,
        duration=c["duration"],
        trigger_time=c["trigger_time"],
        start_time=c["start_time"],
        time_reference="geocent",
        frequency_bins=len(grid(c)),
        detectors=list(parse(c["detectors"])),
        distance_prior=c["distance_prior"],
        dimension=15 + 20 * len(parse(c["detectors"])),
        profile=c["geometry"],
    )


def source_vector(source, c):
    keys(source, FIELDS, FIELDS)
    x = np.array([scalar(source[k], k) for k in FIELDS])
    for i, (lo, hi) in enumerate(bounds(c)):
        require(
            lo <= x[i] <= hi,
            f"injection {FIELDS[i]}={x[i]} outside prior {lo} .. {hi}",
        )
    return x


@lru_cache(maxsize=2)
def sites(profile):
    if profile == "triangle":
        import lal

        db = {d.frDetector.prefix: d for d in lal.CachedDetectors}
        return "lal-" + lal.__version__, {
            k: (np.array(db[k].location, float), np.array(db[k].response, float)) for k in HLVK + ET
        }
    require(profile == "bilby-native", "unknown detector geometry")
    try:
        import bilby
        from bilby.gw.detector import get_empty_interferometer as get
    except ImportError as exc:
        raise ValueError("install gwpt-cuda[bilby] in the injection environment") from exc
    obs = {k: get(k) for k in HLVK}
    obs.update(zip(ET, get("ET"), strict=True))
    return "bilby-" + bilby.__version__, {k: (d.vertex, d.detector_tensor) for k, d in obs.items()}


def geometry_arrays(c):
    library, db = sites(c["geometry"])
    pos, resp = zip(*(db[k] for k in parse(c["detectors"])))
    return dict(
        location=np.asarray(pos, float), response=np.asarray(resp, float), detector_library=library
    )


def geometry_sha(ch, pos, resp):
    # Compatible with the legacy companion tags.
    signature = [
        (
            k,
            np.rint(np.asarray(x) * 1.0e3).astype(int).tolist(),
            np.rint(np.asarray(r) * 1.0e10).astype(int).tolist(),
        )
        for k, x, r in zip(ch, pos, resp, strict=True)
    ]
    return hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()


def metadata(c):
    return dict(
        channels=np.array(parse(c["detectors"])),
        frequency=grid(c),
        time_reference="geocent",
        start_time=c["start_time"],
        trigger_time=c["trigger_time"],
    )


def calibration(c):
    f = grid(c)
    mask = band(c)
    b = np.zeros((len(mask), 10, len(f)))
    for row, live in zip(b, mask):
        x = np.log(f[live])
        row[:, live] = CubicSpline(np.linspace(x[0], x[-1], 10), np.eye(10))(x).T
    return dict(
        calibration_basis=b,
        calibration_mean=np.zeros((len(b), 20)),
        calibration_sigma=np.full((len(b), 20), 0.01),
    )


def prior_table(c):
    lo, hi = c["luminosity_distance"]
    x = np.geomspace(lo, hi, 4097)
    require(
        c["distance_prior"] != "tabulated",
        "supply distance_grid and distance_density for tabulated prior",
    )
    y = x * x if c["distance_prior"] == "uniform_volume" else np.ones_like(x)
    return dict(distance_grid=x, distance_density=y / np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def array(x, shape, name, complex_data=False):
    x = np.asarray(x)
    require(
        x.shape == shape and x.dtype.kind in ("c" if complex_data else "iuf"),
        f"{name} expected {'complex' if complex_data else 'real'} {shape}",
    )
    x = np.ascontiguousarray(x, dtype=np.complex128 if complex_data else np.float64)
    require(np.isfinite(x).all(), f"non-finite {name}")
    return x


def pack(spec, raw, *, origin="external"):
    """Accept already projected detector data, keeping the exact geometry in the result."""
    c = event(spec)
    m = metadata(c)
    allowed = (
        *META,
        "strain",
        "psd",
        "inverse_psd",
        *CAL,
        *GEOM,
        *DIST,
        "detector_library",
        "geometry",
        "geometry_sha256",
    )
    keys(raw, allowed, (*META, "strain"))
    for k, v in m.items():
        require(np.array_equal(v, raw[k]), f"{k} does not match the event")
    require(str(raw.get("geometry", c["geometry"])) == c["geometry"], "geometry mismatch")
    ch = m["channels"]
    on = band(c)
    d, f = on.shape
    for group in (CAL, GEOM, DIST):
        require(
            not set(group).intersection(raw) or set(group).issubset(raw),
            f"incomplete fields {group}",
        )
    if "location" in raw:
        geo = {k: raw[k] for k in GEOM}
        geo["detector_library"] = str(raw.get("detector_library", "external"))
        geometry_source = "input tensors"
    else:
        geo = geometry_arrays(c)
        geometry_source = "checked tag" if "geometry_sha256" in raw else "declared at packing"
    tag = geometry_sha(ch, geo["location"], geo["response"])
    require(str(raw.get("geometry_sha256", tag)) == tag, "detector geometry fingerprint mismatch")
    require(("psd" in raw) != ("inverse_psd" in raw), "supply exactly one of psd and inverse_psd")
    if "psd" in raw:
        p = array(raw["psd"], on.shape, "psd")
        require(np.all(p[on] > 0), "expected a positive one-sided PSD in band")
        inv = np.divide(1.0, p, out=np.zeros_like(p), where=on)
    else:
        inv = raw["inverse_psd"]
    if "distance_grid" in raw:
        require(
            c["distance_prior"] == "tabulated",
            "explicit distance data require distance_prior=tabulated",
        )
        prior = {k: raw[k] for k in DIST}
    else:
        prior = prior_table(c)
    cal = {k: raw[k] for k in CAL} if CAL[0] in raw else calibration(c)
    meta = dict(
        format=FORMAT,
        event=c,
        origin=origin,
        geometry_source=geometry_source,
        geometry_sha256=tag,
        calibration="supplied" if CAL[0] in raw else "demo-spline",
    )
    result = dict(
        **m,
        **geo,
        **prior,
        **cal,
        strain=raw["strain"],
        inverse_psd=inv,
        metadata=json.dumps(meta, sort_keys=True, allow_nan=False),
    )
    return validate(result)


def validate(values):
    fields = (*META, *GEOM, *DIST, *CAL, "strain", "inverse_psd", "metadata", "detector_library")
    keys(values, fields, fields)
    a = {k: np.asarray(v) for k, v in values.items()}
    meta = json.loads(str(a["metadata"]))
    require(isinstance(meta, dict) and meta.get("format") == FORMAT, "wrong observation format")
    keys(
        meta,
        ("format", "event", "origin", "geometry_source", "geometry_sha256", "calibration"),
        ("format", "event", "origin", "geometry_source", "geometry_sha256", "calibration"),
    )
    require(
        a["detector_library"].ndim == 0 and a["detector_library"].dtype.kind == "U",
        "invalid detector library tag",
    )
    c = event(meta["event"])
    for k, v in metadata(c).items():
        require(np.array_equal(a[k], v), f"invalid {k}")
    on = band(c)
    d, f = on.shape
    length = a["distance_grid"].size
    for k, shape in {
        "strain": (d, f),
        "inverse_psd": (d, f),
        "location": (d, 3),
        "response": (d, 3, 3),
        "calibration_basis": (d, 10, f),
        "calibration_mean": (d, 20),
        "calibration_sigma": (d, 20),
        "distance_grid": (length,),
        "distance_density": (length,),
    }.items():
        a[k] = array(a[k], shape, k, k == "strain")
    inv = a["inverse_psd"]
    require(
        np.all(inv >= 0) and np.all(inv[~on] == 0) and np.all(np.any(inv > 0, axis=1)),
        "invalid inverse PSD, detector mask or empty channel",
    )
    require(np.all(a["calibration_sigma"] >= 0), "negative calibration width")
    x, y = (a[k] for k in DIST)
    lo, hi = c["luminosity_distance"]
    require(
        length >= 2 and (np.diff(x) > 0).all() and x[0] == lo and x[-1] == hi and (y > 0).all(),
        "invalid distance prior table",
    )
    if c["distance_prior"] != "tabulated":
        table = prior_table(c)
        require(
            all(
                a[k].shape == table[k].shape and np.allclose(a[k], table[k], rtol=1e-12, atol=0)
                for k in DIST
            ),
            "distance table conflicts with prior",
        )
    r = a["response"]
    require(
        np.allclose(r, r.transpose(0, 2, 1), atol=1e-8)
        and (np.linalg.norm(r, axis=(1, 2)) > 0).all(),
        "invalid detector response",
    )
    require(
        geometry_sha(a["channels"], a["location"], r) == meta["geometry_sha256"],
        "detector geometry fingerprint mismatch",
    )
    return a


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save(path, a):
    path = Path(path)
    a = validate(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **a)


def identity(data):
    h = hashlib.sha256()
    for key, x in sorted(data.items()):
        a = np.asarray(x)
        h.update(json.dumps([key, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def describe(data):
    a = validate(data)
    m = json.loads(str(a["metadata"]))
    return dict(
        **m,
        input_sha256=identity(a),
        channels=a["channels"].tolist(),
        dimension=15 + 20 * len(a["channels"]),
        bins=len(a["frequency"]),
        active_bins=(a["inverse_psd"] > 0).sum(1).tolist(),
        detector_library=str(a["detector_library"]),
    )
