"""Portable YAML and NPZ entry points shared by Python and the CLI."""

from contextlib import contextmanager
import os
from pathlib import Path

import yaml

RUN_FIELDS = (
    "waveform",
    "waveform_backend",
    "gpu_fraction",
    "profile",
    "seed",
    "workers",
    "walkers",
    "candidates",
    "steps",
)


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        from . import observation as obs

        names = [self.construct_object(k, deep=False) for k, _ in node.value]
        obs.require(
            all(isinstance(k, str) for k in names) and len(set(names)) == len(names),
            "expected unique string keys in YAML",
        )
        return super().construct_mapping(node, deep)


def config(path):
    from . import observation as obs

    cfg = yaml.load(Path(path).read_text(), Loader=StrictLoader)
    obs.keys(cfg, ("event", "injection", "source", "run"), ("event",))
    obs.keys(cfg.get("run", {}), RUN_FIELDS)
    obs.keys(cfg.get("injection", {}), ("waveform", "noise_seed", "engine"))
    # GPU injection is a separate CLI step. A recovery process may need
    # to create LAL workers before CUDA has ever been initialized.
    obs.require(
        cfg.get("injection", {}).get("engine", "lal") in ("lal", "bilby"),
        "use gwpt inject --waveform-backend cuda for a standalone GPU injection",
    )
    cfg["event"] = obs.event(cfg["event"])
    return cfg


def simulate(cfg):
    from . import observation as obs
    from .injection import inject

    obs.require("source" in cfg, "missing source in injection configuration")
    return inject(cfg["event"], cfg["source"], **cfg.get("injection", {}))


def source_paths(source):
    path = Path(source)
    if path.suffix.lower() == ".npz":
        return None, path
    if path.suffix.lower() in (".yml", ".yaml"):
        return path, None
    raise ValueError("expected a .yaml, .yml or .npz file")


def prepare(cfg, observation, options):
    from . import execution, observation as obs

    obs.keys(options, RUN_FIELDS)
    settings = dict(cfg.get("run", {}))
    settings.update(options)
    obs.require("seed" in settings, "set --seed or run.seed")
    settings["waveform_name"] = settings.pop("waveform", "IMRPhenomXPHM")
    data = obs.validate(obs.read_npz(observation)) if observation else simulate(cfg)
    return data, execution.plan(data, **settings)


@contextmanager
def runtime():
    """Apply command defaults before importing the sampler and its CPU pool."""
    settings = dict(
        GWPT_SAMPLER_OPT="4", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _load(source, options):
    path, observation = source_paths(source)
    return prepare(config(path) if path else {}, observation, options)


def preview(source, **options):
    """Return the checked plan for a YAML or portable NPZ, without creating a run."""
    with runtime():
        return _load(source, options)[1]


def run(source, *, out, **options):
    """Run one chain in a fresh Linux Python process, before any CUDA initialization.

    Pass a YAML or a portable NPZ and a new output directory. NPZ requires seed.
    Options are the YAML run keys. The return value contains status, retained and
    seconds. Use the CLI for checkpoints and trusted prepared-event manifests.
    """
    with runtime():
        from . import execution

        data, plan = _load(source, options)
        return execution.run(data, plan, Path(out))


def template(*, example="hl", detectors=None, waveform=None):
    """Return an editable configuration. The waveform override sets injection and recovery."""
    from .detectors import ET, parse
    from .observation import waveform as resolve

    if example not in ("hl", "single", "et"):
        raise ValueError("choose hl, single or et")
    path = Path(__file__).parent / "examples" / (example + ".yaml")
    cfg = yaml.load(path.read_text(), Loader=StrictLoader)
    if detectors is not None:
        if not isinstance(detectors, str):
            raise ValueError("detectors must be a channel or network string")
        channels = parse(detectors)
        cfg["event"].update(
            name="BBH-" + "-".join(channels),
            detectors="+".join(channels),
            f_min={k: 10.0 if k in ET else 20.0 for k in channels},
        )
    if waveform is not None:
        cfg["injection"]["waveform"] = cfg["run"]["waveform"] = resolve(waveform)
    return cfg


def inject(out, *, detectors="HL", waveform="IMRPhenomXPHM", noise_seed=None,
           source=None, event=None, engine="lal"):
    """Save a new portable NPZ using demo priors with optional source and event overrides.

    Pass detectors explicitly. Set event['f_min'] when changing the band. For
    measured arrays or custom calibration, use observation.pack instead.
    """
    from . import observation as obs

    out = Path(out)
    obs.require(out.suffix.lower() == ".npz", "choose a new .npz filename")
    cfg = template(detectors=detectors, waveform=waveform)
    if source is not None:
        obs.keys(source, obs.FIELDS)
        cfg["source"].update(source)
    if event is not None:
        obs.require(isinstance(event, dict) and "detectors" not in event,
                    "pass the network as detectors= and other event settings as a dict")
        cfg["event"].update(event)
    cfg["injection"].update(engine=engine, noise_seed=noise_seed)
    with runtime():
        obs.save(out, simulate(cfg))
    return out


def polarizations(frequency, source, *, waveform="IMRPhenomXPHM", backend="cpu"):
    """Return NumPy h_plus and h_cross on a positive frequency grid (Hz).

    source is a mapping with the first eleven fields of a portable YAML source.
    The four detector projection fields, if present, have no effect here.
    """
    import numpy as np
    from . import observation as obs
    from .wave_backend import check_grid

    name = obs.waveform(waveform, recovery=False)
    obs.require(backend in ("cpu", "cuda"), "choose cpu or cuda for one source")
    f = np.asarray(frequency, dtype=np.float64)
    obs.require(f.ndim == 1 and len(f) >= 2 and np.isfinite(f).all() and
                f[0] > 0 and np.all(np.diff(f) > 0), "expected increasing positive Hz")
    names = obs.FIELDS[:11]
    obs.keys(source, obs.FIELDS, names)
    p = np.array([obs.scalar(source[k], k) for k in names])
    obs.require(p[0] > 0 and 0 < p[1] <= 1 and p[10] > 0,
                "expected positive chirp mass, 0 < q <= 1 and positive distance")
    obs.require(np.all((p[2:4] >= 0) & (p[2:4] <= 1)) and
                np.all((p[[4, 5, 8]] >= 0) & (p[[4, 5, 8]] <= np.pi)),
                "spin magnitudes must be in [0,1] and polar angles in [0,pi]")
    with runtime():
        from .injection import polarizations as lal_wave, raw

        if name == "TaylorF2":
            coords = raw(p, name)
            obs.require(all(1 <= m <= 3 for m in coords[:2]) and
                        max(abs(coords[4]), abs(coords[7])) <= 0.05,
                        "TaylorF2 requires masses in [1,3] solar masses and |chi_z| <= 0.05")
        if backend == "cpu":
            hp, hc = lal_wave(p, f, name)
        else:
            from .device import cuda
            from .wave_backend import Native

            check_grid(name, f, p[1])
            cp = cuda()
            native = Native(cp, name, cp.asarray(f))
            try:
                hp, hc = cp.asnumpy(native.evaluate(cp.asarray(p[None, :]))[0])
            finally:
                native.close()
            obs.require(np.any(hp != 0) or np.any(hc != 0), "empty waveform")
        return hp, hc
