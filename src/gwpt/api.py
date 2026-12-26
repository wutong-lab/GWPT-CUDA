"""Portable input and launch helpers. The sampler runs in a separate process."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from gwpt_cuda._backend.generic_model import read, write, sha
from gwpt_cuda.event_bundle import TEMPLATE, PYTHON_FILES, KERNEL_FILES, bundle_event, validate_prepared


def _check(prepared, preparation):
    meta, _ = validate_prepared(prepared, preparation)
    if (not meta.get("event") or meta.get("model") != "IMRPhenomXPHM-SpinTaylor"
            or meta.get("detectors") != ["H1", "L1"]):
        raise ValueError("Expected an event ID, IMRPhenomXPHM-SpinTaylor and H1, L1 in that order")
    limits = np.array(meta["source_bounds"], float)
    safe = np.array(meta["safe_physical_point"], float)
    if safe.shape != (15,) or not np.all((limits[:, 0] < safe) & (safe < limits[:, 1])):
        raise ValueError("The fallback source point must be inside all 15 prior bounds")
    if not limits[10, 0] < 500. < limits[10, 1] or not limits[11, 0] < 0 < limits[11, 1]:
        raise ValueError("Distance and L1 offset bounds must contain 500 Mpc and 0 s")
    if not np.isfinite(meta["mass_ratio_normalizer"]) or meta["mass_ratio_normalizer"] <= 0:
        raise ValueError("Expected a finite positive mass ratio normalization")
    with np.load(prepared, allow_pickle=False) as z:
        f = z["frequency"]
        if not np.allclose(np.diff(f)*meta["duration"], 1, rtol=0., atol=1e-7):
            raise ValueError("Expected frequency spacing 1/duration")
        t = float(z["trigger_time"])
        if not np.isfinite(t) or not np.isclose(t, meta["trigger_time"], rtol=0., atol=1e-7):
            raise ValueError("NPZ and JSON trigger times must match")
        for key, shape in (("response", (2, 3, 3)), ("location", (2, 3)),
                           ("calibration_mean", (40,)), ("calibration_sigma", (40,)),
                           ("calibration_basis", (2, 10, len(f)))):
            if z[key].shape != shape or not np.isfinite(z[key]).all():
                raise ValueError(f"Expected a finite {key} array of shape {shape}")
        grid, density = z["distance_grid"], z["distance_density"]
        if (grid.ndim != 1 or len(grid) < 2 or grid.shape != density.shape or
                not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0) or
                not np.isfinite(density).all() or np.min(density) < 0 or
                not np.interp(500., grid, density) > 0):
            raise ValueError("Invalid tabulated distance prior")
    return meta


def prepare(prepared, preparation, out):
    """Create an event bundle from a frequency-domain NPZ and a JSON receipt."""
    meta = _check(prepared, preparation)
    manifest = bundle_event(prepared, preparation, meta["event"], out)
    doc = read(manifest)
    doc["events"][0].update(time_reference="L1", trigger_time=meta["trigger_time"])
    write(manifest, doc)
    return manifest


def _manifest(event):
    root = Path(event).resolve()
    if root.is_file() and root.name == "EVENTS.json":
        root = root.parent
    manifest = root / "EVENTS.json"
    row, = read(manifest)["events"]
    if row["source_root"] != "." or row["initialization_mode"] != "broad_prior":
        raise ValueError("Use an event directory created with gwpt-hl inject or gwpt-hl prepare")
    prepared = root / "inputs/EVENT_PREPARED.npz"
    receipt = root / "results/EVENT_PREPARATION.json"
    if sha(prepared) != row["prepared_input_sha256"] or sha(receipt) != row["event_preparation_sha256"]:
        raise ValueError("Input has changed since preparation")
    meta = _check(prepared, receipt)
    if any(row[k] != meta[k] for k in ("trigger_time", "time_reference", "event")):
        raise ValueError("Event metadata mismatch")
    for name in (*PYTHON_FILES, *KERNEL_FILES):
        if sha(root / "src/gwpe_cuda" / name) != sha(TEMPLATE / name):
            raise ValueError(f"Event runtime mismatch in {name}")
    return manifest


def run(event, out, *, seed, resume=False, dry_run=False):
    """Launch one fixed-length analysis, returning REPORT.json as a dictionary.

    With dry_run=True, return the argument list without running the sampler.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative integer below 2**63")
    manifest, out = _manifest(event), Path(out).resolve()
    if resume:
        if not (out / "R14.json").is_file() or (out / "DONE.json").exists():
            raise ValueError("Expected an unfinished run directory")
        if read(out / "R14.json")["seed"] != seed:
            raise ValueError("Resume with the original seed")
    elif out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    cmd = [sys.executable, "-B", "-u", "-m", "gwpt_cuda.launch", "--manifest", str(manifest),
           "--out", str(out), "--profile", "long", "--seed", str(seed),
           "--walkers", "32", "--candidates", "512"]
    if resume:
        cmd.append("--resume")
    if dry_run:
        return cmd
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Sampling requires Linux with CUDA 12 and cuFFT")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GWPT_")}
    env.pop("PYTHONOPTIMIZE", None)
    env.update(GWPT_SAMPLER_OPT="4", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg",
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    process = subprocess.Popen(cmd, env=env)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        # The terminal sends SIGINT to the worker as well. Give it time to checkpoint.
        if process.poll() is None:
            process.terminate()
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    return read(out / "REPORT.json")
