"""Create a portable event directory from prepared frequency-domain inputs."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from ._backend.generic_model import read, sha, write

TEMPLATE = Path(__file__).parent / "_backend/event_template/gwpe_cuda"
PYTHON_FILES = (
    "__init__.py", "aligned_ridge_transport.py", "amplitude_transport_candidate.py",
    "conditional_metric_transport.py", "event_inference.py", "perpendicular_spin_transport.py",
    "phenomxphmst_cuda.py", "repair_random.py", "tempered_transport_candidate.py",
    "transport_sampler_candidate.py",
)
KERNEL_FILES = (
    "event_coordinates_generated.cuh", "xphmst_generated.cuh", "phenomxhm_kernel.cu",
    "phenomxphmst_kernel.cu", "xphmst_twistup320_shared.cuh", "xphmst_masked_frequency.cuh",
)
REQUIRED_ARRAYS = (
    "frequency", "response", "location", "calibration_basis", "calibration_mean",
    "calibration_sigma", "distance_grid", "distance_density", "strain", "mask", "psd",
    "gmst_trigger", "trigger_time", "start_time", "calibration_names",
)


def validate_prepared(prepared, preparation):
    contract = read(preparation)
    expected = contract.get("prepared_input_sha256")
    actual = sha(prepared)
    if expected and expected != actual:
        raise ValueError("preparation receipt does not match the prepared input")
    if contract.get("detectors", ["H1", "L1"]) != ["H1", "L1"]:
        raise ValueError("a prepared bundle requires H1 and L1 in that order")
    if contract.get("time_reference") != "L1":
        raise ValueError("the bundled event runtime uses the L1 time reference")
    if float(contract.get("reference_frequency", 0)) != 20.0:
        raise ValueError("the bundled coordinate kernel requires a 20 Hz reference")
    for key in ("duration", "waveform_minimum_frequency", "safe_physical_point", "mass_ratio_normalizer"):
        if key not in contract:
            raise ValueError(f"missing preparation field: {key}")
    bounds = np.asarray(contract.get("source_bounds"), dtype=float)
    if bounds.shape != (15, 2) or not np.isfinite(bounds).all() or not np.all(bounds[:, 1] > bounds[:, 0]):
        raise ValueError("expected 15 finite, ordered source bounds")
    # The spin proposal uses the verified isotropic spin prior with a_max=0.99.
    if not np.array_equal(bounds[2:4], [[0., .99], [0., .99]]):
        raise ValueError("spin moves require amplitude bounds [0, 0.99]")
    if not np.allclose(bounds[4:6], [[0., np.pi], [0., np.pi]], rtol=0, atol=1e-14):
        raise ValueError("spin moves require tilt bounds [0, pi]")
    with np.load(prepared, allow_pickle=False) as data:
        missing = sorted(set(REQUIRED_ARRAYS) - set(data.files))
        if missing:
            raise ValueError(f"missing prepared arrays: {', '.join(missing)}")
        frequency = data["frequency"]
        if frequency.ndim != 1 or len(frequency) < 2 or not np.all(np.diff(frequency) > 0):
            raise ValueError("frequency must be a strictly increasing vector")
        if not np.isfinite(frequency).all() or frequency[0] <= 0:
            raise ValueError("frequency must be finite and positive")
        size = len(frequency)
        for key in ("strain", "mask", "psd"):
            if data[key].shape != (2, size) or not np.isfinite(data[key]).all():
                raise ValueError(f"{key} must be a finite detector-by-frequency array")
        if np.any(data["psd"] <= 0):
            raise ValueError("PSD values must be positive")
        if data["calibration_basis"].shape != (2, 10, size) or data["calibration_names"].size != 40:
            raise ValueError("expected 40 standardized calibration parameters")
    return contract, actual


def bundle_event(prepared, preparation, event, out, source=None, seed=None):
    prepared, preparation, out = map(Path, (prepared, preparation, out))
    contract, digest = validate_prepared(prepared, preparation)
    # The prepared-event launcher verifies both fields before starting search.
    with np.load(prepared, allow_pickle=False) as fields:
        trigger = float(fields["trigger_time"])
    if not np.isfinite(trigger) or contract.get("trigger_time", trigger) != trigger:
        raise ValueError("trigger time differs from preparation")
    runtime = Path(source) / "src/gwpe_cuda" if source else TEMPLATE
    required = [runtime / name for name in (*PYTHON_FILES[1:], *KERNEL_FILES)]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"event runtime files are missing: {', '.join(missing)}")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out / "inputs").mkdir()
    (out / "results").mkdir()
    (out / "src/gwpe_cuda").mkdir(parents=True)
    shutil.copy2(prepared, out / "inputs/EVENT_PREPARED.npz")
    shutil.copy2(preparation, out / "results/EVENT_PREPARATION.json")
    for path in required:
        shutil.copy2(path, out / "src/gwpe_cuda" / path.name)
    shutil.copy2(TEMPLATE / "__init__.py", out / "src/gwpe_cuda/__init__.py")
    runtime_hashes = {f"src/gwpe_cuda/{path.name}": sha(path) for path in required}
    runtime_hashes["src/gwpe_cuda/__init__.py"] = sha(out / "src/gwpe_cuda/__init__.py")
    row = {"event": event, "source_root": ".", "initialization_mode": "broad_prior",
           "prepared_input_sha256": digest,
           "event_preparation_sha256": sha(preparation), "protected_files": runtime_hashes}
    row.update(trigger_time=trigger, time_reference=contract["time_reference"])
    if seed is not None:
        row["seed"] = seed
    write(out / "EVENTS.json", {"events": [row]})
    write(out / "BUNDLE.json", {"event": event, "runtime_files": runtime_hashes,
                                "detectors": contract.get("detectors", ["H1", "L1"]),
                                "reference_frequency": contract["reference_frequency"],
                                "time_reference": contract["time_reference"]})
    return out / "EVENTS.json"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwpt-event")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--event", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="copy the numerical runtime from an existing event")
    parser.add_argument("--seed", type=int, help="pin a historical prior-initialization seed")
    args = parser.parse_args(argv)
    manifest = bundle_event(args.prepared, args.preparation, args.event, args.out, args.source, args.seed)
    print(json.dumps({"manifest": str(manifest)}))


if __name__ == "__main__":
    main()
