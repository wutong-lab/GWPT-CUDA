"""Summarize six cold-chain marginals and optionally draw a corner plot."""

import argparse
import json
from pathlib import Path

import numpy as np

from gwpt_cuda._backend.generic_model import sha
from gwpt_cuda.plotting import make_corner, primary_columns
from gwpt_cuda.waveforms_registry import get_waveform


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="directory of a completed run")
    cli.add_argument("--corner", type=Path, help="new .pdf or .png (also saves PDF for PNG)")
    args = cli.parse_args()
    path = args.run
    done = json.loads((path / "DONE.json").read_text())
    report = json.loads((path / "REPORT.json").read_text())
    if sha(path / "REPORT.json") != done["report_sha256"] or done["status"] != report["status"]:
        cli.error("invalid completion receipt")
    if done["status"] not in ("SMOKE_ONLY", "LOCAL_PASS", "LOCAL_FAIL"):
        cli.error("no completed set of draws")
    if sha(path / "DRAWS.npz") != report["control"]["draws_sha256"]:
        cli.error("draw digest mismatch")

    with np.load(path / "DRAWS.npz", allow_pickle=False) as archive:
        physical = archive["physical"]
    cfg = report["run_recipe"].get("config", {})
    model = cfg.get("waveform", "IMRPhenomXPHM")
    if physical.ndim != 4 or physical.shape[1] != 1:
        cli.error("expected (sweep, cold ensemble, walker, parameter)")
    sweeps, _, walkers, dimension = physical.shape
    if not sweeps or not walkers or sweeps != report["retained_sweeps"] or sweeps != done["retained"]:
        cli.error("inconsistent sweep count")
    if dimension != cfg.get("dimension", 55) or not np.isfinite(physical).all():
        cli.error("invalid parameter array")

    # Pool cold walkers to estimate marginal quantiles, preserving sweep order on disk.
    samples = primary_columns(physical)
    names = ["chirp_mass_Msun", "mass_ratio", "chi_eff", "chi_p", "distance_Mpc", "cos_theta_jn"]
    quantiles = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
    notes = {
        "SMOKE_ONLY": "Short execution check only.",
        "LOCAL_FAIL": "Local diagnostics failed. These quantiles are provisional.",
        "LOCAL_PASS": "Local diagnostics passed. Compare independent runs before interpretation.",
    }
    summary = dict(
        status=done["status"],
        interpretation=notes[done["status"]],
        waveform=model,
        retained_sweeps=sweeps,
        correlated_draws=len(samples),
        q05_q50_q95=dict(zip(names, quantiles.T.tolist())),
    )
    if get_waveform(model)["aligned_only"]:
        summary["spin_note"] = "chi_p is derived from nuisance coordinates in this aligned model."
    print(json.dumps(summary, indent=2))

    if args.corner:
        output = args.corner
        if output.suffix not in (".png", ".pdf") or output.exists() or output.with_suffix(".pdf").exists():
            cli.error("choose a new .png or .pdf path")
        output.parent.mkdir(parents=True, exist_ok=True)
        make_corner(physical, output, f"{model}   {done['status']}   single run")


if __name__ == "__main__":
    main()
