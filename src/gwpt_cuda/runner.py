#!/usr/bin/env python3
"""Parallel-tempered event inference with fixed-length proposal warmup.

Retained samples are checked with grouped-walker diagnostics and spin-ensemble
mean ESS. The waveform backend is selectable through the command line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from .plotting import make_corner
from . import sampler_opt
from .waveforms_registry import (CANONICAL_PARAMETERS, WAVEFORMS, get_waveform,
                                 list_waveforms, parameter_index)

STOP = False
SPIN_GATE_PARAMETERS = ("a_1", "a_2", "tilt_1", "tilt_2", "h1_minus_h2")


def _stop(signum, frame):
    global STOP
    STOP = True


def _cpu_topology():
    """Return (physical_cores, logical_threads) for the current process."""
    logical = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    physical = None
    try:
        phys = set(); cur = {}
        with open("/proc/cpuinfo") as f:
            for line in f:
                if not line.strip():
                    if "physical id" in cur and "core id" in cur:
                        phys.add((cur["physical id"], cur["core id"]))
                    cur = {}
                elif ":" in line:
                    k, v = line.split(":", 1); cur[k.strip()] = v.strip()
        physical = len(phys) or None
    except Exception:
        physical = None
    if physical is None:
        physical = max(1, logical // 2)
    return physical, logical


def resolve_cpu_workers(value):
    """auto = physical cores, max = logical threads, integer = requested (clamped)."""
    physical, logical = _cpu_topology()
    text = str(value).strip().lower()
    if text in ("auto", "", "max", "all"):
        requested = logical
    elif text in ("physical", "cores"):
        requested = physical
    else:
        requested = int(text)
    workers = max(1, min(requested, logical))
    notes = []
    if requested > logical:
        notes.append(f"requested {requested} > logical {logical}; clamped to {logical}")
    elif requested > physical:
        notes.append(f"using {requested} threads > {physical} physical cores (SMT included)")
    info = {"physical": physical, "logical": logical, "requested": str(value),
            "using": workers, "max_selectable": logical, "notes": notes}
    return workers, info


def primary_gate(physical, min_bulk=400.0, max_rhat=1.03, max_split=None, min_spin_sweep_ess=100.0):
    import arviz as az
    p = np.asarray(physical)[:, 0]
    n, walkers = p.shape[:2]
    q = p[:, :, 1]; a1 = p[:, :, 2]; a2 = p[:, :, 3]; t1 = p[:, :, 4]; t2 = p[:, :, 5]
    h1, h2 = a1 * np.cos(t1), a2 * np.cos(t2)
    chi_eff = (h1 + q * h2) / (1.0 + q)
    chi_p = np.maximum(a1 * np.sin(t1), q * (4 * q + 3) / (4 + 3 * q) * a2 * np.sin(t2))
    columns = np.stack([p[:, :, 0], q, chi_eff, chi_p, p[:, :, 10], np.cos(p[:, :, 8]),
                        a1, a2, t1, t2, h1 - h2], axis=-1)
    names = ("chirp_mass", "mass_ratio", "chi_eff", "chi_p", "luminosity_distance", "cos_theta_jn",
             *SPIN_GATE_PARAMETERS)
    views = columns.reshape(n, 4, walkers // 4, len(names))
    data = az.from_dict(posterior={"v": views.transpose(1, 0, 2, 3)})
    grouped = np.stack([az.rhat(data, method="rank")["v"].values,
                        az.ess(data, method="bulk")["v"].values,
                        az.ess(data, method="tail")["v"].values], axis=1)
    means = columns[:, :, -len(SPIN_GATE_PARAMETERS):].mean(axis=1)
    mean_data = az.from_dict(posterior={"v": means[None, ...]})
    mean_ess = az.ess(mean_data, method="bulk")["v"].values
    mean_mcse = az.mcse(mean_data, method="mean")["v"].values
    temporal = dict(zip(SPIN_GATE_PARAMETERS, zip(mean_ess, mean_mcse, np.ptp(means, axis=0) > 0)))

    def finite_reduce(values, reducer):
        values = values[np.isfinite(values)]
        return float(reducer(values)) if len(values) else None

    def finite_float(value):
        return float(value) if np.isfinite(value) else None

    rows = {}
    for j, name in enumerate(names):
        rhat, bulk, tail = grouped[:, :, j].T
        row = {"max_rhat": finite_reduce(rhat, np.max), "min_bulk": finite_reduce(bulk, np.min),
               "min_tail": finite_reduce(tail, np.min)}
        first = columns[: n // 2, :, j].ravel()
        second = columns[n // 2:, :, j].ravel()
        qa = np.quantile(first, [0.16, 0.50, 0.84])
        qb = np.quantile(second, [0.16, 0.50, 0.84])
        sigma = np.std(np.concatenate([first, second]))
        split = np.max(np.abs(qa - qb)) / max(sigma, 1e-30)
        row["split_half_sigma"] = finite_float(split)
        row["pass"] = bool(np.isfinite(rhat).all() and np.isfinite(bulk).all()
                           and row["max_rhat"] <= max_rhat and row["min_bulk"] >= min_bulk
                           and np.isfinite(split) and (max_split is None or split <= max_split))
        if name in temporal:
            ess, mcse, active_mean = temporal[name]
            row["sweep_mean_bulk_ess"] = finite_float(ess)
            row["sweep_mean_mcse"] = finite_float(mcse)
            # A frozen ensemble mean can receive a nominal ESS from ArviZ.
            row["pass"] = bool(row["pass"] and active_mean and np.isfinite([ess, mcse]).all()
                               and ess >= min_spin_sweep_ess)
        rows[name] = row
    passed = all(row["pass"] for row in rows.values())
    return {"passed": bool(passed), "steps": int(n),
            "parameters": rows,
            "largest_finite_rhat": finite_reduce(grouped[:, 0], np.max),
            "minimum_finite_bulk_ess": finite_reduce(grouped[:, 1], np.min),
            "minimum_finite_tail_ess": finite_reduce(grouped[:, 2], np.min),
            "minimum_finite_spin_sweep_ess": finite_reduce(mean_ess, np.min),
            "maximum_split_half_sigma": finite_reduce(np.asarray([r["split_half_sigma"] for r in rows.values()], dtype=float), np.max),
            "criterion": (f"max rank Rhat <= {max_rhat} and min bulk ESS >= {min_bulk} in grouped walker views, "
                          f"min bulk ESS >= {min_spin_sweep_ess} for spin sweep means"
                          + (f" and max split-half <= {max_split}" if max_split is not None else "")),
            "scope": f"4 views of {walkers // 4} interacting cold walkers plus the spin mean per sweep"}




def save_state(out, sampler, betas, retained, warm_seconds, updates, last_counts):
    cp = sampler.cp
    names = sorted(sampler.scales)
    metadata = {
        "iteration": int(sampler.iteration), "retained": int(retained),
        "warm_seconds": float(warm_seconds), "updates": int(updates),
        "last_counts": np.asarray(last_counts).tolist(),
        "counts": sampler.counts, "scale_names": names,
        "betas": np.asarray(betas).tolist(), "seed": int(sampler.seed),
        "rng_state": sampler.rng.rng.bit_generator.state,
    }
    arrays = {name: getattr(sampler, name).get() for name in
              ("x", "ll", "lp", "physical", "waves", "A", "B", "labels", "visited_hot", "round_trips")}
    arrays["swap_counts"] = sampler.swap_counts
    arrays["scales"] = np.stack([sampler.scales[name].get() for name in names]) if names else np.empty((0, sampler.groups))
    for name in ("chol", "centers", "bank_chol", "aligned_chol"):
        arrays[name] = getattr(sampler, name).get()
    if hasattr(sampler, "proposal_metric"):
        arrays["source_chol"] = sampler.proposal_metric.source_chol
        arrays["ridge_chol"] = sampler.proposal_metric.ridge_chol
    metadata["mode_jump_attempts"] = int(getattr(sampler, "mode_jump_attempts", 0))
    metadata["mode_jump_accepted"] = int(getattr(sampler, "mode_jump_accepted", 0))
    arrays["metadata"] = np.array(json.dumps(metadata))
    from ._backend.generic_model import save_npz
    save_npz(out / "STATE.npz", **arrays)


def load_state(out, sampler):
    cp = sampler.cp
    with np.load(out / "STATE.npz", allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        for name in ("x", "ll", "lp", "physical", "waves", "A", "B", "labels", "visited_hot", "round_trips"):
            setattr(sampler, name, cp.asarray(data[name]))
        sampler.swap_counts = data["swap_counts"].copy()
        sampler.scales = {name: cp.asarray(data["scales"][i])
                          for i, name in enumerate(metadata["scale_names"])}
        sampler.counts = metadata["counts"]
        sampler.iteration = int(metadata["iteration"])
        sampler.seed = int(metadata["seed"])
        sampler.rng.rng.bit_generator.state = metadata["rng_state"]
        for name in ("chol", "centers", "bank_chol", "aligned_chol"):
            if name in data:
                setattr(sampler, name, cp.asarray(data[name]))
        if "source_chol" in data:
            from .proposal_adaptation import ProposalMetric
            ProposalMetric(data["source_chol"], data["ridge_chol"]).install(sampler)
        sampler.mode_jump_attempts = int(metadata.get("mode_jump_attempts", 0))
        sampler.mode_jump_accepted = int(metadata.get("mode_jump_accepted", 0))
    return metadata

def official_primary(path, group):
    import h5py
    with h5py.File(path, "r") as f:
        key = group + "/posterior_samples"
        if key not in f:
            key = "posterior_samples"
        d = f[key][:]
    q = d["mass_ratio"]; a1 = d["a_1"]; a2 = d["a_2"]; t1 = d["tilt_1"]; t2 = d["tilt_2"]
    chi_eff = (a1 * np.cos(t1) + q * a2 * np.cos(t2)) / (1.0 + q)
    chi_p = np.maximum(a1 * np.sin(t1), q * (4 * q + 3) / (4 + 3 * q) * a2 * np.sin(t2))
    return np.column_stack([d["chirp_mass"], q, chi_eff, chi_p,
                            d["luminosity_distance"], np.cos(d["theta_jn"])])



def _mode_jump_internal(values, choice, cp):
    """Return a volume-preserving involution in the sampler coordinates."""
    transformed = values.copy()
    inclination = choice != 1
    sky = choice != 0
    inclination = cp.asarray(inclination)
    sky = cp.asarray(sky)
    transformed[..., 8] = cp.where(inclination, -transformed[..., 8], transformed[..., 8])
    # The sky coordinates are (time, right ascension, declination, psi).
    # Time stays fixed.  The other three operations are reflections or
    # periodic translations directly in the internal coordinates, so the map
    # is an involution with unit volume factor for the MH proposal.
    transformed[..., 12] = cp.where(sky, transformed[..., 12] + math.pi, transformed[..., 12])
    transformed[..., 13] = cp.where(sky, -transformed[..., 13], transformed[..., 13])
    transformed[..., 14] = cp.where(sky, -transformed[..., 14], transformed[..., 14])
    return transformed


def mode_jump(sampler, model, cp):
    """Apply a reversible global orientation/sky jump in sampler coordinates."""
    shape = sampler.physical.shape[:2]  # (groups, walkers)
    choice = sampler.rng.rng.integers(0, 3, size=shape)
    internal = _mode_jump_internal(sampler.x, choice, cp)
    internal = model.normalize_positions_device(internal)
    result = sampler.transport.evaluate(internal.reshape(-1, 55))
    ll = result["log_likelihood"].reshape(shape)
    lp = result["log_prior"].reshape(shape)
    ratio = sampler.beta[:, None] * (ll - sampler.ll) + (lp - sampler.lp)
    take = (cp.log(sampler.rng.random_sample(shape)) < ratio) & result["valid"].reshape(shape)
    candidate = internal.reshape(shape + (55,))
    sampler.x = cp.where(take[:, :, None], candidate, sampler.x)
    sampler.ll = cp.where(take, ll, sampler.ll)
    sampler.lp = cp.where(take, lp, sampler.lp)
    for field, key, extra in (("physical", "physical", (55,)),
            ("waves", "wave_at_reference", (2, -1)), ("A", "A", ()), ("B", "B", ())):
        value = getattr(sampler, field)
        candidate = result[key].reshape(*shape, *extra)
        setattr(sampler, field, cp.where(take[(...,) + (None,) * len(extra)], candidate, value))
    return int(cp.sum(take).get()), int(take.size)



def rebuild_with_layers(model, sampler, old_betas, new_betas, seed):
    """Rebuild the PT sampler with extra temperature layers, preserving states."""
    cp = sampler.cp
    old_x = sampler.x.get()
    cov = sampler.chol.get()
    cov = cov @ np.swapaxes(cov, -1, -2)
    idx = [int(np.argmin(np.abs(np.log(new_betas[j]) - np.log(old_betas))))
           for j in range(len(new_betas))]
    positions = old_x[idx].copy()
    covariances = cov[idx].copy()
    new = model._catalog_sampler_class(
        model, positions, covariances, new_betas, seed,
        anchors=positions, width=.35)
    new.iteration = sampler.iteration
    new.rng = sampler.rng
    new.swap_counts = np.zeros((len(new_betas) - 1, 2), dtype=np.int64)
    new.labels = cp.arange(len(new_betas) * new.walkers, dtype=cp.int64).reshape(len(new_betas), new.walkers)
    new.visited_hot = cp.zeros(len(new_betas) * new.walkers, dtype=cp.bool_)
    new.round_trips = cp.zeros(len(new_betas) * new.walkers, dtype=cp.int64)
    new.temperature_index = cp.arange(len(new_betas), dtype=cp.int64)
    return new


def insert_from_rates(model, sampler, betas, rates, threshold, capacity, swap_fn):
    """Insert midpoints, always reserving a slot for a cold hot-edge."""
    if capacity <= 0 or len(rates) == 0:
        return sampler, betas, []
    chosen = []
    hot = len(rates) - 1
    if rates[hot] < threshold:
        chosen.append(hot)
    for i in np.argsort(rates):
        i = int(i)
        if len(chosen) >= capacity:
            break
        if i in chosen:
            continue
        if rates[i] < threshold:
            chosen.append(i)
    if not chosen:
        return sampler, betas, []
    mids = [float(np.sqrt(betas[i] * betas[i + 1])) for i in chosen]
    old = betas.copy()
    new = np.sort(np.r_[betas, mids])[::-1]
    sampler = rebuild_with_layers(model, sampler, old, new, sampler.seed)
    sampler.swap_temperatures = lambda: swap_fn(sampler)
    sampler.mode_jump_attempts = 0
    sampler.mode_jump_accepted = 0
    return sampler, new, mids

def waveform_backend(name, requested, reference):
    if name == "IMRPhenomD" and reference != 20.0:
        return "cpu"
    return requested


def bind_waveform(model, info, backend, pool, gpu_split, prepare_threads):
    import cupy as cp
    from .native_models import NATIVE_MODELS, make_native

    if gpu_split < 0:
        raise ValueError("--gpu-split must be nonnegative")
    if backend in ("cuda", "split"):
        if NATIVE_MODELS[info["name"]] is not None:
            old = model.waveform
            model.waveform = make_native(info["name"], model.frequency,
                                         model.contract["reference_frequency"])
            old.close()
        model.waveform.prepare_threads = prepare_threads
    if backend == "cuda":
        return
    native = model.waveforms_device

    def waveforms(physical):
        n = len(physical)
        if not n:
            return cp.empty((0, 2, model.frequency.size), dtype=cp.complex128)
        g = min(gpu_split, n) if backend == "split" else 0
        if g == n:
            return native(physical)
        rows = model.raw_coordinates(physical[g:]).get()
        if not g:
            return cp.asarray(pool.prepare(rows), blocking=True)
        pending = pool.prepare_async(rows)
        try:
            gpu_wave = native(physical[:g])
        finally:
            cpu_rows = pool.wait(*pending)
        return cp.concatenate((gpu_wave, cp.asarray(cpu_rows, blocking=True)))

    model.waveforms_device = waveforms


def check_waveform_resume(setup, name, backend, reference, fixed):
    if (setup.get("waveform_approximant") != name or setup.get("waveform_backend") != backend
            or setup.get("fixed_parameters", {}) != {str(k): v for k, v in fixed.items()}):
        raise ValueError("checkpoint waveform settings differ from requested settings")
    version = setup.get("waveform_recipe_version")
    if version == 2 and setup.get("reference_frequency") == reference:
        return
    changed = (reference != 20.0 or (backend == "split" and name != "IMRPhenomXPHM")
               or (backend == "cpu" and name in ("IMRPhenomXP", "TaylorF2")))
    if version is not None or changed:
        raise ValueError("checkpoint waveform recipe has changed; start a fresh run")



def run_recipe(args, spec, backend, reference, fixed):
    from ._backend.generic_model import sha

    names = ("event", "seed", "walkers", "spin_mode", "spin_directed_scale",
             "waveform_approximant", "mode_jump_every", "evidence")
    recipe = {name: getattr(args, name) for name in names}
    recipe.update(backend=backend, reference_frequency=reference,
                  fixed={str(key): value for key, value in fixed.items()},
                  prepared_input_sha256=spec["prepared_input_sha256"],
                  event_preparation_sha256=sha(Path(spec["source_root"]) / "results/EVENT_PREPARATION.json"),
                  spin_source_sha256=sha(Path(__file__).with_name("spin_mode.py")))
    return recipe


def verify_resume_recipe(out, recipe):
    from ._backend.generic_model import read

    saved = read(out / "SETUP.json").get("run_recipe")
    if saved is not None and saved != recipe:
        raise ValueError("checkpoint sampling recipe differs from this invocation")

def _main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--event")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--warmup", type=int, default=1024)
    ap.add_argument("--proposal-warmup", type=int, default=2048,
                    help="discarded sweeps used to learn joint source/ridge proposals")
    ap.add_argument("--spin-mode", choices=("cd_swap", "cauchy_extra", "none"),
                    default=os.environ.get("GWPT_SPIN_MODE", "cd_swap"))
    ap.add_argument("--spin-directed-scale", type=float,
                    default=float(os.environ.get("GWPT_SPIN_DIRECTED_SCALE", "2.0")))
    ap.add_argument("--min-spin-sweep-ess", type=float, default=100.0)
    ap.add_argument("--min-retained", type=int, default=5000)
    ap.add_argument("--max-retained", type=int, default=5000)
    ap.add_argument("--check-every", type=int, default=2048)
    ap.add_argument("--checkpoint-every", type=int, default=2048)
    ap.add_argument("--betas", default="1.0,0.72,0.5,0.33,0.2,0.1,0.035,0.02")
    ap.add_argument("--seed", type=int, default=2026102301)
    ap.add_argument("--adapt-every", type=int, default=128)
    ap.add_argument("--target-swap", type=float, default=0.25)
    ap.add_argument("--min-beta", type=float, default=0.01)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mode-jump-every", type=int, default=32)
    ap.add_argument("--max-layers", type=int, default=12)
    ap.add_argument("--walkers", type=int, default=32, choices=(32, 64))
    ap.add_argument("--insert-swap", type=float, default=0.05)
    ap.add_argument("--hot-adapt-threshold", type=float, default=0.03,
                    help="extend the hot end when the hottest-edge swap rate is below this")
    ap.add_argument("--hot-adapt-factor", type=float, default=5.0)
    ap.add_argument("--hot-min-beta", type=float, default=1e-3)
    ap.add_argument("--max-hot-layers", type=int, default=3)
    ap.add_argument("--hot-settle", type=int, default=256)
    ap.add_argument("--evidence", action="store_true",
                    help="accumulate thermodynamic-integration evidence during retained sweeps (no extra likelihood calls)")
    ap.add_argument("--evidence-layers", type=int, default=0,
                    help="0 (default) = evidence off; >0 enables evidence with a fixed N-level geometric ladder (N=20 high-accuracy, ~2-4x slower)")
    ap.add_argument("--evidence-prior-samples", type=int, default=512)
    ap.add_argument("--evidence-bootstrap", type=int, default=200)
    ap.add_argument("--settle-sweeps", type=int, default=0)
    ap.add_argument("--second-settle", type=int, default=0)
    ap.add_argument("--waveform-backend", choices=("cuda", "cpu", "split"), default="cpu")
    ap.add_argument("--waveform-approximant", default="IMRPhenomXPHM",
                    help="registered waveform name (see --list-waveforms); cpu backend supports all")
    ap.add_argument("--list-waveforms", action="store_true", help="print the waveform registry and exit")
    ap.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE",
                    help="fix a waveform parameter (canonical name or alias); repeatable")

    ap.add_argument("--cpu-workers", default="auto", help="auto|max|<int>; clamped to logical cores")
    ap.add_argument("--cpu-chunk", type=int, default=2)
    ap.add_argument("--gpu-split", type=int, default=32)
    ap.add_argument("--prepare-threads", type=int, default=4, choices=(1, 2, 4, 8, 16, 32))
    ap.add_argument("--min-bulk-ess", type=float, default=1000.0)
    ap.add_argument("--max-rhat", type=float, default=1.03)
    ap.add_argument("--max-split-half", type=float, default=0.5, help="0 disables; e.g. 0.5")

    args = ap.parse_args(argv)
    global STOP
    STOP = False
    positive = (args.max_retained, args.min_retained, args.check_every, args.adapt_every)
    if min(positive) <= 0 or args.min_retained > args.max_retained:
        ap.error("retained budgets and check intervals must be positive and ordered")
    if args.warmup < 0 or args.proposal_warmup < 0:
        ap.error("warmup budgets must be nonnegative")
    if not math.isfinite(args.spin_directed_scale) or args.spin_directed_scale <= 0:
        ap.error("spin-directed-scale must be positive and finite")
    if args.evidence_layers >= 2:
        args.evidence = True
        _n = int(args.evidence_layers)
        _beta_min = 1e-3 if _n >= 16 else 0.02
        args.betas = ",".join(f"{x:.10g}" for x in np.geomspace(1.0, _beta_min, _n))
        args.max_layers = _n
        args.insert_swap = 0.0
        args.max_hot_layers = 0
        args.adapt_every = 10 ** 9
        args.min_beta = _beta_min
        print("WARNING: high-accuracy evidence mode: fixed {}-level ladder, beta_min={:g}. ".format(_n, _beta_min)
              + "About 2-4x slower than the default 8-level quick mode. The quoted error is statistical only; "
              + "expected ladder discretization bias ~{:.2f} (calibrated on an analytic Gaussian; real targets may differ). ".format(0.05 if _n >= 16 else 0.15)
              + "No external reference (e.g., Bilby) is included, so validate before publication.", flush=True)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    warmup_sweeps = args.warmup

    if not args.list_waveforms and (args.manifest is None or args.event is None or args.out is None):
        ap.error("--manifest, --event and --out are required (except with --list-waveforms)")
    if args.list_waveforms:
        print("%-16s %-22s %-6s %-6s %-6s %s" % ("name", "family", "prec", "HM", "cuda", "notes"))
        for info in list_waveforms():
            print("%-16s %-22s %-6s %-6s %-6s %s" % (
                info["name"], info["family"], info["precession"], info["higher_modes"],
                info["native_cuda"], info["notes"]))
        return
    try:
        wf_info = get_waveform(args.waveform_approximant)
    except KeyError as exc:
        raise SystemExit(str(exc))
    if args.waveform_backend in ("cuda", "split") and not wf_info["native_cuda"]:
        raise SystemExit(f"{wf_info['name']} has no native CUDA implementation; use --waveform-backend cpu")
    fixed = {}
    fixable = {"chirp_mass", "mass_ratio", "a_1", "a_2", "tilt_1", "tilt_2",
               "phi_12", "phi_jl", "theta_jn", "phase", "luminosity_distance"}
    for item in args.fix:
        if "=" not in item:
            raise SystemExit(f"--fix expects NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        try:
            canon = [k for k, _ in CANONICAL_PARAMETERS][parameter_index(name)]
        except KeyError as exc:
            raise SystemExit(str(exc))
        if canon not in fixable:
            raise SystemExit(f"{canon} enters through the detector projection/time shift, not the waveform; "
                             "fixing it is not supported by the raw-coordinate hook yet")
        fixed[parameter_index(canon)] = float(value)
    print("waveform:", wf_info["name"], "| family:", wf_info["family"], "| lal:", wf_info["lal"],
          "| fixed:", fixed, flush=True)
    from ._backend import generic_model
    spec = generic_model.event_spec(args.manifest, args.event)
    spec.setdefault("seed", args.seed)
    reference = float(generic_model.read(Path(spec["source_root"]) / "results/EVENT_PREPARATION.json")["reference_frequency"])
    backend = waveform_backend(wf_info["name"], args.waveform_backend, reference)
    if backend != args.waveform_backend:
        print(f"Using LAL {wf_info['name']} at {reference} Hz (W01 CUDA requires 20 Hz)", flush=True)
    if args.gpu_split < 0:
        ap.error("--gpu-split must be nonnegative")
    if args.resume:
        check_waveform_resume(generic_model.read(args.out / "SETUP.json"), wf_info["name"],
                              args.waveform_backend, reference, fixed)
    cpu_workers, cpu_info = resolve_cpu_workers(args.cpu_workers)
    print(f"CPU topology: physical={cpu_info['physical']} logical={cpu_info['logical']} "
          f"max selectable={cpu_info['max_selectable']}; requested={cpu_info['requested']} -> using={cpu_workers}", flush=True)
    for _note in cpu_info["notes"]:
        print("CPU note:", _note, flush=True)
    pool = None
    if backend in ("cpu", "split"):
        from . import hybrid_common as hc
        with np.load(str(Path(spec["source_root"]) / "inputs" / "EVENT_PREPARED.npz"),
                     allow_pickle=False) as _d:
            _freq = np.asarray(_d["frequency"], dtype=np.float64).copy()
        capacity = max(512, max(args.max_layers, len(args.betas.split(","))) * args.walkers)
        pool = hc.CpuWavePool(cpu_workers, max_states=capacity, chunk=args.cpu_chunk, freq=_freq,
                              approximant=wf_info["lal"], aligned_only=wf_info["aligned_only"],
                              reference_frequency=reference)
        _RESOURCES["pool"] = pool
    import cupy as cp
    from ._backend.generic_model import create_event, make_sampler, read, sha

    out = args.out
    if args.resume:
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "STATE.npz").exists():
            raise SystemExit("resume requested but STATE.npz is missing")
    else:
        out.mkdir(parents=True, exist_ok=False)
    recipe = run_recipe(args, spec, backend, reference, fixed)
    if args.resume:
        verify_resume_recipe(out, recipe)
    began = time.perf_counter()
    (out / "PROGRESS.json").write_text(json.dumps({"status": "SETUP"}) + "\n")

    def mark(text):
        (out / "PROGRESS.json").write_text(json.dumps({"status": text, "seconds": time.perf_counter() - began}) + "\n")
        print(text, flush=True)
    mark("CREATE_EVENT_START")
    model, provenance = create_event(spec)
    _RESOURCES["model"] = model
    if fixed:
        _orig_raw = model.raw_coordinates
        _fixed = dict(fixed)
        def _raw_fixed(physical, _orig=_orig_raw, _fix=_fixed):
            physical = physical.copy()
            for _idx, _val in _fix.items():
                physical[..., _idx] = _val
            return _orig(physical)
        model.raw_coordinates = _raw_fixed
    bind_waveform(model, wf_info, backend, pool, args.gpu_split, args.prepare_threads)
    mark("CREATE_EVENT_DONE")
    opt_status = sampler_opt.install(model)
    print("sampler_opt:", opt_status, flush=True)
    (out / "OPTIMIZATION.json").write_text(json.dumps(opt_status, indent=2) + "\n")
    base_sampler, cov4, receipt = make_sampler(model, spec)
    from .spin_mode import maybe_install_spin_mode
    spin_mode = maybe_install_spin_mode(model, args.spin_directed_scale, args.spin_mode)
    if spin_mode:
        print("spin proposal mode:", spin_mode, flush=True)
    mark("MAKE_SAMPLER_DONE")
    betas = np.array([float(x) for x in args.betas.split(",")], dtype=np.float64)
    assert betas[0] == 1.0 and np.all(np.diff(betas) < 0) and len(betas) >= 5
    positions4, _, _, _ = model._catalog_initialization
    # Repeat the selected initial blocks when a larger walker count is requested.
    base_betas = np.array([1.0, 0.5, 0.2, 0.1])
    pick = np.array([int(np.argmin(np.abs(np.log(betas[i]) - np.log(base_betas))))
                     for i in range(len(betas))])
    base_walkers = positions4.shape[1]
    if args.walkers % base_walkers:
        raise SystemExit("walkers must be a multiple of the 32-walker base block")
    repeats = args.walkers // base_walkers
    blocks, covs = [], []
    for i in pick:
        blocks.append(np.concatenate([positions4[i]] * repeats, axis=0))
        covs.append(np.concatenate([cov4[i]] * repeats, axis=0))
    positionsN = np.stack(blocks)
    covN = np.stack(covs)
    if args.resume:
        with np.load(out / "STATE.npz", allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            betas = np.asarray(metadata["betas"], dtype=float)
            positionsN = saved["x"].copy()
            if positionsN.shape[1] != args.walkers:
                raise ValueError("checkpoint walker count differs")
            chol = saved["chol"] if "chol" in saved else None
            covN = (chol @ chol.swapaxes(-1, -2) if chol is not None else
                    np.broadcast_to(cov4[0, 0], (*positionsN.shape[:2], 14, 14)).copy())
    sampler = model._catalog_sampler_class(
        model, positionsN, covN, betas, args.seed,
        anchors=positionsN, width=.35)
    sampler.swap_counts = np.zeros((len(betas)-1, 2), dtype=np.int64)
    sampler.labels = cp.arange(len(betas) * sampler.walkers, dtype=cp.int64).reshape(len(betas), sampler.walkers)
    sampler.visited_hot = cp.zeros(len(betas) * sampler.walkers, dtype=cp.bool_)
    sampler.round_trips = cp.zeros(len(betas) * sampler.walkers, dtype=cp.int64)
    sampler.temperature_index = cp.arange(len(betas), dtype=cp.int64)
    sampler.seed = args.seed
    sampler.iteration = 0
    sampler.rng.seed(sampler.seed)
    sampler.mode_jump_attempts = 0
    sampler.mode_jump_accepted = 0

    def swap_temperatures(s):
        if sampler_opt.enabled():
            return sampler_opt.swap_temperatures(s)
        cp = __import__("cupy")
        for level in range(s.iteration % 2, s.temperatures - 1, 2):
            a = cp.arange(s.ensembles) * s.temperatures + level
            b = a + 1
            key = f"{s.seed}:{s.iteration}:swap:{level}".encode()
            s.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
            perm = cp.argsort(s.rng.random_sample((s.ensembles, s.walkers)), axis=1)
            w = cp.arange(s.walkers)[None, :]
            aa = a[:, None]; bb = b[:, None]
            logratio = (s.betas[level] - s.betas[level + 1]) * (s.ll[bb, perm] - s.ll[aa, w])
            take = cp.log(s.rng.random_sample(logratio.shape)) < logratio
            s.swap_counts[level] += [int(take.sum()), take.size]
            for field in ("x", "physical", "ll", "lp", "waves", "A", "B", "labels"):
                values = getattr(s, field)
                left = values[aa, w].copy(); right = values[bb, perm].copy()
                mask = take[(...,) + (None,) * (left.ndim - 2)]
                values[aa, w] = cp.where(mask, right, left)
                values[bb, perm] = cp.where(mask, left, right)
        hot = s.labels[-1].ravel(); cold = s.labels[0].ravel()
        s.visited_hot[hot] = True
        returning = cold[s.visited_hot[cold]]
        s.round_trips[returning] += 1
        s.visited_hot[returning] = False

    # AlignedRidgeSampler.step already calls self.swap_temperatures(); replace
    # the single-temperature override on the instance, not the class.
    sampler.swap_temperatures = lambda: swap_temperatures(sampler)

    (out / "SETUP.json").write_text(json.dumps({
        "run_recipe": recipe,
        "spin_mode": args.spin_mode, "spin_directed_scale": args.spin_directed_scale,
        "waveform_recipe_version": 2, "reference_frequency": reference,
        "effective_waveform_backend": backend,
        "event": args.event, "initial_betas": [float(x) for x in args.betas.split(",")],
        "final_betas": betas.tolist(), "warmup": warmup_sweeps,
        "proposal_warmup": args.proposal_warmup,
        "min_retained": args.min_retained, "max_retained": args.max_retained,
        "check_every": args.check_every, "seed": sampler.seed, "max_layers": args.max_layers, "insert_swap": args.insert_swap,
        "spec_seed": spec.get("seed"), "reference_path": spec.get("reference_path"),
        "reference_group": spec.get("reference_group", "C00:IMRPhenomXPHM-SpinTaylor"),
        "adaptive_ladder": {"adapt_every": args.adapt_every, "target_swap": args.target_swap,
                            "min_beta": args.min_beta, "frozen_after_warmup": True},
        "waveform_backend": args.waveform_backend, "waveform_approximant": wf_info["name"], "waveform_family": wf_info["family"], "fixed_parameters": {str(k): v for k, v in fixed.items()}, "cpu_workers": cpu_workers, "cpu_topology": cpu_info, "gate": {"min_bulk_ess": args.min_bulk_ess, "max_rhat": args.max_rhat, "max_split_half": args.max_split_half},
        "cpu_chunk": args.cpu_chunk, "gpu_split": args.gpu_split,
        "prepare_threads": args.prepare_threads,
    }, indent=2) + "\n")

    started = time.perf_counter()
    last_counts = sampler.swap_counts.copy()
    updates = 0
    for k in range(0 if args.resume else args.warmup):
        if STOP:
            break
        sampler.step(True)
        if (k + 1) % args.adapt_every == 0:
            delta = sampler.swap_counts - last_counts
            rates = delta[:, 0] / np.maximum(delta[:, 1], 1)
            gaps = -np.diff(betas)
            eta = 0.5 / (1.0 + updates / 16.0) ** 0.6
            gaps = np.exp(np.log(np.maximum(gaps, 1e-12)) + eta * (rates - args.target_swap))
            gaps = np.maximum(gaps, 1e-6)
            gaps *= (1.0 - args.min_beta) / gaps.sum()
            betas = np.concatenate(([1.0], 1.0 - np.cumsum(gaps)))
            betas[-1] = args.min_beta
            assert np.all(np.diff(betas) < 0)
            sampler.betas = betas
            sampler.beta = cp.asarray(betas)
            last_counts = sampler.swap_counts.copy()
            updates += 1
            (out / "PROGRESS.json").write_text(json.dumps({
                "status": "ADAPTING_LADDER", "sweeps": k + 1,
                "betas": betas.tolist(), "rates": rates.tolist(),
                "swap_counts": sampler.swap_counts.tolist(),
                "seconds": time.perf_counter() - started}) + "\n")
        if (k + 1) % 128 == 0:
            (out / "PROGRESS.json").write_text(json.dumps({
                "status": "WARMUP", "sweeps": k + 1, "seconds": time.perf_counter() - started,
                "betas": betas.tolist(), "swap_counts": sampler.swap_counts.tolist()}) + "\n")
    warm_seconds = time.perf_counter() - started
    insertion_record = []
    if not args.resume and args.max_hot_layers > 0:
        hot_layers = 0
        while len(betas) < args.max_layers and hot_layers < args.max_hot_layers:
            before = sampler.swap_counts.copy()
            for _ in range(args.hot_settle):
                sampler.step(False)
            recent = sampler.swap_counts - before
            rates = recent[:, 0] / np.maximum(recent[:, 1], 1)
            hottest = float(rates[-1])
            if hottest >= args.hot_adapt_threshold:
                break
            new_beta = max(betas[-1] / args.hot_adapt_factor, args.hot_min_beta)
            if new_beta >= betas[-1]:
                break
            old_betas = betas.copy()
            sampler = rebuild_with_layers(model, sampler, old_betas, np.r_[old_betas, new_beta], sampler.seed)
            sampler.swap_temperatures = lambda: swap_temperatures(sampler)
            sampler.mode_jump_attempts = 0
            sampler.mode_jump_accepted = 0
            betas = np.r_[old_betas, new_beta]
            hot_layers += 1
            insertion_record.append({"hot_extension": True, "round": -hot_layers,
                                     "old_betas": old_betas.tolist(), "new_betas": betas.tolist(),
                                     "hottest_rate": hottest,
                                     "hot_settle_sweeps": args.hot_settle})
            (out / "PROGRESS.json").write_text(json.dumps({
                "status": "HOT_EXTENDING", "layers": len(betas),
                "betas": betas.tolist(), "hottest_rate": hottest}) + "\n")
    if not args.resume:
        for round_index in range(2):
            if len(betas) >= args.max_layers:
                break
            if round_index == 0 and args.settle_sweeps > 0:
                before = sampler.swap_counts.copy()
                for _ in range(args.settle_sweeps):
                    sampler.step(False)
                recent = sampler.swap_counts - before
            elif round_index == 1 and args.second_settle > 0:
                before = sampler.swap_counts.copy()
                for _ in range(args.second_settle):
                    sampler.step(False)
                recent = sampler.swap_counts - before
            else:
                recent = sampler.swap_counts
            rates = recent[:, 0] / np.maximum(recent[:, 1], 1)
            capacity = args.max_layers - len(betas)
            old = betas.copy()
            sampler, betas, mids = insert_from_rates(
                model, sampler, betas, rates, args.insert_swap, capacity, swap_temperatures)
            if not mids:
                break
            insertion_record.append({
                "round": round_index + 1,
                "old_betas": old.tolist(),
                "rates": rates.tolist(),
                "inserted_midpoints": mids,
                "new_betas": betas.tolist(),
            })
            last_counts = np.zeros_like(sampler.swap_counts)
            updates = 0
        if insertion_record:
            (out / "LAYER_INSERTION.json").write_text(
                json.dumps({"rounds": insertion_record}, indent=2) + "\n")
    warm_seconds = time.perf_counter() - started
    proposal_metric = None
    proposal_warmup_seconds = 0.0
    proposal_receipt = {"enabled": False, "sweeps": 0}
    proposal_path = out / "PROPOSAL.npz"
    if not args.resume and args.proposal_warmup > 0:
        from .proposal_adaptation import learn_proposals

        proposal_started = time.perf_counter()

        def proposal_progress(status, sweeps):
            (out / "PROGRESS.json").write_text(json.dumps({
                "status": status, "proposal_warmup_sweeps": int(sweeps),
                "proposal_warmup_total": int(args.proposal_warmup),
                "seconds": time.perf_counter() - started}) + "\n")
            print(status, sweeps, flush=True)

        proposal_metric = learn_proposals(
            sampler, args.proposal_warmup, lambda: STOP, proposal_progress)
        proposal_warmup_seconds = time.perf_counter() - proposal_started
        if proposal_metric is None:
            raise SystemExit("proposal warmup interrupted before a frozen metric was produced")
        proposal_metric.save(proposal_path)
        proposal_receipt = {
            "enabled": True, "sweeps": int(args.proposal_warmup),
            "seconds": float(proposal_warmup_seconds),
            "path": str(proposal_path), "sha256": sha(proposal_path),
            "frozen_before_retained": True,
            "temperatures": int(sampler.temperatures),
        }
    n0 = 0
    if args.resume:
        meta = load_state(out, sampler)
        betas = np.asarray(meta["betas"], dtype=np.float64)
        sampler.betas = betas
        sampler.beta = cp.asarray(betas)
        sampler.temperature_index = cp.arange(sampler.groups, dtype=cp.int64) % sampler.temperatures
        warm_seconds = float(meta["warm_seconds"])
        updates = int(meta["updates"])
        last_counts = np.asarray(meta["last_counts"], dtype=np.int64)
        n0 = int(meta["retained"])
        if n0 >= args.max_retained:
            raise SystemExit(f"checkpoint already has {n0} >= max-retained {args.max_retained}")
        if hasattr(sampler, "proposal_metric"):
            proposal_metric = sampler.proposal_metric
            proposal_receipt = {"enabled": True, "loaded_from_checkpoint": True,
                                "frozen_before_retained": True,
                                "temperatures": int(sampler.temperatures)}
        elif proposal_path.exists():
            from .proposal_adaptation import ProposalMetric

            proposal_metric = ProposalMetric.load(proposal_path)
            proposal_metric.install(sampler)
            proposal_receipt = {
                "enabled": True, "sweeps": int(args.proposal_warmup),
                "path": str(proposal_path), "sha256": sha(proposal_path),
                "frozen_before_retained": True,
                "temperatures": int(sampler.temperatures),
                "loaded_on_resume": True,
            }
        elif args.proposal_warmup > 0:
            raise SystemExit("resume requested with proposal-warmup, but PROPOSAL.npz is missing")

    physical_gpu = cp.empty((args.max_retained, 1, sampler.walkers, 55), dtype=cp.float64)
    ti_series = cp.zeros((args.max_retained, len(betas)), dtype=cp.float64) if args.evidence else None
    log_likelihood_gpu = cp.empty((args.max_retained, 1, sampler.walkers), dtype=cp.float64)
    stop = args.max_retained
    converged = False
    paused = False
    gate_at_stop = None
    if n0:
        with np.load(out / "DRAWS.npz", allow_pickle=False) as data:
            physical_gpu[:n0] = cp.asarray(data["physical"][:n0])
            log_likelihood_gpu[:n0] = cp.asarray(data["log_likelihood"][:n0])
    started = time.perf_counter()
    for n in range(n0, args.max_retained):
        sampler.step(False)
        physical_gpu[n] = sampler.physical[0:1]
        log_likelihood_gpu[n] = sampler.ll[0:1]
        if args.evidence:
            ti_series[n] = sampler.ll.mean(axis=1)
        if args.mode_jump_every > 0 and (n + 1) % args.mode_jump_every == 0:
            accepted, attempted = mode_jump(sampler, model, cp)
            sampler.mode_jump_attempts += attempted
            sampler.mode_jump_accepted += accepted
        if STOP:
            stop = n + 1
            paused = True
            break
        if (n + 1) % 256 == 0:
            (out / "PROGRESS.json").write_text(json.dumps({
                "status": "RETAINED", "sweeps": n + 1,
                "seconds": time.perf_counter() - started,
                "steps_per_second": (n + 1) / (time.perf_counter() - started),
                "swap_counts": sampler.swap_counts.tolist()}) + "\n")
        if (n + 1) >= args.min_retained and ((n + 1) % args.check_every == 0 or n + 1 == args.max_retained):
            gate_at_stop = primary_gate(cp.asnumpy(physical_gpu[:n+1]), args.min_bulk_ess, args.max_rhat,
                                        args.max_split_half if args.max_split_half > 0 else None,
                                        min_spin_sweep_ess=args.min_spin_sweep_ess)
            (out / "PROGRESS.json").write_text(json.dumps({
                "status": "CHECKING_CONVERGENCE", "sweeps": n + 1,
                "gate_passed": gate_at_stop["passed"],
                "max_rhat": gate_at_stop["largest_finite_rhat"],
                "min_bulk": gate_at_stop["minimum_finite_bulk_ess"],
                "min_tail": gate_at_stop["minimum_finite_tail_ess"],
                "swap_counts": sampler.swap_counts.tolist()}) + "\n")
            if gate_at_stop["passed"]:
                stop = n + 1
                converged = True
                break
        if args.checkpoint_every > 0 and (n + 1) % args.checkpoint_every == 0 and (n + 1) < args.max_retained:
            generic_model.save_npz(out / "DRAWS.npz", physical=cp.asnumpy(physical_gpu[:n+1]),
                     log_likelihood=cp.asnumpy(log_likelihood_gpu[:n+1]), retained=n+1)
            save_state(out, sampler, betas, n+1, warm_seconds, updates, last_counts)
    retained_seconds = time.perf_counter() - started
    physical = cp.asnumpy(physical_gpu[:stop])
    log_likelihood = cp.asnumpy(log_likelihood_gpu[:stop])
    generic_model.save_npz(out / "DRAWS.npz", physical=physical, log_likelihood=log_likelihood, retained=stop)
    save_state(out, sampler, betas, stop, warm_seconds, updates, last_counts)

    if args.evidence:
        from ._backend.generic_model import _broad_ordinary
        n_used = stop - n0
        series = cp.asnumpy(ti_series[n0:stop])
        np.savez(out / "EVIDENCE_SERIES.npz", series=series, betas=np.asarray(betas, dtype=np.float64))
        means = series.mean(axis=0)
        b = np.asarray(betas, dtype=np.float64)
        order = np.argsort(b)
        lnz_trunc = float(np.trapz(means[order], x=b[order]))
        per_prior = max(1, int(args.evidence_prior_samples) // 128)
        prior_lnls = []
        for si in range(per_prior):
            ordinary, _seeds = _broad_ordinary(model, int(spec.get("seed", 2026102114)) + 100003 + si)
            phys, _lp, valid = model.physical_from_internal(cp.asarray(ordinary.reshape(-1, 55)), cp)
            llp = model.likelihood_from_waveforms_device(phys, model.waveforms_device(phys))
            llp = cp.asnumpy(llp).reshape(-1)
            valid = cp.asnumpy(valid).reshape(-1)
            prior_lnls.append(llp[valid])
        prior_lnl = float(np.concatenate(prior_lnls).mean())
        lnz = lnz_trunc + 0.5 * float(b.min()) * (prior_lnl + float(means[order][0]))
        rng = np.random.default_rng(20261126)
        block = max(10, min(200, max(1, n_used // 20)))
        nb = max(1, n_used // block)
        boots = []
        for _ in range(int(args.evidence_bootstrap)):
            starts = rng.integers(0, max(1, n_used - block), size=nb)
            idx = np.concatenate([np.arange(st, min(st + block, n_used)) for st in starts])
            m = series[idx].mean(axis=0)
            boots.append(float(np.trapz(m[order], x=b[order]) + 0.5 * float(b.min()) * (prior_lnl + float(m[order][0]))))
        boots = np.asarray(boots)
        _layers = int(len(b))
        evidence_record = {
            "method": "thermodynamic_integration_mean_logL",
            "mode": "fixed_geometric_{}".format(_layers) if args.evidence_layers >= 2 else "quick_production_ladder",
            "ladder_layers": _layers,
            "beta_min": float(b.min()),
            "expected_ladder_bias": 0.05 if _layers >= 16 else (0.15 if _layers >= 8 else 0.2),
            "warning": ("Statistical error only; ladder discretization bias is not included. "
                        "No external reference (e.g., Bilby) is included; validate before publication."),
            "lnZ": lnz,
            "lnZ_truncated": lnz_trunc,
            "lnZ_error_bootstrap": float(boots.std(ddof=1)) if len(boots) > 1 else None,
            "betas": [float(x) for x in b],
            "mean_logL_per_beta": [float(x) for x in means[order]],
            "prior_mean_logL": prior_lnl,
            "prior_samples": int(sum(len(x) for x in prior_lnls)),
            "retained_sweeps": int(n_used),
            "block_size": int(block),
            "bootstrap": int(args.evidence_bootstrap),
            "note": "0..beta_min integrated with the prior mean logL endpoint; ladder has 8-12 levels so the Z integral is coarse",
        }
        (out / "EVIDENCE.json").write_text(json.dumps(evidence_record, indent=2) + "\n")
        print("evidence:", json.dumps({k: evidence_record[k] for k in ("lnZ", "lnZ_error_bootstrap", "prior_mean_logL")}), flush=True)

    # Optional released-posterior comparison.
    reference = Path(spec["reference_path"]) if spec.get("reference_path") else None
    group = spec.get("reference_group", "C00:IMRPhenomXPHM-SpinTaylor")
    official = official_primary(reference, group) if reference else None
    ours = physical[:, 0].reshape(-1, 55)
    q = ours[:, 1]; a1 = ours[:, 2]; a2 = ours[:, 3]; t1 = ours[:, 4]; t2 = ours[:, 5]
    chi_eff = (a1 * np.cos(t1) + q * a2 * np.cos(t2)) / (1 + q)
    chi_p = np.maximum(a1 * np.sin(t1), q * (4 * q + 3) / (4 + 3 * q) * a2 * np.sin(t2))
    cuda = np.column_stack([ours[:, 0], q, chi_eff, chi_p, ours[:, 10], np.cos(ours[:, 8])])
    names = ["chirp_mass", "mass_ratio", "chi_eff", "chi_p", "luminosity_distance", "cos_theta_jn"]
    comparison = {}
    for j, name in enumerate(names if official is not None else []):
        qo = np.quantile(cuda[:, j], [.16, .5, .84])
        qf = np.quantile(official[:, j], [.16, .5, .84])
        sd = (qf[2] - qf[0]) / 2
        comparison[name] = {
            "cuda_q16_q50_q84": qo.tolist(), "official_q16_q50_q84": qf.tolist(),
            "median_difference": float(qo[1] - qf[1]),
            "official_sd": float(sd),
            "median_difference_over_official_sd": float((qo[1] - qf[1]) / max(sd, 1e-30)),
            "wasserstein_over_official_sd": float(wasserstein_distance(cuda[:, j], official[:, j]) / max(sd, 1e-30)),
        }
    try:
        make_corner(physical, out / "CORNER.png", f"{args.event} cold posterior, betas={betas.tolist()}, {stop} retained", max_samples=30000)
        corner = "CORNER.png"
    except Exception as error:
        corner = f"FAILED: {error!r}"
    report = {
        "status": ("PAUSED" if paused else ("CONVERGED_MAIN_POSTERIOR" if converged else "MAX_RETAINED_WITHOUT_CONVERGENCE")),
        "event": args.event, "initial_betas": [float(x) for x in args.betas.split(",")],
        "final_betas": betas.tolist(),
        "warmup_sweeps": warmup_sweeps, "retained_sweeps": stop,
        "max_retained": args.max_retained, "min_retained": args.min_retained,
        "check_every": args.check_every, "converged": converged,
        "stop_gate": gate_at_stop,
        "warmup_seconds": warm_seconds, "proposal_warmup_seconds": proposal_warmup_seconds,
        "proposal": proposal_receipt, "retained_seconds": retained_seconds,
        "retained_steps_per_second": (stop - n0) / retained_seconds, "resumed_from": n0,
        "mode_jump": {"attempted": int(sampler.mode_jump_attempts),
                      "accepted": int(sampler.mode_jump_accepted),
                      "every": args.mode_jump_every},
        "swap": {"accepted": int(sampler.swap_counts.sum(axis=0)[0]),
                 "proposed": int(sampler.swap_counts.sum(axis=0)[1]),
                 "acceptance": float(sampler.swap_counts.sum(axis=0)[0] / max(int(sampler.swap_counts.sum(axis=0)[1]), 1)),
                 "by_pair": (sampler.swap_counts[:, 0] / np.maximum(sampler.swap_counts[:, 1], 1)).tolist(),
                 "hot_to_cold_returns": int(sampler.round_trips.sum())},
        "official_reference": ({"path": str(reference), "group": group, "samples": int(official.shape[0])}
                               if official is not None else None),
        "comparison": comparison, "corner": corner,
        "source_receipt": {key: value for key, value in receipt.items() if key != "initial_ordinary"},
        "run_recipe": recipe, "spin_mode": args.spin_mode,
        "spin_directed_scale": args.spin_directed_scale,
        "proposal_counts": sampler.counts,
    }
    (out / "REPORT.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    (out / "DONE.json").write_text(json.dumps({"status": "DONE", "seconds": time.perf_counter() - began}) + "\n")
    print(json.dumps({"status": report["status"], "retained": stop, "gate": gate_at_stop and gate_at_stop["passed"],
                      "seconds": retained_seconds, "comparison": comparison}, indent=2))


_RESOURCES = {}


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    lock = None
    try:
        if "--out" in arguments and "--list-waveforms" not in arguments:
            from .run_lock import acquire
            lock = acquire(Path(arguments[arguments.index("--out") + 1]))
        return _main(arguments)
    except Exception:
        if "--out" in arguments:
            out = Path(arguments[arguments.index("--out") + 1])
            if lock is not None and out.is_dir() and _RESOURCES.get("model") is not None:
                from ._backend.generic_model import write
                write(out / "ERROR.json", {"status": "FAILED", "traceback": traceback.format_exc()})
        raise
    finally:
        model = _RESOURCES.pop("model", None)
        pool = _RESOURCES.pop("pool", None)
        try:
            if model is not None:
                model.close()
        finally:
            try:
                if pool is not None:
                    pool.close()
            finally:
                if lock is not None:
                    lock.close()


if __name__ == "__main__":
    main()
