"""Estimate binary black hole parameters with parallel-tempered CUDA MCMC."""

import argparse
import json
import os
from pathlib import Path
import sys

import yaml

from . import __version__
from .api import RUN_FIELDS, config, prepare, runtime, simulate, source_paths

EXAMPLES = ("hl", "et", "single")


def example(name):
    return Path(__file__).parent / "examples" / (name + ".yaml")


def parser():
    p = argparse.ArgumentParser(
        prog="gwpt",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Quick start
  gwpt run --example hl --describe      Preview on CPU
  gwpt run --example hl -o runs/demo    Run 10,000 retained sweeps
  gwpt init event.yaml                  Save an editable example
  gwpt run event.yaml -o runs/my-bbh    Use your configuration""",
    )
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(title="commands", dest="command", metavar="COMMAND", required=True)
    q = commands.add_parser("init", help="save an editable injection YAML")
    q.add_argument("path", type=Path)
    q.add_argument("--example", choices=EXAMPLES, default="hl", help="default hl (H1 + L1)")
    q.add_argument("--detectors", help="ordered channels or aliases, e.g. H1+V1 or ET+LVK")
    q.add_argument("--waveform", help="set the injection and recovery waveform")
    commands.add_parser("list", help="list supported models and detectors")
    for name, help_text in (
        ("inject", "generate a portable observation"),
        ("pack", "convert custom frequency-domain detector data"),
    ):
        q = commands.add_parser(name, help=help_text)
        q.add_argument("--config", type=Path, required=True)
        if name == "inject":
            q.add_argument(
                "--waveform-backend",
                choices=("cpu", "cuda"),
                help="override a LAL injection with a native CUDA waveform",
            )
        if name == "pack":
            q.add_argument("--input", type=Path, required=True)
        q.add_argument("-o", "--out", type=Path, required=True)
    q = commands.add_parser("check", help="validate all arrays without launching CUDA")
    q.add_argument("--input", type=Path, required=True)
    q.add_argument("--truth", type=Path, help="optional YAML for a zero-noise projection check")
    q = commands.add_parser(
        "run",
        help="run one chain or preview its checked plan",
        usage="gwpt run [FILE | --example NAME] [-o DIR] [options]",
        description="Pick one input. Command options override the YAML run block.",
    )
    q.add_argument(
        "source", type=Path, nargs="?", metavar="FILE", help="injection YAML or portable NPZ"
    )
    inputs = q.add_mutually_exclusive_group()
    inputs.add_argument(
        "--example", choices=EXAMPLES, help="built-in injection (H1 + L1, ET, or V1)"
    )
    inputs.add_argument("--input", "--npz", type=Path, help="portable NPZ from inject or pack")
    inputs.add_argument("--config", type=Path, help="generate one injection from YAML")
    inputs.add_argument("--manifest", type=Path, help="trusted prepared HL EVENTS.json")
    q.add_argument("-o", "--out", type=Path, help="new run directory, optional with --describe")
    q.add_argument(
        "--describe", "--dry-run", action="store_true", help="preview the checked plan without sampling"
    )
    q.add_argument("--resume", action="store_true", help="resume an interrupted run in DIR")
    q = q.add_argument_group("recovery and sampling")
    q.add_argument("--waveform", help="recovery waveform, default IMRPhenomXPHM")
    q.add_argument(
        "--waveform-backend",
        choices=("cpu", "cuda", "split"),
        help="recovery waveforms (default cpu), projection remains on CUDA",
    )
    q.add_argument("--gpu-fraction", type=float, help="target fraction for split, default 0.5")
    q.add_argument("--profile", choices=("smoke", "long"), help="default long (10,000 retained sweeps)")
    q.add_argument("--seed", type=int, help="required for NPZ and manifests")
    q.add_argument("--workers", type=int, help="CPU waveform workers, default 4 for portable inputs, 24 for prepared HL")
    q.add_argument("--walkers", type=int, help="32 (default) or 64 per temperature")
    q.add_argument("--candidates", type=int, help="512 (default) or 1024 for long runs")
    q.add_argument("--steps", type=int, help="retained sweeps for long runs, even and at least 64")
    q.add_argument(
        "--pause",
        choices=("search:2", "cold:16", "ladder:16", "learn:32", "production:32"),
        metavar="PHASE:STEP",
        help="checkpoint boundary for a short run",
    )
    q = commands.add_parser("compare", help="diagnostics for four independent completed runs")
    q.add_argument("runs", nargs=4, type=Path)
    return p


def manifest_run(a):
    from . import observation as obs, wave_backend as wb
    from ._backend import generic_model as gm
    from .event_bundle import validate_prepared

    (row,) = gm.read(a.manifest)["events"]
    spec = gm.event_spec(a.manifest, row["event"])
    root = Path(spec["source_root"])
    prep = root / "results/EVENT_PREPARATION.json"
    meta, digest = validate_prepared(root / "inputs/EVENT_PREPARED.npz", prep)
    gm.verify(spec["protected_files"])
    import numpy as np

    with np.load(root / "inputs/EVENT_PREPARED.npz", allow_pickle=False) as event_arrays:
        gps = float(event_arrays["trigger_time"])
    obs.require(
        spec.get("initialization_mode") == "broad_prior"
        and not any(spec.get(k) for k in ("own_PT_run", "guided_positions_file", "reference_path")),
        "manifest must use broad_prior without external starts",
    )
    obs.require(
        spec.get("time_reference") == "L1"
        and digest == spec["prepared_input_sha256"]
        and gm.sha(prep) == spec["event_preparation_sha256"]
        and meta.get("model") == "IMRPhenomXPHM-SpinTaylor"
        and meta["event"] == row["event"]
        and spec.get("trigger_time") == gps == meta.get("trigger_time", gps),
        "invalid HL receipt, create a new bundle using gwpt-event",
    )
    obs.require(
        obs.waveform(a.waveform or "IMRPhenomXPHM") == "IMRPhenomXPHM",
        "the prepared HL route requires IMRPhenomXPHM",
    )
    obs.require(a.seed is not None and 0 <= a.seed < 2**63, "set --seed for a prepared event")
    args = {
        k: (getattr(a, k) if getattr(a, k) is not None else v)
        for k, v in dict(
            profile="long",
            walkers=32,
            candidates=512,
            workers=24,
            steps=10000,
        ).items()
    }
    obs.require(args["profile"] == "long" or a.steps is None, "--steps requires --profile long")
    obs.require(
        args["walkers"] in (32, 64)
        and args["candidates"] in (512, 1024)
        and 1 <= args["workers"] <= 64
        and args["steps"] >= 64
        and not args["steps"] % 2,
        "invalid budget",
    )
    args.update(wb.settings(a.waveform_backend or "cpu", a.gpu_fraction))
    if a.describe:
        return dict(
            **args,
            event=row["event"],
            detectors=["H1", "L1"],
            seed=a.seed,
            retained=64 if args["profile"] == "smoke" else args["steps"],
            prepared=digest
        )
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "gwpt_cuda.launch",
        "--manifest",
        str(a.manifest),
        "--seed",
        str(a.seed),
        "--out",
        str(a.out),
    ]
    for k, v in args.items():
        if v is not None:
            cmd.extend(["--" + k.replace("_", "-"), str(v)])
    if a.resume:
        cmd.append("--resume")
    if a.pause:
        cmd.extend(["--pause", a.pause])
    os.execv(sys.executable, cmd)


def start(a):
    from . import execution, observation as obs

    if a.source:
        obs.require(
            not any((a.example, a.input, a.config, a.manifest)),
            "choose one input file or --example",
        )
        a.config, a.input = source_paths(a.source)
    if a.example:
        a.config = example(a.example)
    obs.require(a.out or (a.describe and not a.resume), "set --out for a run or resume")
    if a.manifest:
        return manifest_run(a)
    cfg = config(a.config) if a.config else {}
    if a.resume and not cfg and not a.input:
        old = json.loads((a.out / "PLAN.json").read_text())
        a.input = a.out / "INPUT.npz"
        k = old["plan"]
        cfg["run"] = dict(
            seed=old["seed"],
            workers=old["config"]["workers"],
            waveform=old["config"]["waveform"],
            waveform_backend=old["config"]["waveform_backend"],
            gpu_fraction=old["config"]["gpu_fraction"],
            profile=k["profile"],
            walkers=k["walkers"],
        )
        if k["profile"] == "long":
            cfg["run"].update(candidates=k["candidates"], steps=k["retained"])
    obs.require(a.input or a.config, "choose a YAML, NPZ, --example or --manifest")
    options = {key: getattr(a, key) for key in RUN_FIELDS if getattr(a, key) is not None}
    data, identity = prepare(cfg, a.input, options)
    if a.describe:
        return identity
    return execution.run(data, identity, a.out, a.resume, a.pause)


def dispatch(a):
    if a.command == "init":
        if a.path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("use a new .yaml or .yml file")
        from .api import template

        if a.detectors is None and a.waveform is None:
            content = example(a.example).read_bytes()
        else:
            cfg = template(example=a.example, detectors=a.detectors, waveform=a.waveform)
            content = yaml.safe_dump(cfg, sort_keys=False).encode("utf-8")
        a.path.parent.mkdir(parents=True, exist_ok=True)
        with a.path.open("xb") as stream:
            stream.write(content)
        return dict(config=str(a.path), example=a.example)
    from . import observation as obs

    if a.command == "list":
        from . import wave_backend as wb

        return dict(
            recovery=list(obs.BBH),
            polarizations_only=["TaylorF2"],
            detectors=list(obs.HLVK + obs.ET),
            networks=dict(HL="H1+L1", HLV="H1+L1+V1", LVK="H1+L1+V1+K1", ET="E1+E2+E3"),
            geometry=["triangle", "bilby-native"],
            default_waveform="IMRPhenomXPHM",
            waveform_backends=list(wb.BACKENDS),
            default_waveform_backend="cpu",
            native_bbhx_models=sorted(wb.BBHX),
            sampler="r14",
            defaults=dict(profile="long", retained=10000, walkers=32, candidates=512, temperatures=8, max_levels=12),
        )
    if a.command == "run":
        return start(a)
    if a.command == "compare":
        from .compare_four import summarize

        return summarize(a.runs)
    if a.command == "check":
        data = obs.validate(obs.read_npz(a.input))
        info = obs.describe(data)
        if a.truth:
            from .injection import residual

            truth = config(a.truth)
            obs.require(info["event"] == truth["event"], "different event configuration")
            inj = truth.get("injection", {})
            obs.require(inj.get("noise_seed") is None, "truth check is for zero noise")
            info["projection"] = residual(
                data, truth["source"], obs.waveform(inj.get("waveform", "IMRPhenomXPHM"))
            )
            obs.require(
                info["projection"]["residual_snr"] < 0.01, "zero-noise residual SNR exceeded 0.01"
            )
        return info
    cfg = config(a.config)
    if a.command == "pack":
        obs.require(set(cfg) == {"event"}, "pack expects event settings only")
        data = obs.pack(cfg["event"], obs.read_npz(a.input))
    else:
        if a.waveform_backend is not None:
            inj = cfg.setdefault("injection", {})
            obs.require(
                inj.get("engine", "lal") == "lal",
                "preserve Bilby injections without a waveform backend override",
            )
            inj["engine"] = "cuda" if a.waveform_backend == "cuda" else "lal"
        data = simulate(cfg)
    obs.save(a.out, data)
    return obs.describe(obs.read_npz(a.out))


def main(argv=None):
    p = parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        p.print_help()
        return 0
    # Retain the original prepared-HL command syntax for existing users.
    if (argv[0] == "prepare" or
            (argv[0] == "inject" and "--out" in argv and
             not any(k.split("=")[0] == "--config" for k in argv)) or
            (argv[0] == "run" and len(argv) > 1 and not argv[1].startswith("-") and
             (Path(argv[1]).is_dir() or Path(argv[1]).name == "EVENTS.json"))):
        from gwpt.__main__ import main as prepared_main
        return prepared_main(argv)
    a = p.parse_args(argv)
    try:
        with runtime():
            result = dispatch(a)
    except (ValueError, KeyError, TypeError, OSError, ImportError, yaml.YAMLError) as e:
        p.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("status") == "NOT_READY":
        return 3
    return 0
