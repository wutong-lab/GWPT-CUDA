"""Run the R14 pipeline, keeping one observation and one seed per output."""

from pathlib import Path
import signal
import sys
import time
import traceback

from . import __version__, launch, launch_path, wave_backend as wb
from ._backend import generic_model as gm
from .detectors import ET
from .observation import describe, require, save, waveform
from .run_lock import acquire
from .waveforms_registry import get_waveform


def plan(
    data,
    *,
    seed,
    profile="long",
    steps=None,
    workers=4,
    walkers=32,
    candidates=512,
    waveform_name="IMRPhenomXPHM",
    waveform_backend="cpu",
    gpu_fraction=None,
):
    import lal, lalsimulation

    meta = describe(data)
    require(type(seed) is int and 0 <= seed < 2**63, "invalid seed")
    require(profile in ("smoke", "long"), "profile must be smoke or long")
    require(type(workers) is int and 1 <= workers <= 64, "workers must be in [1,64]")
    require(type(walkers) is int and walkers in (32, 64), "choose 32 or 64 walkers")
    require(type(candidates) is int and candidates in (512, 1024), "choose 512 or 1024 candidates")
    require(
        steps is None
        or (profile == "long" and type(steps) is int and steps >= 64 and steps % 2 == 0),
        "steps requires long profile and an even retained count >= 64",
    )
    p = launch_path.plan_for(seed, profile == "smoke", walkers, candidates)
    orbit = set(meta["channels"]) == set(ET) and meta["event"]["geometry"] == "triangle"
    p.update(sky_kernel="et_orbit" if orbit else "ring")
    moves = launch_path.joint_for(p)
    p.update(joint_weights=list(moves.WEIGHTS), joint_width=list(moves.WIDTH))
    if steps is not None:
        p["retained"] = steps
    model = waveform(waveform_name)
    backend = wb.settings(waveform_backend, gpu_fraction)
    if waveform_backend != "cpu":
        wb.check_grid(model, data["frequency"], meta["event"]["mass_ratio"][0])
    cfg = dict(
        version="r14",
        package=__version__,
        waveform=model,
        **backend,
        backend=wb.label(waveform_backend, backend["gpu_fraction"]),
        input_sha256=meta["input_sha256"],
        geometry_sha256=meta["geometry_sha256"],
        event=meta["event"]["name"],
        workers=workers,
        detectors=meta["channels"],
        dimension=meta["dimension"],
        lal=lal.__version__,
        lalsimulation=lalsimulation.__version__,
        code=launch.implementation(),
    )
    return dict(config=cfg, seed=seed, plan=p)


def run(data, identity, out, resume=False, pause=None):
    require(sys.platform.startswith("linux"), "CUDA sampling needs Linux")
    from .hybrid_common import CpuWavePool
    from .network import Network
    from .observation import identity as input_digest

    cfg = identity["config"]
    require(input_digest(data) == cfg["input_sha256"], "input changed after preflight")
    w = get_waveform(cfg["waveform"])
    out = Path(out).resolve()
    p = identity["plan"]
    require(pause is None or p["profile"] == "smoke", "pause is a smoke-test option")
    stop = [False]

    def terminate(*_):
        stop[0] = True

    with acquire(out):
        if resume:
            require(
                not (out / "DONE.json").exists() and gm.read(out / "PLAN.json") == identity,
                "completed run or changed run identity",
            )
        else:
            out.mkdir(parents=True, exist_ok=False)
            save(out / "INPUT.npz", data)
            gm.write(out / "PLAN.json", identity)
        before = time.perf_counter()
        pool = m = None
        previous = {k: signal.signal(k, terminate) for k in (signal.SIGTERM, signal.SIGINT)}
        try:
            # Fork CPU workers before initializing CUDA.
            if cfg["waveform_backend"] != "cuda":
                pool = CpuWavePool(
                    n_workers=cfg["workers"],
                    max_states=max(512, 12 * p["walkers"]),
                    chunk=2,
                    freq=data["frequency"],
                    approximant=w["name"],
                    aligned_only=w["aligned_only"],
                )
            from .device import cuda

            cp = cuda()
            m = Network(data, w["name"], pool, cp, backend=cfg)
            schema = m.schema()
            if resume:
                require(gm.read(out / "SCHEMA.json") == schema, "changed event schema")
            else:
                gm.write(out / "SCHEMA.json", schema)
            recipe = dict(**identity, external_samples=False, schema=gm.sha(out / "SCHEMA.json"))
            gm.write(out / "SETUP.json", dict(recipe=recipe))
            r = launch.pipeline(m, out, recipe, stop, resume=resume, pause=pause)
            r.update(
                invocation_seconds=time.perf_counter() - before,
                resumed=bool(resume),
                waveform_execution=m.engine.receipt(),
                timing_scope="includes data and pool setup, excludes imports and final receipt",
            )
            gm.write(out / "REPORT.json", r)
            if r["status"] != "PAUSED":
                gm.write(
                    out / "DONE.json",
                    dict(
                        status=r["status"],
                        retained=r["retained_sweeps"],
                        report_sha256=gm.sha(out / "REPORT.json"),
                    ),
                )
            return dict(
                status=r["status"], retained=r["retained_sweeps"], seconds=r["invocation_seconds"]
            )
        except Exception:
            gm.write(out / f"ERROR_{time.time_ns()}.json", dict(traceback=traceback.format_exc()))
            raise
        finally:
            if m is not None:
                m.close()
            elif pool is not None:
                pool.close()
            for k, v in previous.items():
                signal.signal(k, v)
