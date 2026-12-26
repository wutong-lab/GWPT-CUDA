"""R14 parallel tempering, generalized to multiple readouts. Discarded search, cold relaxation and PT; fixed-length sampling."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import signal
import time
import traceback

import numpy as np

from . import spin_plane, joint, cache_audit, phase_checkpoint, runner, sampler_opt
from . import launch_path as path
from .waveforms_registry import get_waveform
from .launch_search import CoherentSearch, MultiCMA, require
from ._backend import generic_model as gm
from .framework import DeviceDraws
from .instance_event import bind_instance_prior
from .run_lock import acquire
from .stream_store import ChunkStore
from . import wave_backend as wb


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def implementation():
    root = Path(__file__).resolve().parent
    return fingerprint(
        {
            str(p.relative_to(root)): gm.sha(p)
            for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
        }
    )


def start_control():
    return dict(
        phase="search",
        phase_sweeps=0,
        retained=0,
        frames=[],
        windows=[],
        fits=[],
        cold_log=[],
        ladder_log=[],
        last_adapt=[[0, 0] for _ in range(7)],
        last_swaps=[[0, 0] for _ in range(7)],
        last_visits=0,
        search_log=[],
        phase_seconds={},
        wave_rows={},
        fisher=[],
        checkpoints=0,
        checkpoint_seconds=0.0,
    )


def validate(s, c, plan):
    path.joint_for(plan).checked_normal(c)
    stage, n = c["phase"], c["phase_sweeps"]
    require(stage in ("cold", "ladder", "learn", "settle", "blocked", "production"), "bad phase")
    require(c["retained"] == (n if stage == "production" else 0), "draw counter mismatch")
    require(tuple(s.x.shape) == ((4, 32, len(s.model.safe)) if stage == "cold" else (len(s.betas), plan["walkers"], len(s.model.safe))), "unexpected layout")
    require(s.seed == (plan["seeds"][2] if stage=="cold" else c.get("pt_seed",plan["seeds"][4])), "incorrect stage stream")
    if stage == "cold":
        require(s.iteration == n and "handoff" not in c, "invalid cold stage")
        return
    require(
        "handoff" in c
        and 8<=len(s.betas)<=12 and len(s.betas)==c.get("levels",len(s.betas))
        and np.all(np.diff(s.betas) < 0)
        and s.betas[0] == 1.0
        and s.betas[-1] == plan["betas"][-1],
        "invalid PT ladder",
    )
    done = 0 if stage == "ladder" else plan["ladder"]
    if stage in ("settle", "blocked", "production"):
        done += plan["learn"]
        require(path.freeze(s) == c["frozen"], "frozen geometry or scale changed")
    if stage == "production":
        done += c["settled"]
        require(plan["profile"] == "smoke" or c["ready"], "production without handoff")
    if stage == "blocked":
        done += plan["max_settle"]
    require(s.iteration == n + done, "iteration counter mismatch")
    require(np.array_equal(s.cp.asnumpy(s.beta), s.betas), "stale device beta")


def restore(model, classes, checkpoint, recipe):
    # Recreate the correct single-temperature or PT object without repeating search.
    with np.load(checkpoint, allow_pickle=False) as raw:
        m = json.loads(str(raw["metadata"]))
        require(m["recipe"] == recipe, "modified inputs, implementation or run recipe")
        x = raw["x"].copy()
    cold = m["control"]["phase"] == "cold"
    cov = np.broadcast_to(np.eye(14), (*x.shape[:2], 14, 14))
    s = path.new_sampler(model, classes[0 if cold else 1], x, cov, m["betas"], m["seed"])
    c, src, ridge = phase_checkpoint.load(checkpoint, s, recipe)
    validate(s, c, recipe["plan"])
    return s, c, src, ridge


def pipeline(model, out, recipe, stop, resume=False, pause=None):
    """Shared by prepared events and general detector networks."""
    from gwpe_cuda.amplitude_transport_candidate import AmplitudeTransport

    cp, plan = model.cp, recipe["plan"]
    smoke = plan["profile"] == "smoke"
    classes = path.classes(model)
    wave = model.waveforms_device
    rows = {}
    active = "restore" if resume else "search"

    def measured(p):
        rows[active] = rows.get(active, 0) + int(len(p))
        return wave(p)

    model.waveforms_device = measured
    state = out / "CHECKPOINT.npz"
    search_file = out / "SEARCH.json"
    c, src, ridge = start_control(), [], []
    clock = time.perf_counter()
    s = None
    if resume and state.exists():
        s, c, src, ridge = restore(model, classes, state, recipe)
    elif resume and search_file.exists():
        saved = gm.read(search_file)
        require(saved["recipe"] == recipe, "modified search recipe")
        c = saved["control"]
    elif resume:
        raise ValueError("no committed state")
    for key, val in rows.items():
        c["wave_rows"][key] = c["wave_rows"].get(key, 0) + val
    rows = c["wave_rows"]
    src, ridge = deque(src, maxlen=64), deque(ridge, maxlen=64)

    def charge():
        nonlocal clock
        cp.cuda.get_current_stream().synchronize()
        now = time.perf_counter()
        t = c["phase_seconds"]
        t[active] = t.get(active, 0.0) + now - clock
        clock = now

    def save():
        nonlocal clock
        charge()
        c["checkpoints"] += 1
        if c["phase"] == "search":
            gm.write(search_file, dict(recipe=recipe, control=c))
        else:
            validate(s, c, plan)
            phase_checkpoint.save(state, s, c, recipe, tuple(src), tuple(ridge))
        stage = c["phase"]
        progress = dict(
            phase=stage,
            sweep=c["phase_sweeps"],
            retained=c["retained"],
            last_window=c["windows"][-1] if c["windows"] else None,
            search=c["search_log"][-1] if c["search_log"] else None,
            rows=rows,
            seconds=c["phase_seconds"],
            checkpoints=c["checkpoints"],
        )
        gm.write(out / "PROGRESS.json", progress)
        print("CHECKPOINT", stage, c["phase_sweeps"], "retained", c["retained"], flush=True)
        now = time.perf_counter()
        c["checkpoint_seconds"] += now - clock
        clock = now

    def requested():
        if pause is not None and pause == f"{c['phase']}:{c['phase_sweeps']}":
            stop[0] = True
        return stop[0]

    if resume:
        charge()
    active = c["phase"]
    if active == "search":
        transport = AmplitudeTransport(model)
        evaluate = CoherentSearch(model, transport)
        optimizer = MultiCMA(plan["seeds"][0], c.get("cma"))

        def progress_search():
            c["phase_sweeps"] = optimizer.k
            c["cma"] = optimizer.state()
            c["search_log"].append(
                dict(generation=optimizer.k, best=optimizer.best.tolist(), sigma=optimizer.sigma.tolist())
            )
            save()

        if "cma" not in c:
            optimizer.start(evaluate, plan["candidates"])
            progress_search()
        while optimizer.k < plan["generations"] and not requested():
            optimizer.step(evaluate)
            if (
                optimizer.k % (2 if smoke else 50) == 0
                or optimizer.k == plan["generations"]
                or requested()
            ):
                progress_search()
        if not requested():
            charge()
            active = "pairing"
            path.joint_for(plan).pair_search(evaluate, optimizer, c, plan["ring_points"])
            charge()
            active = "cloud"
            s = path.cold_start(model, classes[0], transport, optimizer, c, plan)
            del c["cma"]
            path.transition(c, "cold")
            save()
            active = "cold"
    if resume and s is not None and c["phase"] != "blocked":
        active = "restore_audit"
        cache_audit.replay(s, c)
        charge()
        active = c["phase"]

    while c["phase"] in ("cold", "ladder", "learn", "settle") and not requested():
        before = active = c["phase"]
        s = path.advance(s, c, src, ridge, plan, classes[1])
        k = c["phase_sweeps"]
        if before != c["phase"] or k % plan["window"] == 0 or requested():
            if before == "cold" and c["phase"] == "ladder":
                gm.write(out / "HANDOFF.json", c["handoff"])
            if smoke and before != c["phase"]:
                charge()
                active = "smoke_cache"
                if before == "cold":
                    path.joint_for(plan).smoke_reverse(s, c)
                    spin_plane.audit(s, c)
                cache_audit.replay(s, c)
            save()
            active = c["phase"]
    gate = None
    if c["phase"] == "production":
        s.proposal_metric.save(out / "PROPOSAL.npz")
        directory = out / "DRAW_CHUNKS"
        store = ChunkStore(directory, walkers=s.walkers, dimensions=len(model.safe), capacity=plan["checkpoint"], resume=directory.exists())
        store.rollback(c["retained"])
        buf = DeviceDraws(s, store, plan["checkpoint"])
        active = "production"
        s.spin_record = c
        while c["retained"] < plan["retained"] and not requested():
            s.step(False)
            n = c["retained"] + 1
            if n % plan["mode_jump_every"] == 0:
                accepted, attempts = path.joint_for(plan).jump(s, c, "production")
                s.mode_jump_accepted += accepted
                s.mode_jump_attempts += attempts
            c["retained"] = c["phase_sweeps"] = n
            full = buf.append(s)
            if full or n == plan["retained"] or requested():
                buf.flush()
                save()
        if buf.used:
            buf.flush()
            save()
        if c["retained"] == plan["retained"]:
            charge()
            active = "end_audit"
            cache_audit.replay(s, c)
            validate(s, c, plan)
            # Also check the full tempering bookkeeping, after resetting all warmup labels' flags.
            counts = np.sum([np.asarray(v) for v in c["joint_counts"]["production"].values()], axis=0)
            require(
                np.all(counts[:, 1] == s.walkers * (plan["retained"] // 32))
                and int(counts[:, 0].sum()) == s.mode_jump_accepted,
                "joint counts mismatch",
            )
            expected = plan["retained"] // 2 * s.walkers
            require(np.all(s.swap_counts[:, 1] == expected), "incorrect swap counts")
            require(np.array_equal(np.sort(cp.asnumpy(s.labels).ravel()), np.arange(s.groups*s.walkers)), "labels lost")
            require(s.mode_jump_attempts == s.groups*s.walkers * (plan["retained"] // 32), "mode-jump count mismatch")
            require(
                rows.get("production") == s.groups*s.walkers * (plan["retained"] + plan["retained"] // 32),
                "unexpected production waveform count",
            )
            physical, ll = store.materialize()
            require(
                physical.shape == (plan["retained"], 1, s.walkers, len(model.safe))
                and ll.shape == physical.shape[:3]
                and np.isfinite(physical).all()
                and np.isfinite(ll).all(),
                "bad draws",
            )
            gm.save_npz(out / "DRAWS.npz", physical=physical, log_likelihood=ll, retained=len(ll))
            if not smoke:
                gate = runner.primary_gate(physical, 1000.0, 1.03, 0.5, 100.0)
                gm.write(out / "GATE.json", gate)
            c["draws_sha256"] = gm.sha(out / "DRAWS.npz")
            status = "SMOKE_ONLY" if smoke else ("LOCAL_PASS" if gate["passed"] else "LOCAL_FAIL")
        else:
            status = "PAUSED"
    elif c["phase"] == "blocked":
        status = "NOT_READY"
    else:
        status = "PAUSED"
    charge()
    production = c["phase"] == "production"
    return dict(
        status=status,
        run_recipe=recipe,
        control=c,
        local_gate=gate,
        smoke_only=smoke,
        independent_validation=False,
        retained_sweeps=c["retained"],
        waveform_rows=sum(rows.values()),
        production_wave_rows=rows.get("production",0),
        production_omitted_rows=0,
        exchange_passes=1,
        frozen_betas=s.betas.tolist() if production else None,
        fisher_rows=sum(x["requested_wave_rows"] for x in c["fisher"]),
        production_counts=s.counts if production else None,
        production_swaps=s.swap_counts.tolist() if production else None,
        production_returns=int(s.round_trips.sum()) if production else None,
        mode_jump=[s.mode_jump_accepted, s.mode_jump_attempts] if production else None,
        timing_scope="Total invocation includes setup, search, MH, output, cache audit and cleanup; "
        "excludes queue, imports, final receipt and cross-run analysis. Resumes are not benchmarks.",
    )


def execute(out, spec, seed, profile, stop, resume, pause, walkers, candidates, steps=10000, workers_arg=24,
            waveform_backend="cpu", gpu_fraction=None):
    root = Path(spec["source_root"])
    backend = wb.settings(waveform_backend, gpu_fraction)
    workers, topology = runner.resolve_cpu_workers(str(workers_arg)) if waveform_backend != "cuda" else (0, None)
    pool = model = engine = None
    try:
        from .hybrid_common import CpuWavePool

        with np.load(root / "inputs/EVENT_PREPARED.npz", allow_pickle=False) as z:
            freq = z["frequency"].copy()
        prep = gm.read(root / "results/EVENT_PREPARATION.json")
        if waveform_backend != "cuda":
            pool = CpuWavePool(
                workers,
                max_states=12*walkers if walkers==64 else 512,
                chunk=2,
                freq=freq,
                reference_frequency=float(prep["reference_frequency"]),
            )
        model, source = gm.create_event(spec)
        # Check the actual FFT backend before expensive waveform batches or a resume.
        # No energy-grid approximation or CPU fallback is used by the real runner.
        cp = model.cp
        probe = cp.fft.fft(cp.asarray([1.0, 0.0, -1.0, 0.0]))
        require(bool(cp.all(cp.abs(probe - cp.asarray([0.0, 2.0, 0.0, 2.0])) < 1.0e-12)), "FFT preflight")
        binding = bind_instance_prior(model)
        require(source["time_reference"] == spec["time_reference"] == "L1", "expected L1 reference")
        require(abs(float(model.trigger) - spec["trigger_time"]) < 1.0e-7, "trigger mismatch")
        if waveform_backend == "cpu":
            runner.bind_waveform(model, get_waveform("IMRPhenomXPHM"), "cpu", pool, 0, 4)
        else:
            engine = wb.Waveforms(cp, "IMRPhenomXPHM", model.frequency, pool, backend, prepared=model)
            model.waveforms_device = engine
        opt = sampler_opt.install(model)
        require(opt["level"] == 4 and opt["projection"], "need optimized projection level 4")
        from gwpe_cuda.transport_sampler_candidate import SOURCE

        require(tuple(SOURCE) == gm.SOURCE, "wrong source coordinates")
        recipe = dict(
            version="r14",
            event=spec["event"],
            seed=seed,
            plan=dict(path.plan_for(seed, profile == "smoke", walkers, candidates), retained=64 if profile=="smoke" else steps),
            prepared=spec["prepared_input_sha256"],
            manifest=spec["_manifest_sha256"],
            event_code=fingerprint(model._catalog_protected_files),
            compiled=source["compiled_sha256"],
            **backend,
            backend=wb.label(waveform_backend, backend["gpu_fraction"]) + " IMRPhenomXPHM-SpinTaylor FP64",
            opt=opt,
            workers=workers,
            implementation=implementation(),
            numpy=np.__version__,
            cupy=model.cp.__version__,
            initial="independent profile search from event bounds",
            external_samples=False,
        )
        if not resume:
            gm.write(
                out / "SETUP.json",
                dict(
                    recipe=recipe,
                    source=source,
                    binding=binding,
                    cpu=topology,
                    window_names=list(path.NAMES),
                ),
            )
        result = pipeline(model, out, recipe, stop, resume, pause)
        if engine is not None:
            result["waveform_execution"] = engine.receipt()
        gm.verify(model._catalog_protected_files)
        return result
    finally:
        try:
            if model is not None:
                model.close()
        finally:
            if pool is not None:
                pool.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--profile", choices=["smoke", "long"], required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pause", choices=["search:2", "cold:16", "ladder:16", "learn:32", "production:32"])
    p.add_argument("--walkers",type=int,choices=[32,64],default=32)
    p.add_argument("--candidates",type=int,choices=[512,1024],default=512)
    p.add_argument("--steps",type=int,default=10000)
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--waveform-backend", choices=wb.BACKENDS, default="cpu")
    p.add_argument("--gpu-fraction", type=float)
    a = p.parse_args()
    require(a.steps>=64 and a.steps%2==0 and 1<=a.workers<=64,"invalid budget")
    require(0 <= a.seed < 2**63 and (not a.pause or a.profile == "smoke"), "invalid seed or pause")
    event,=gm.read(a.manifest)["events"]
    spec = gm.event_spec(a.manifest,event["event"])
    require(
        spec.get("initialization_mode") == "broad_prior"
        and not any(spec.get(k) for k in ("own_PT_run", "guided_positions_file", "reference_path")),
        "No external starts or posterior access in the inference process",
    )
    identity = dict(
        **wb.settings(a.waveform_backend, a.gpu_fraction),
        profile=a.profile, seed=a.seed, walkers=a.walkers, candidates=a.candidates, manifest=spec["_manifest_sha256"], steps=a.steps,workers=a.workers, code=implementation()
    )
    stop = [False]

    def pause(*_):
        stop[0] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, pause)
    out = a.out.resolve()
    with acquire(out):
        if a.resume:
            require(
                gm.read(out / "R14.json") == identity and not (out / "DONE.json").exists(),
                "finished run or changed identity",
            )
        else:
            out.mkdir(exist_ok=False)
            gm.write(out / "R14.json", identity)
        journal = out / "INVOCATIONS.json"
        runs = gm.read(journal) if journal.exists() else []
        runs.append(dict(status="running", started_unix=time.time()))
        gm.write(journal, runs)
        clock = time.perf_counter()
        try:
            report = execute(out, spec, a.seed, a.profile, stop, a.resume, a.pause, a.walkers, a.candidates,a.steps,a.workers,a.waveform_backend,a.gpu_fraction)
        except BaseException:
            runs[-1].update(status="error", seconds=time.perf_counter() - clock)
            gm.write(journal, runs)
            gm.write(out / f"ERROR_{len(runs):03}.json", dict(traceback=traceback.format_exc()))
            raise
        elapsed = time.perf_counter() - clock
        runs[-1].update(status=report["status"], seconds=elapsed)
        gm.write(journal, runs)
        report.update(
            invocation_seconds=elapsed,
            invocations=len(runs),
            fresh_total_seconds=elapsed if len(runs) == 1 else None,
            recorded_seconds=sum(x.get("seconds", 0.0) for x in runs),
            complete_timing=all("seconds" in x for x in runs),
        )
        gm.write(out / "REPORT.json", report)
        if report["status"] != "PAUSED":
            gm.write(
                out / "DONE.json",
                dict(
                    status=report["status"],
                    retained=report["retained_sweeps"],
                    report_sha256=gm.sha(out / "REPORT.json"),
                ),
            )
        print("EXIT", report["status"], report["retained_sweeps"], elapsed, flush=True)


if __name__ == "__main__":
    main()
