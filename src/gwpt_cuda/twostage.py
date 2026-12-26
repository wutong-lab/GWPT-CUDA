"""One broad-start PT pilot and one frozen-production run per process."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import signal
import time
import traceback

import numpy as np

from . import exploration as pilot, phase_checkpoint, runner, sampler_opt
from ._backend import generic_model as gm
from .framework import DeviceDraws
from .instance_event import bind_instance_prior
from .run_lock import acquire
from .stream_store import ChunkStore
from .waveforms_registry import get_waveform


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--event', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--waveform-backend', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--cpu-workers', default='24')
    p.add_argument('--anchors', type=int, choices=(2, 4, 8, 16, 32), default=4)
    p.add_argument('--pilot-min', type=int, default=1024)
    p.add_argument('--pilot-max', type=int, default=3072)
    p.add_argument('--tune', type=int, default=256)
    p.add_argument('--settle', type=int, default=128)
    p.add_argument('--retained', type=int, default=5000)
    p.add_argument('--checkpoint-every', type=int, default=512)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(argv)
    if not (0 <= a.seed < 2**63 and 1024 <= a.pilot_min <= a.pilot_max):
        p.error('invalid seed or exploration budget')
    if a.pilot_min % pilot.WINDOW or a.pilot_max % pilot.WINDOW:
        p.error('pilot lengths must be multiples of 256')
    if min(a.tune, a.settle) < 128 or a.tune % 16 or a.settle % 16:
        p.error('tune and settle must be multiples of 16 and at least 128')
    if a.retained < 128 or not 1 <= a.checkpoint_every <= 1024:
        p.error('retained >=128, checkpoint interval 1 to 1024 required')
    a.out = a.out.resolve()
    return a


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def validate_boundary(s, c, plan):
    stage = c['phase']
    if stage in ('explore', 'blocked'):
        if 'handoff' in c or c['retained'] or s.seed != plan['seeds'][2]:
            raise ValueError('inconsistent pilot state')
        expected = c['phase_sweeps']
    else:
        offset = {'tune': 0, 'settle': plan['tune'],
                  'production': plan['tune']+plan['settle']}[stage]
        expected = c['handoff']['sweep'] + offset + c['phase_sweeps']
        if s.seed != plan['seeds'][3] or not hasattr(s, 'proposal_metric'):
            raise ValueError('invalid handoff state')
        if s.metric_hash != c['handoff']['metric_sha256'] or s.betas.tolist() != c['handoff']['ladder']:
            raise ValueError('post-handoff metric or ladder changed')
        if stage in ('settle', 'production') and pilot.freeze_digest(s) != c['frozen']:
            raise ValueError('frozen proposal mismatch')
    if s.iteration != expected or c['retained'] != (c['phase_sweeps'] if stage == 'production' else 0):
        raise ValueError('checkpoint sweep bookkeeping mismatch')


def execute(a, spec, stop, started):
    out = a.out
    root = Path(spec['source_root'])
    worker_count, topology = runner.resolve_cpu_workers(a.cpu_workers)
    pool = model = None
    try:
        if a.waveform_backend == 'cpu':
            from .hybrid_common import CpuWavePool
            with np.load(root/'inputs/EVENT_PREPARED.npz', allow_pickle=False) as z:
                freq = z['frequency'].copy()
            prep = gm.read(root/'results/EVENT_PREPARATION.json')
            pool = CpuWavePool(worker_count, max_states=512, chunk=2, freq=freq,
                               reference_frequency=float(prep['reference_frequency']))
        model, source = gm.create_event(spec)
        if source['time_reference'] != spec['time_reference']:
            raise ValueError('time reference differs from the event manifest')
        binding = bind_instance_prior(model)
        runner.bind_waveform(model, get_waveform('IMRPhenomXPHM'), a.waveform_backend, pool, 0, 4)
        opt = sampler_opt.install(model)
        base_wave = model.waveforms_device
        meter = {'phase': 'setup', 'rows': {}}

        def measured(physical):
            rows, k = meter['rows'], meter['phase']
            rows[k] = rows.get(k, 0) + int(len(physical))
            return base_wave(physical)
        model.waveforms_device = measured
        seeds = [int(n) for n in np.random.SeedSequence(a.seed).generate_state(4, dtype=np.uint64)]
        plan = dict(seeds=seeds, anchors=a.anchors, pilot_min=a.pilot_min, pilot_max=a.pilot_max,
                    tune=a.tune, settle=a.settle, retained=a.retained, mode_jump_every=32)
        directory = Path(__file__).parent
        recipe = dict(version='r09', event=a.event, seed=a.seed, plan=plan,
                      prepared=spec['prepared_input_sha256'], manifest=spec['_manifest_sha256'],
                      factory=gm.sha(gm.__file__),
                      event_code=fingerprint(model._catalog_protected_files),
                      compiled=source['compiled_sha256'], opt=opt, backend=a.waveform_backend,
                      implementation=fingerprint({f.name: gm.sha(f) for f in directory.glob('*.py')}),
                      workers=worker_count, checkpoint_every=a.checkpoint_every)
        s, receipt = pilot.initialize(model, seeds)
        recipe['initial'] = receipt['initial_positions_sha256']
        state_file = out/'CHECKPOINT.npz'
        if a.resume:
            c, src, ridge = phase_checkpoint.load(state_file, s, recipe)
            for k, v in meter['rows'].items():
                c['wave_rows'][k] = c['wave_rows'].get(k, 0) + v
            meter['rows'] = c['wave_rows']
        else:
            src, ridge = [], []
            c = dict(phase='explore', phase_sweeps=0, retained=0, windows=[], fisher=[],
                     last_swaps=s.swap_counts.tolist(), wave_rows=meter['rows'],
                     phase_seconds={}, checkpoints=0, checkpoint_seconds=0.)
            gm.write(out/'SETUP.json', dict(recipe=recipe, source=source, initialization=receipt,
                     binding=binding, cpu=topology, window_features=list(pilot.NAMES),
                     numerical_validation='experimental; no new backend equivalence claim'))
        src, ridge = deque(src, maxlen=64), deque(ridge, maxlen=64)
        s.cp.cuda.get_current_stream().synchronize()
        clock = time.perf_counter()
        c['phase_seconds']['setup'] = c['phase_seconds'].get('setup', 0.) + clock - started
        meter['phase'] = c['phase']
        validate_boundary(s, c, plan)

        def checkpoint():
            nonlocal clock
            validate_boundary(s, c, plan)
            s.cp.cuda.get_current_stream().synchronize()
            now = time.perf_counter()
            key = meter['phase']
            elapsed = c['phase_seconds']
            elapsed[key] = elapsed.get(key, 0.) + now-clock
            meter['phase'] = c['phase']
            c['checkpoints'] += 1
            phase_checkpoint.save(state_file, s, c, recipe, tuple(src), tuple(ridge))
            gm.write(out/'PROGRESS.json', dict(phase=c['phase'], iteration=s.iteration,
                retained=c['retained'], phase_sweeps=c['phase_sweeps'], wave_rows=c['wave_rows'],
                last_window=c['windows'][-1] if c['windows'] else None,
                seconds_this_invocation=time.perf_counter()-started))
            clock = time.perf_counter()
            c['checkpoint_seconds'] += clock-now

        gate = None
        if not a.resume:
            checkpoint()
        while c['phase'] in ('explore', 'tune', 'settle') and not stop[0]:
            before = c['phase']
            pilot.advance(s, c, src, ridge, plan)
            if c['phase'] != before or s.iteration % a.checkpoint_every == 0 or stop[0]:
                checkpoint()
            if before == 'explore' and c['phase'] == 'tune':
                gm.write(out/'HANDOFF.json', c['handoff'])
        if 'handoff' in c and not (out/'HANDOFF.json').exists():
            gm.write(out/'HANDOFF.json', c['handoff'])
        if c['phase'] == 'blocked':
            status = c['reason']
        elif c['phase'] == 'production':
            s.proposal_metric.save(out/'PROPOSAL.npz')
            path = out/'DRAW_CHUNKS'
            store = ChunkStore(path, capacity=a.checkpoint_every, resume=(path/'HEAD.json').exists())
            if store.manifest['retained'] < c['retained']:
                raise ValueError('draws missing at checkpoint')
            store.rollback(c['retained'])
            buf = DeviceDraws(s, store, a.checkpoint_every)
            while c['retained'] < plan['retained'] and not stop[0]:
                s.step(False)
                n = c['retained']+1
                if n % plan['mode_jump_every'] == 0:
                    accepted, total = runner.mode_jump(s, model, s.cp)
                    s.mode_jump_accepted += accepted
                    s.mode_jump_attempts += total
                c['retained'] = c['phase_sweeps'] = n
                full = buf.append(s)
                if full or n == plan['retained'] or stop[0]:
                    buf.flush()
                    checkpoint()
            if buf.used:
                buf.flush()
                checkpoint()
            if c['retained'] == plan['retained']:
                physical, ll = store.materialize()
                if not (len(physical) == len(ll) == plan['retained'] and
                        np.isfinite(physical).all() and np.isfinite(ll).all()):
                    raise ValueError('invalid production output')
                gm.save_npz(out/'DRAWS.npz', physical=physical, log_likelihood=ll, retained=len(ll))
                gate = runner.primary_gate(physical, 1000., 1.03, .5, 100.)
                gm.write(out/'GATE.json', gate)
                status = 'COMPLETED_LOCAL_PASS' if gate['passed'] else 'COMPLETED_LOCAL_FAIL'
            else:
                status = 'PAUSED'
        else:
            status = 'PAUSED'
        return dict(status=status, run_recipe=recipe, control=c, retained_sweeps=c['retained'],
                    waveform_rows=sum(c['wave_rows'].values()),
                    fisher_rows=sum(f['requested_wave_rows'] for f in c['fisher']),
                    source_receipt=receipt, local_gate=gate, independent_validation=False,
                    production_counts=s.counts if c['phase']=='production' else None,
                    production_swaps=s.swap_counts.tolist() if c['phase']=='production' else None,
                    production_returns=int(s.round_trips.sum()) if c['phase']=='production' else None,
                    mode_jump=[s.mode_jump_accepted, s.mode_jump_attempts],
                    timing_scope='phase and wave counts cover checkpointed work; use fresh total for benchmarks')
    finally:
        try:
            if model is not None:
                model.close()
        finally:
            if pool is not None:
                pool.close()


def main(argv=None):
    started = time.perf_counter()
    a = options(argv)
    spec = gm.event_spec(a.manifest, a.event)
    if spec.get('initialization_mode') != 'broad_prior' or spec.get('own_PT_run') or spec.get('guided_positions_file'):
        raise ValueError('r09 requires an explicit broad_prior event without external states')
    out = a.out
    if not a.resume and out.exists():
        raise FileExistsError(out)
    if a.resume and (not (out/'CHECKPOINT.npz').is_file() or (out/'DONE.json').exists()
                     or not (out/'R09.json').is_file()):
        raise ValueError('resume only an unfinished r09 checkpoint')
    stop = [False]
    def request_stop(*_):
        stop[0] = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    with acquire(out):
        args = {k: str(v) for k,v in vars(a).items() if k not in ('resume','out')}
        identity = dict(arguments=args, manifest_sha256=spec['_manifest_sha256'])
        if a.resume:
            if gm.read(out/'R09.json') != identity or (out/'DONE.json').exists():
                raise ValueError('resume parameters changed or run completed')
        else:
            out.mkdir(exist_ok=False)
            gm.write(out/'R09.json', identity)
        journal = out/'INVOCATIONS.json'
        attempts = gm.read(journal) if journal.exists() else []
        attempts.append(dict(started_unix=time.time(), status='running'))
        gm.write(journal, attempts)
        try:
            report = execute(a, spec, stop, started)
        except BaseException:
            attempts[-1].update(status='error', seconds=time.perf_counter()-started)
            gm.write(journal, attempts)
            gm.write(out/f'ERROR_{len(attempts):03}.json', {'traceback': traceback.format_exc()})
            raise
        attempts[-1].update(status=report['status'], seconds=time.perf_counter()-started)
        gm.write(journal, attempts)
        report.update(invocation_seconds=attempts[-1]['seconds'], invocations=len(attempts),
                      fresh_total_seconds=attempts[0]['seconds'] if len(attempts)==1 else None,
                      recorded_seconds=sum(r.get('seconds', 0.) for r in attempts),
                      complete_timing=all('seconds' in r for r in attempts))
        gm.write(out/'REPORT.json', report)
        if report['status'] != 'PAUSED':
            gm.write(out/'DONE.json', dict(status=report['status'], retained=report['retained_sweeps']))
        print(json.dumps({k: report[k] for k in ('status','retained_sweeps','fresh_total_seconds')}), flush=True)


if __name__ == '__main__':
    main()
