"""Experimental fixed-size runner with phase checkpoints and bounded GPU draws."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import signal
import time
import traceback

import numpy as np

from . import discarded_phases, phase_checkpoint, sampler_opt, warmup_r07
from ._backend import generic_model
from .instance_event import bind_instance_prior
from .proposal_adaptation import ProposalMetric
from .run_lock import acquire
from .stream_store import ChunkStore
from . import runner, compact_pt, rebalance, fastslow, cache_audit, phase_moves
from .spin_mode import maybe_install_spin_mode
from .waveforms_registry import get_waveform

STOP = False


def request_stop(*_):
    global STOP
    STOP = True


class DeviceDraws:
    def __init__(self, sampler, store, capacity):
        self.cp, self.store = sampler.cp, store
        self.physical = self.cp.empty((capacity, 1, sampler.walkers, sampler.x.shape[-1]), dtype=self.cp.float64)
        self.likelihood = self.cp.empty((capacity, 1, sampler.walkers), dtype=self.cp.float64)
        self.used, self.capacity = 0, capacity

    @property
    def bytes(self):
        return self.physical.nbytes+self.likelihood.nbytes

    def append(self, sampler):
        self.physical[self.used] = sampler.physical[0:1]
        self.likelihood[self.used] = sampler.ll[0:1]
        self.used += 1
        return self.used == self.capacity

    def flush(self):
        if not self.used:
            return
        self.store.append(self.cp.asnumpy(self.physical[:self.used]),
                          self.cp.asnumpy(self.likelihood[:self.used]))
        self.store.flush()
        self.used = 0


def arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--event', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2026120681)
    parser.add_argument('--waveform-backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--spin-mode', choices=('cd_swap', 'cauchy_extra'), default='cd_swap')
    parser.add_argument('--spin-directed-scale', type=float, default=2.)
    parser.add_argument('--cpu-workers', default='max')
    parser.add_argument('--cpu-chunk', type=int, default=2)
    parser.add_argument('--ladder-layers', type=int, choices=(4, 5, 6, 7, 8, 12), default=8,
                        help='number of fixed temperature layers')
    parser.add_argument('--compact-passes', type=int, choices=range(0, 17), default=0,
                        help='0 retains r02 exchange and adaptation, 5 enables cached substeps')
    parser.add_argument('--start-seed', type=int, help='override broad-prior initialization seed')
    parser.add_argument('--late-balance', action='store_true',
                        help='redistribute temperatures once before the final 256 learning sweeps')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--phase-move',choices=('off','uniform','learned'),default='off',
                        help='Replace one quarter of active Gaussian proposals with angular translations')
    parser.add_argument('--fast-slow', choices=('off', 'dense', 'sparse', 'drag', 'both'), default='off',
                        help='Unvalidated production kernel for the frozen Gaussian source move')
    parser.add_argument('--guard-swap', type=float, default=.12,
                        help='Keep both endpoints of weak settle links fully active. Zero disables guard.')
    parser.add_argument('--audit-cache-every', type=int, default=0,
                        help='Smoke tests only. Replay waveforms every N production sweeps.')
    parser.add_argument('--drag-scale', type=float, default=.35,
                        help='Scale for the symmetric cold fast-coordinate perturbation')
    parser.add_argument('--warmup', type=int, default=1024)
    parser.add_argument('--probe-sweeps', type=int, default=256)
    parser.add_argument('--proposal-warmup', type=int, default=2048)
    parser.add_argument('--settle-sweeps', type=int, default=256)
    parser.add_argument('--min-retained', type=int, default=5000)
    parser.add_argument('--max-retained', type=int, default=5000)
    parser.add_argument('--check-every', type=int, default=1000)
    parser.add_argument('--checkpoint-every', type=int, default=512)
    parser.add_argument('--warmup-checkpoint-every', type=int, default=128)
    parser.add_argument('--draw-buffer', type=int, default=512)
    parser.add_argument('--mode-jump-every', type=int, default=32)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--r07-arm', choices=tuple(warmup_r07.ARMS))
    parser.add_argument('--pause-settle-at', type=int, default=0, help='r07 smoke only')
    args = parser.parse_args(argv)
    if args.r07_arm and (args.fast_slow != 'dense' or args.phase_move != 'off' or
            args.spin_mode != 'cd_swap' or args.compact_passes or args.late_balance or
            args.proposal_warmup != 512 or args.settle_sweeps != 128 or
            (args.warmup+args.probe_sweeps)%16 or args.ladder_layers != 8):
        parser.error('r07 requires dense8, no angle/compact, cd_swap, aligned schedule and 512/128')
    if args.pause_settle_at and not (args.r07_arm and args.audit_cache_every and
                                     0 < args.pause_settle_at < warmup_r07.CAL and not args.resume):
        parser.error('pause-settle-at is restricted to a fresh audited r07 smoke')
    positive = (args.proposal_warmup, args.min_retained, args.max_retained, args.check_every,
                args.checkpoint_every, args.warmup_checkpoint_every, args.draw_buffer, args.cpu_chunk)
    if min(positive) <= 0 or args.min_retained > args.max_retained:
        parser.error('positive ordered budgets and intervals required')
    if min(args.warmup, args.probe_sweeps, args.settle_sweeps) < 0:
        parser.error('discarded budgets must be nonnegative')
    if not np.isfinite(args.spin_directed_scale) or args.spin_directed_scale <= 0:
        parser.error('invalid spin proposal scale')
    if args.late_balance and (not args.compact_passes or args.proposal_warmup < 512):
        parser.error('--late-balance requires compact passes and at least 512 learning sweeps')
    if not 0 <= args.guard_swap <= 1 or args.audit_cache_every < 0:
        parser.error('invalid guard or cache replay interval')
    if not np.isfinite(args.drag_scale) or args.drag_scale <= 0:
        parser.error('drag scale must be positive and finite')
    if args.fast_slow != 'off' and args.spin_mode != 'cd_swap':
        parser.error('experimental fast-slow schedule supports cd_swap only')
    if args.phase_move!='off' and (args.fast_slow not in ('dense','sparse') or args.proposal_warmup<64):
        parser.error('phase moves require dense or sparse and at least 64 learning sweeps')
    return args


def configure_sampler(model, covariance, positions, betas, args):
    base_betas = np.array([1., .5, .2, .1])
    selected = np.abs(np.log(betas[:, None])-np.log(base_betas[None])).argmin(axis=1)
    sampler = model._catalog_sampler_class(model, positions[selected], covariance[selected],
                                          betas, args.seed, anchors=positions[selected], width=.35)
    cp = sampler.cp
    sampler.swap_counts = np.zeros((len(betas)-1, 2), dtype=np.int64)
    sampler.labels = cp.arange(len(betas)*sampler.walkers, dtype=cp.int64).reshape(len(betas), sampler.walkers)
    sampler.visited_hot = cp.zeros(len(betas)*sampler.walkers, dtype=cp.bool_)
    sampler.round_trips = cp.zeros(len(betas)*sampler.walkers, dtype=cp.int64)
    sampler.temperature_index = cp.arange(len(betas), dtype=cp.int64)
    sampler.iteration = 0
    sampler.seed = args.seed
    sampler.rng.seed(args.seed)
    sampler.mode_jump_attempts = sampler.mode_jump_accepted = 0
    sampler.swap_temperatures = lambda: sampler_opt.swap_temperatures(sampler)
    if args.compact_passes:
        sampler.swap_temperatures = lambda: compact_pt.exchange(sampler, args.compact_passes)
    return sampler


def execute(args):
    global STOP
    STOP = False
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    out = args.out
    resume = args.resume or (out/'CHECKPOINT.npz').exists()
    if resume:
        if not (out/'CHECKPOINT.npz').exists():
            raise ValueError('phase checkpoint missing')
    else:
        out.mkdir(parents=True, exist_ok=False)
    pool = model = None
    began = time.perf_counter()
    try:
        spec = generic_model.event_spec(args.manifest, args.event)
        spec.setdefault('seed', args.seed)
        if args.start_seed is not None:
            if spec.get('initialization_mode', 'broad_prior') != 'broad_prior':
                raise ValueError('start-seed requires a broad-prior manifest')
            spec['seed'] = args.start_seed
        preparation = generic_model.read(Path(spec['source_root'])/'results/EVENT_PREPARATION.json')
        reference = float(preparation['reference_frequency'])
        worker_count, topology = runner.resolve_cpu_workers(args.cpu_workers)
        if args.waveform_backend == 'cpu':
            from .hybrid_common import CpuWavePool
            with np.load(Path(spec['source_root'])/'inputs/EVENT_PREPARED.npz', allow_pickle=False) as data:
                frequency = data['frequency'].copy()
            pool = CpuWavePool(worker_count, max_states=512, chunk=args.cpu_chunk, freq=frequency,
                               reference_frequency=reference)
        model, provenance = generic_model.create_event(spec)
        binding = bind_instance_prior(model)
        runner.bind_waveform(model, get_waveform('IMRPhenomXPHM'), args.waveform_backend, pool, 0, 4)
        optimization = sampler_opt.install(model)
        base, covariance, receipt = generic_model.make_sampler(model, spec)
        del base
        maybe_install_spin_mode(model, args.spin_directed_scale, args.spin_mode)
        positions = model._catalog_initialization[0]
        if args.ladder_layers == 8:
            initial_betas = np.array([1., .72, .5, .33, .2, .1, .035, .02])
        else:
            initial_betas = np.exp(np.linspace(0., np.log(.02), args.ladder_layers))
        sampler = configure_sampler(model, covariance, positions, initial_betas, args)
        budgets = {'warmup': args.warmup, 'probe': args.probe_sweeps,
                   'learn': args.proposal_warmup, 'settle': args.settle_sweeps}
        recipe = {'event': args.event, 'seed': args.seed, 'initialization_seed': spec['seed'],
                  'phase_move': args.phase_move, 'guard_swap': args.guard_swap, 'audit_cache_every': args.audit_cache_every,
                  'fast_slow': args.fast_slow, 'drag_scale': args.drag_scale,
                  'waveform_backend': args.waveform_backend, 'spin_mode': args.spin_mode,
                  'spin_directed_scale': args.spin_directed_scale, 'betas': initial_betas.tolist(),
                  'ladder_layers': args.ladder_layers, 'compact_passes': args.compact_passes, 'late_balance': args.late_balance,
                  'ladder_policy': 'balanced_log_gaps' if args.compact_passes else 'adapt_gaps_fixed_layers',
                  'budgets': budgets, 'mode_jump_every': args.mode_jump_every,
                  'cpu_workers': worker_count, 'cpu_chunk': args.cpu_chunk,
                  'prepared_input_sha256': spec['prepared_input_sha256'],
                  'preparation_sha256': generic_model.sha(Path(spec['source_root'])/'results/EVENT_PREPARATION.json'),
                  'implementation': {name: generic_model.sha(Path(__file__).with_name(name))
                                     for name in ('framework.py', 'phase_moves.py', 'fastslow.py', 'cache_audit.py', 'runner.py', 'hybrid_common.py', 'proposal_adaptation.py', 'discarded_phases.py', 'phase_checkpoint.py',
                                                  'stream_store.py', 'instance_event.py', 'compact_pt.py', 'rebalance.py', 'sampler_opt.py', 'spin_mode.py')}}
        if args.r07_arm:
            recipe['r07_arm'] = args.r07_arm
            recipe['implementation']['warmup_r07.py'] = generic_model.sha(Path(__file__).with_name('warmup_r07.py'))
        control = discarded_phases.initial_control()
        source_history, ridge_history = [], []
        if resume:
            control, source_history, ridge_history = phase_checkpoint.load(out/'CHECKPOINT.npz', sampler, recipe)
        if args.r07_arm:
            warmup_r07.attach(sampler, control, args.r07_arm)
        generic_model.write(out/'SETUP.json', {'run_recipe': recipe, 'instance_binding': binding,
                              'optimization': optimization, 'cpu_topology': topology,
                              'initial_betas': initial_betas.tolist(), 'source_receipt':
                              {k: v for k, v in receipt.items() if k != 'initial_ordinary'}})

        def checkpoint(state, source=(), ridge=()):
            fastslow.flush_counts(sampler, state)
            phase_moves.flush(sampler, state)
            phase_checkpoint.save(out/'CHECKPOINT.npz', sampler, state, recipe, source, ridge)

        def progress(state):
            generic_model.write(out/'PROGRESS.json', {'status': state['phase'].upper(),
                'sweeps': state['phase_sweeps'], 'retained': state['retained'],
                'seconds': time.perf_counter()-began, 'layers': sampler.temperatures,
                'checkpoint_count': state['checkpoint_count']})

        if not resume:
            checkpoint(control)
        if control['phase'] != 'production':
            ready = discarded_phases.run(sampler, control, budgets, checkpoint, progress,
                lambda: STOP or (args.pause_settle_at > 0 and control['phase'] == 'settle'
                                 and control['phase_sweeps'] == args.pause_settle_at),
                source_history, ridge_history,
                checkpoint_every=args.warmup_checkpoint_every,
                balance_fn=compact_pt.balance if args.compact_passes else None,
                late_fn=rebalance.redistribute if args.late_balance else None,
                phase_kind=args.phase_move, r07_arm=args.r07_arm)
            if not ready:
                generic_model.write(out/'REPORT.json', {'status': 'PAUSED_WARMUP', 'event': args.event,
                                                       'control': control, 'retained_sweeps': 0})
                return
        if args.r07_arm:
            warmup_r07.verify(sampler, control)
        if 'production_start_counts' not in control:
            control['production_start_counts'] = sampler.swap_counts.tolist()
            sampler.visited_hot.fill(False)
            sampler.round_trips.fill(0)
        sampler.proposal_metric.save(out/'PROPOSAL.npz')
        phase_moves.attach(sampler,control,args.phase_move)
        if args.fast_slow != 'off':
            fastslow.install(sampler, control, args.fast_slow, args.drag_scale, args.guard_swap)
        store_root = out/'DRAW_CHUNKS'
        store = ChunkStore(store_root, capacity=args.draw_buffer, resume=store_root.exists())
        if store.manifest['retained'] < control['retained']:
            raise ValueError('draws are shorter than the sampler checkpoint')
        store.rollback(control['retained'])
        buffer = DeviceDraws(sampler, store, args.draw_buffer)
        n0 = control['retained']
        converged, gate = False, None
        wave_start = pool.total_states if pool is not None else None
        retained_started = time.perf_counter()
        while control['retained'] < args.max_retained and not STOP:
            sampler.step(False)
            full = buffer.append(sampler)
            n = control['retained']+1
            if args.mode_jump_every > 0 and n % args.mode_jump_every == 0:
                accepted, attempted = runner.mode_jump(sampler, model, sampler.cp)
                sampler.mode_jump_accepted += accepted
                sampler.mode_jump_attempts += attempted
            control['retained'] = n
            control['phase_sweeps'] = n
            if args.audit_cache_every and (n % args.audit_cache_every == 0 or n == args.max_retained):
                cache_audit.replay(sampler,control)
            checking = n >= args.min_retained and (n % args.check_every == 0 or n == args.max_retained)
            if full or n % args.checkpoint_every == 0 or checking or STOP:
                buffer.flush()
                checkpoint(control)
                control['checkpoint_count'] += 1
                progress(control)
            if checking:
                physical, likelihood = store.materialize()
                gate = runner.primary_gate(physical, 1000., 1.03, .5, 100.)
                generic_model.write(out/'GATE.json', gate)
                generic_model.write(out/'PROGRESS.json', {'status': 'CHECKING_CONVERGENCE',
                    'retained': n, 'sweeps': n, 'gate_passed': gate['passed'], 'layers': sampler.temperatures,
                    'seconds': time.perf_counter()-began})
                converged = gate['passed']
                del physical, likelihood
                if converged:
                    break
        buffer.flush()
        checkpoint(control)
        elapsed = time.perf_counter()-retained_started
        physical, likelihood = store.materialize()
        generic_model.save_npz(out/'DRAWS.npz', physical=physical, log_likelihood=likelihood,
                               retained=control['retained'])
        if gate is None and len(physical) >= 32:
            gate = runner.primary_gate(physical, 1000., 1.03, .5, 100.)
            converged = gate['passed']
        if len(physical) and not args.no_plot:
            runner.make_corner(physical, out/'CORNER.png', f'{args.event}, {sampler.temperatures} layers, {len(physical)} sweeps')
        status = 'PAUSED' if STOP else ('CONVERGED_MAIN_POSTERIOR' if converged else 'MAX_RETAINED_WITHOUT_CONVERGENCE')
        counts = sampler.swap_counts - np.asarray(control['production_start_counts'])
        report = {'status': status, 'event': args.event, 'converged': converged, 'stop_gate': gate,
                  'experimental_kernel': args.fast_slow,
                  'angle_counts': control.get('angle_counts'),
                  'phase_plan': control.get('phase_plan'),
                  'cpu_waveform_rows_this_production': (pool.total_states-wave_start if pool is not None else None),
                  'includes_cache_audits': bool(args.audit_cache_every),
                  'fast_slow_counters': control.get('fast_slow'),
                  'validation_scope': 'single ladder operational gate only, no cross-run validation',
                  'retained_sweeps': control['retained'], 'resumed_from': n0,
                  'retained_seconds_this_invocation': elapsed,
                  'retained_steps_per_second': (control['retained']-n0)/max(elapsed, 1e-30),
                  'final_betas': sampler.betas.tolist(), 'run_recipe': recipe,
                  'source_receipt': {k: v for k, v in receipt.items() if k != 'initial_ordinary'},
                  'discarded_control': control, 'gpu_draw_buffer_bytes': buffer.bytes,
                  'legacy_full_gpu_draw_buffer_bytes': args.max_retained*32*56*8,
                  'factory_provenance': provenance,
                  'swap': {'scope': 'production only, endpoints sampled once per sweep',
                           'counts': counts.tolist(),
                           'by_pair': (counts[:, 0]/np.maximum(counts[:, 1], 1)).tolist(),
                           'hot_to_cold_returns': int(sampler.round_trips.sum())},
                  'proposal_counts': sampler.counts,
                  'mode_jump': {'attempted': sampler.mode_jump_attempts, 'accepted': sampler.mode_jump_accepted},
                  'invocation_seconds': time.perf_counter()-began}
        if args.r07_arm:
            report['r07_jumps'] = warmup_r07.report(sampler, control)
            report['cpu_waveform_rows_this_invocation'] = pool.total_states if pool is not None else None
        generic_model.write(out/'REPORT.json', report)
        generic_model.write(out/'DONE.json', {'status': status, 'seconds': time.perf_counter()-began})
        print(json.dumps({'status': status, 'retained': control['retained'],
                          'speed': report['retained_steps_per_second']}), flush=True)
    finally:
        try:
            if model is not None:
                model.close()
        finally:
            if pool is not None:
                pool.close()


def main(argv=None):
    args = arguments(argv)
    lock = acquire(args.out)
    try:
        execute(args)
    except Exception:
        if args.out.is_dir():
            generic_model.write(args.out/'ERROR.json', {'traceback': traceback.format_exc()})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
