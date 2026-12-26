"""Resumable fixed-budget warmup, proposal learning and frozen settling."""
from collections import deque
import time

import numpy as np

from ._backend.generic_model import PERIODS, SOURCE
from . import warmup_r07
from .proposal_adaptation import ProposalMetric, proposal_cholesky


def initial_control():
    return {'phase': 'warmup', 'phase_sweeps': 0, 'retained': 0, 'updates': 0,
            'last_counts': None, 'metric_fitted': False, 'phase_seconds': {},
            'checkpoint_seconds': 0.0, 'checkpoint_count': 0}


def snapshot(sampler):
    from gwpe_cuda.aligned_ridge_transport import ridge_coordinates
    return (sampler.x[..., list(SOURCE)].get(),
            ridge_coordinates(sampler.physical, sampler.cp).get())


def run(sampler, control, budgets, checkpoint, progress, should_stop,
        source_history=(), ridge_history=(), snapshot_fn=snapshot,
        checkpoint_every=128, adapt_every=128, target_swap=.25, min_beta=.02, balance_fn=None, late_fn=None, phase_kind="off", r07_arm=None):
    sources = deque(source_history, maxlen=64)
    ridges = deque(ridge_history, maxlen=64)
    periods = {column: PERIODS[index] for column, index in enumerate(SOURCE) if index in PERIODS}
    phases = ('warmup', 'probe', 'learn', 'settle', 'production')
    if control['last_counts'] is None:
        control['last_counts'] = sampler.swap_counts.tolist()
    if late_fn is not None and budgets['learn'] < 512:
        raise ValueError('late ladder correction needs two 256-sweep learning windows')
    clock = time.perf_counter()

    def persist():
        nonlocal clock
        now = time.perf_counter()
        phase = control['phase']
        control['phase_seconds'][phase] = control['phase_seconds'].get(phase, 0.) + now-clock
        started = time.perf_counter()
        checkpoint(control, tuple(sources), tuple(ridges))
        control['checkpoint_seconds'] += time.perf_counter()-started
        control['checkpoint_count'] += 1
        clock = time.perf_counter()
        progress(control)

    while control['phase'] != 'production':
        phase = control['phase']
        budget = budgets[phase]
        if control['phase_sweeps'] >= budget:
            persist()
            control['phase'] = phases[phases.index(phase)+1]
            control['phase_sweeps'] = 0
            clock = time.perf_counter()
            persist()
            continue
        if should_stop():
            persist()
            return False
        if phase == 'settle' and control['phase_sweeps'] == 0:
            control['settle_start_counts'] = sampler.swap_counts.tolist()
        if phase=='learn' and late_fn is not None and control['phase_sweeps']==budget-512:
            control['pilot_start_counts']=sampler.swap_counts.tolist()
        sampler.step(phase in ('warmup', 'learn'))
        control['phase_sweeps'] += 1
        k = control['phase_sweeps']
        if r07_arm and phase == 'settle' and k == warmup_r07.CAL:
            warmup_r07.freeze(sampler, control)
        if phase == 'warmup' and k % adapt_every == 0:
            delta = sampler.swap_counts-np.asarray(control['last_counts'])
            if balance_fn is not None:
                sampler.betas = balance_fn(sampler.betas, delta)
            else:
                rates = delta[:, 0]/np.maximum(delta[:, 1], 1)
                gaps = -np.diff(sampler.betas)
                eta = .5/(1.+control['updates']/16.)**.6
                gaps = np.exp(np.log(np.maximum(gaps, 1e-12))+eta*(rates-target_swap))
                gaps = np.maximum(gaps, 1e-6)
                gaps *= (1.-min_beta)/gaps.sum()
                sampler.betas = np.r_[1., 1.-np.cumsum(gaps)]
                sampler.betas[-1] = min_beta
            sampler.beta = sampler.cp.asarray(sampler.betas)
            control['last_counts'] = sampler.swap_counts.tolist()
            control['updates'] += 1
        if phase == 'learn':
            if k % 8 == 0 or k == budget:
                source, ridge = snapshot_fn(sampler)
                sources.append(source)
                ridges.append(ridge)
                if r07_arm:
                    ll = sampler.cp.asnumpy(sampler.ll[0])
                    control.setdefault('r07_pilot', []).append(dict(
                        learn=k, logL_median=float(np.median(ll)), logL_sd=float(ll.std()),
                        Mc_mean=float(ridge[0,:,0].mean()), Mc_sd=float(ridge[0,:,0].std()),
                        q_mean=float(ridge[0,:,1].mean()), q_sd=float(ridge[0,:,1].std())))
            if k % 256 == 0 or k == budget:
                def selected(history):
                    if r07_arm:
                        return warmup_r07.window(r07_arm, history, k == budget)
                    return tuple(history)
                source = np.concatenate(selected(sources), axis=1)
                ridge = np.concatenate(selected(ridges), axis=1)
                metric = ProposalMetric(
                    np.stack([proposal_cholesky(points, periods) for points in source]),
                    np.stack([proposal_cholesky(points, {}) for points in ridge]))
                metric.install(sampler)
                if k == budget and phase_kind != 'off':
                    from .phase_moves import fit
                    control['phase_plan'] = fit(source, phase_kind)
                if not control['metric_fitted']:
                    sampler.scales['transport_metric'].fill(.45)
                    sampler.scales['aligned_ridge'].fill(.5)
                control['metric_fitted'] = True
                if r07_arm:
                    warmup_r07.after_fit(sampler, control, r07_arm, sources, ridges, k == budget, k)
            if late_fn is not None and k==budget-256:
                counts=sampler.swap_counts-np.asarray(control['pilot_start_counts'])
                old=sampler.betas.copy()
                sampler.betas=late_fn(old,counts)
                sampler.beta=sampler.cp.asarray(sampler.betas)
                control['pilot_regrid']={'old':old.tolist(),'new':sampler.betas.tolist(),
                                         'counts':counts.tolist(),'sweep':k}
                # Fit the final metric exclusively at the new temperatures.
                sources.clear()
                ridges.clear()
                persist()
                continue
        if k % checkpoint_every == 0 or k == budget or should_stop():
            persist()
    return True
