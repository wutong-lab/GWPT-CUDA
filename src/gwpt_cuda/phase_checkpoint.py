"""Atomic sampler checkpoints for discarded and retained phases."""
import json

import numpy as np

from ._backend.generic_model import save_npz

ARRAYS = ('x', 'll', 'lp', 'physical', 'waves', 'A', 'B', 'labels', 'visited_hot',
          'round_trips', 'chol', 'centers', 'bank_chol', 'aligned_chol', 'widths')


def save(path, sampler, control, recipe, source_history, ridge_history):
    names = sorted(sampler.scales)
    metadata = {'control': control, 'recipe': recipe, 'betas': sampler.betas.tolist(),
                'seed': int(sampler.seed), 'iteration': int(sampler.iteration),
                'rng_state': sampler.rng.rng.bit_generator.state,
                'counts': sampler.counts, 'scale_names': names,
                'mode_jump_attempts': sampler.mode_jump_attempts,
                'mode_jump_accepted': sampler.mode_jump_accepted}
    arrays = {name: sampler.cp.asnumpy(getattr(sampler, name)) for name in ARRAYS}
    arrays['swap_counts'] = sampler.swap_counts.copy()
    arrays['scales'] = (np.stack([sampler.cp.asnumpy(sampler.scales[name]) for name in names])
                        if names else np.empty((0, sampler.groups)))
    arrays['source_history'] = np.asarray(source_history)
    arrays['ridge_history'] = np.asarray(ridge_history)
    if hasattr(sampler, 'proposal_metric'):
        arrays['source_chol'] = sampler.proposal_metric.source_chol
        arrays['ridge_chol'] = sampler.proposal_metric.ridge_chol
    metrics = getattr(sampler, 'cold_metrics', {})
    metadata['cold_metric_names'] = sorted(metrics)
    for index, name in enumerate(metadata['cold_metric_names']):
        arrays[f'cold_metric_{index}'] = sampler.cp.asnumpy(metrics[name])
    arrays['metadata'] = np.array(json.dumps(metadata))
    save_npz(path, **arrays)


def load(path, sampler, expected_recipe):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        if metadata['recipe'] != expected_recipe:
            raise ValueError('checkpoint execution recipe differs')
        if data['x'].shape != sampler.x.shape:
            raise ValueError('checkpoint temperature or walker layout differs')
        for name in ARRAYS:
            setattr(sampler, name, sampler.cp.asarray(data[name]))
        sampler.swap_counts = data['swap_counts'].copy()
        sampler.scales = {name: sampler.cp.asarray(data['scales'][i])
                          for i, name in enumerate(metadata['scale_names'])}
        sampler.counts = metadata['counts']
        sampler.seed, sampler.iteration = metadata['seed'], metadata['iteration']
        sampler.rng.rng.bit_generator.state = metadata['rng_state']
        sampler.betas = np.asarray(metadata['betas'])
        sampler.beta = sampler.cp.asarray(sampler.betas)
        sampler.mode_jump_attempts = metadata['mode_jump_attempts']
        sampler.mode_jump_accepted = metadata['mode_jump_accepted']
        if 'source_chol' in data:
            from .proposal_adaptation import ProposalMetric
            ProposalMetric(data['source_chol'], data['ridge_chol']).install(sampler)
        sampler.cold_metrics = {name: sampler.cp.asarray(data[f'cold_metric_{i}'])
                                for i, name in enumerate(metadata['cold_metric_names'])}
        return (metadata['control'], list(data['source_history'].copy()),
                list(data['ridge_history'].copy()))
