"""Single-temperature exact MH; batch only conditionally independent updates.

Reuses the user's latest validated FP64 waveform, target, coordinate changes,
frozen proposal bank, and MH corrections. DE keeps complementary-half updates.
No temperature replicas or temperature exchanges are performed.
"""
import hashlib
import math
import numpy as np
from gwpe_cuda.aligned_ridge_transport import AlignedRidgeSampler, ridge_proposal
from gwpe_cuda.perpendicular_spin_transport import radial_proposal
from gwpe_cuda.transport_sampler_candidate import SOURCE


class OrdinaryCUDA(AlignedRidgeSampler):
    def swap_temperatures(self):
        assert self.temperatures == 1


class BatchedOrdinaryCUDA(OrdinaryCUDA):
    """Combine independent halves; preserve RNG draws and the exact MH kernel."""

    def move(self, label, indices, kind, adapt):
        if kind == 'de':
            return super().move(label, indices, kind, adapt)
        if kind not in ('metric', 'aligned_ridge', 'spin_radial', 'pcn', 'pcn_z', 'inclination_prior'):
            raise ValueError(kind)
        cp = self.cp
        if label not in self.scales:
            initial = (2.38 / math.sqrt(14) if kind == 'metric' else
                       .95 if kind == 'pcn_z' else 1. if kind == 'spin_radial' else
                       .5 if kind in ('pcn', 'aligned_ridge') else .03)
            self.scales[label] = cp.full(self.groups, initial, dtype=cp.float64)
            self.counts[label] = [0, 0]
        block = cp.asarray(indices, dtype=cp.int64)
        proposed, corrections, supported, uniforms = [], [], [], []
        for side in (0, 1):
            key = f'{self.seed}:{self.iteration}:{label}:{side}'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            active = cp.arange(side * self.half, (side + 1) * self.half)
            old = self.x[:, active]
            new = old.copy()
            correction = cp.zeros(old.shape[:2], dtype=cp.float64)
            valid = cp.ones(old.shape[:2], dtype=cp.bool_)
            if kind == 'metric':
                normal = self.rng.standard_normal((self.groups, self.half, 14))
                logw = self.component_logweights(old)
                if self.centers.shape[1] == 1:
                    chosen = cp.zeros((self.groups, self.half), dtype=cp.int64)
                else:
                    cdf = cp.cumsum(cp.exp(logw), axis=-1)
                    cdf[:, :, -1] = 1.
                    chosen = cp.sum(self.rng.random_sample((self.groups, self.half, 1)) > cdf, axis=-1)
                chol = self.bank_chol[self.temperature_index[:, None], chosen]
                new[:, :, block] += self.scales[label][:, None, None] * cp.einsum('gwij,gwj->gwi', chol, normal)
                new = self.model.normalize_positions_device(new)
                correction = cp.take_along_axis(self.component_logweights(new) - logw, chosen[:, :, None], axis=-1)[:, :, 0]
            elif kind == 'aligned_ridge':
                delta = self.scales[label][:, None, None] * cp.einsum('gij,gwj->gwi', self.aligned_chol[self.temperature_index], self.rng.standard_normal((*old.shape[:2], 4)))
                new, correction, valid = ridge_proposal(old, self.physical[:, active], delta, cp)
            elif kind == 'spin_radial':
                new, correction, valid = radial_proposal(old, self.physical[:, active], self.rng.random_sample((*old.shape[:2], 2)), xp=cp)
            elif kind in ('pcn', 'pcn_z'):
                rho = self.scales[label][:, None, None]
                precision = self.beta[:, None, None] if kind == 'pcn_z' else 1.
                values = cp.sqrt(1 - rho * rho) * old[:, :, block] + rho * self.rng.standard_normal((self.groups, self.half, len(indices))) / cp.sqrt(precision)
                new[:, :, block] = values
                correction = .5 * cp.sum(precision * (values**2 - old[:, :, block]**2), axis=2)
                new = self.model.normalize_positions_device(new)
            else:
                theta = cp.arccos(2 * self.rng.random_sample((self.groups, self.half)) - 1)
                new[:, :, 8] = cp.log(theta) - cp.log(math.pi - theta)
                correction = self.theta_logq(old[:, :, 8], self.physical[:, active, 8]) - self.theta_logq(new[:, :, 8], theta)
                new = self.model.normalize_positions_device(new)
            proposed.append(new)
            corrections.append(correction)
            supported.append(valid)
            uniforms.append(self.rng.random_sample(old.shape[:2]))
        new = cp.concatenate(proposed, axis=1)
        correction = cp.concatenate(corrections, axis=1)
        valid = cp.concatenate(supported, axis=1)
        uniform = cp.concatenate(uniforms, axis=1)
        active = cp.arange(self.walkers)
        if kind == 'pcn_z':
            result = self.z_only(new, active)
        else:
            wave = None if min(indices) < 10 else self.waves.reshape(-1, 2, len(self.model.frequency))
            result = self.transport.evaluate(new.reshape(-1, self.dim), wave)
        shape = (self.groups, self.walkers)
        ll = result['log_likelihood'].reshape(shape)
        lp = result['log_prior'].reshape(shape)
        ratio = self.beta[:, None] * (ll - self.ll) + lp - self.lp + correction
        take = (cp.log(uniform) < ratio) & valid & result['valid'].reshape(shape)
        self.x = cp.where(take[:, :, None], new, self.x)
        for field, key, extra in (('ll', 'log_likelihood', ()), ('lp', 'log_prior', ()),
                                  ('physical', 'physical', (self.dim,)), ('waves', 'wave_at_reference', (2, -1)),
                                  ('A', 'A', ()), ('B', 'B', ())):
            values = getattr(self, field)
            candidate = result[key].reshape(*shape, *extra)
            setattr(self, field, cp.where(take[(...,) + (None,) * len(extra)], candidate, values))
        self.counts[label][0] += int(take.sum())
        self.counts[label][1] += self.groups * self.walkers
        if adapt and kind not in ('spin_radial', 'inclination_prior', 'pcn_z'):
            gain = min(.1, 1 / math.sqrt(self.iteration + 10))
            high = .95 if kind == 'pcn' else 3.
            self.scales[label] = cp.clip(self.scales[label] * cp.exp(gain * (take.mean(axis=1) - .234)), 1e-5, high)


def same_state(a, b):
    cp = a.cp
    fields = ['x', 'physical', 'll', 'lp', 'waves', 'A', 'B']
    checks = {k: bool(cp.array_equal(getattr(a, k), getattr(b, k))) for k in fields}
    checks['scales'] = a.scales.keys() == b.scales.keys() and all(bool(cp.array_equal(a.scales[k], b.scales[k])) for k in a.scales)
    checks['counts'] = a.counts == b.counts
    checks['iteration'] = a.iteration == b.iteration
    return checks
