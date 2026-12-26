"""Spin-block MH proposals and deterministic move schedules."""
import hashlib
import math
import os

import numpy as np

FIELDS = (('ll', 'log_likelihood'), ('lp', 'log_prior'), ('physical', 'physical'),
          ('waves', 'wave_at_reference'), ('A', 'A'), ('B', 'B'))


def projected_spins(physical, xp):
    h = physical[..., 2:4] * xp.cos(physical[..., 4:6])
    return xp.concatenate((physical[..., 2:6], (h[..., 0] - h[..., 1])[..., None]), axis=-1)


def directed_proposal(native, physical, difference_jump, xp, ridge):
    q = physical[..., 1]
    delta = xp.zeros((*q.shape, 4), dtype=xp.float64)
    unit = difference_jump / (1. + q)
    delta[..., 2] = q * unit
    delta[..., 3] = -unit
    return ridge(native, physical, delta, xp)


def axial_independence(native, physical, uniforms, xp, ridge, change_difference):
    """Draw h1-h2 from a mixture of two truncated Cauchy densities."""
    q = physical[..., 1]
    a, tilt = physical[..., 2:4], physical[..., 4:6]
    h1, h2 = (a * xp.cos(tilt)).T
    r1, r2 = (a * xp.sin(tilt)).T
    c = (h1 + q * h2) / (1 + q)
    old = h1 - h2
    coeff1, coeff2 = (1 + q) / q, 1 + q
    limit1 = xp.sqrt(xp.maximum(.99**2 - r1 * r1, 0.))
    limit2 = xp.sqrt(xp.maximum(.99**2 - r2 * r2, 0.))
    lo = xp.maximum((-limit1 - c) * coeff1, (c - limit2) * coeff2)
    hi = xp.minimum((limit1 - c) * coeff1, (c + limit2) * coeff2)
    center = xp.stack((-c * coeff1, c * coeff2), axis=1)
    width = xp.maximum(xp.stack((r1 * coeff1, r2 * coeff2), axis=1), 1e-6)
    start = xp.arctan((lo[:, None] - center) / width)
    stop = xp.arctan((hi[:, None] - center) / width)
    span = stop - start
    component = (uniforms[:, 0] >= .5).astype(xp.int64)
    row = xp.arange(len(old))
    angle = start[row, component] + uniforms[:, 1] * span[row, component]
    draw = center[row, component] + width[row, component] * xp.tan(angle)
    proposal, correction, valid = change_difference(native, physical, draw - old, xp, ridge)

    def log_density(value):
        unit = (value[:, None] - center) / width
        log_terms = -xp.log(width) - xp.log1p(unit * unit) - xp.log(span)
        return xp.logaddexp(log_terms[:, 0], log_terms[:, 1])

    correction = correction + log_density(old) - log_density(draw)
    valid = valid & (draw > lo) & (draw < hi) & xp.isfinite(correction)
    return proposal, correction, valid


def maybe_install_spin_mode(model, directed_scale=None, mode=None):
    if mode is None:
        mode = os.environ.get('GWPT_SPIN_MODE', '').strip()
    if mode == 'none':
        return None
    if directed_scale is None:
        directed_scale = float(os.environ.get('GWPT_SPIN_DIRECTED_SCALE', '0.25'))
    if mode not in ('directed', 'cauchy', 'alternating_radial', 'pt_swap',
                    'cauchy_extra', 'directed_extra', 'cauchy_directed_extra',
                    'cauchy_directed2_extra', 'spin_indep_extra', 'cauchy_directed_a2indep',
                    'cauchy_directed2_a2indep', 'boost_ridge', 'boost_metric', 'de_cold', 'de_cold2',
                    'prior_rot8', 'prior_rot4', 'prior_at_extra', 'cd_a2prior', 'cd_cold',
                    'joint_prior_cold', 'joint_prior_cold2', 'cd_boost', 'cd2_a2cold', 'slice_spin',
                    'rw_de', 'rw_sky', 'rw_joint', 'no_swap', 'ens_shift', 'ens_shift2', 'eff_spin', 'split_ridge', 'cauchy_eff', 'cd_swap', 'cd_swap2', 'cd_mix'):
        return None
    if not math.isfinite(directed_scale) or directed_scale <= 0:
        raise ValueError('directed scale must be positive and finite')
    from gwpe_cuda.aligned_ridge_transport import ridge_logjac, ridge_proposal
    from gwpe_cuda.perpendicular_spin_transport import radial_proposal
    ridge = ridge_proposal
    radial = radial_proposal
    base_class = model._catalog_sampler_class

    class SpinSampler(base_class):
        spin_mode = mode

        def step(self, adapt=False):
            if mode == 'no_swap':
                real = self.swap_temperatures
                self.swap_temperatures = lambda: None
                try:
                    super().step(adapt)
                finally:
                    self.swap_temperatures = real
                return
            super().step(adapt)
            if mode == 'pt_swap':
                saved_seed, saved_it = self.seed, self.iteration
                rounds = int(os.environ.get('GWPT_EXTRA_SWAPS', '8'))
                for r in range(rounds):
                    self.seed = saved_seed + 7919 * (r + 1) + 104729 * (r % 3)
                    self.iteration = saved_it + (r % 2)
                    self.swap_temperatures()
                self.seed, self.iteration = saved_seed, saved_it

        def move(self, label, indices, kind, adapt):
            if self.spin_mode in ('prior_rot8', 'prior_rot4'):
                if (kind == 'metric' and not adapt) or (self.spin_mode == 'prior_rot4' and kind == 'spin_radial' and not adapt):
                    self.move_prior_spin(label)
                    return
            if self.spin_mode in ('de_cold', 'de_cold2'):
                trigger = (kind == 'metric' and self.iteration % 4 == 0) or (self.spin_mode == 'de_cold2' and kind == 'aligned_ridge')
                if trigger:
                    super().move(label, indices, kind, adapt)
                    try:
                        self.de_cold_spin()
                    except Exception as exc:
                        if not getattr(self, '_de_error_reported', False):
                            self._de_error_reported = True
                            print('de_cold failed (once):', repr(exc), flush=True)
                    return
            if self.spin_mode in ('boost_ridge', 'boost_metric'):
                import os as _os
                boost = float(_os.environ.get('GWPT_SPIN_BOOST', '4'))
                targets = ('aligned_ridge', 'spin_radial') if self.spin_mode == 'boost_ridge' else ('metric',)
                if kind in targets:
                    cp = self.cp
                    initial = .5 if kind == 'aligned_ridge' else 1. if kind == 'spin_radial' else (2.38 / 14 ** .5 if kind == 'metric' else .5)
                    if label not in self.scales:
                        self.scales[label] = cp.full(self.groups, initial * boost, dtype=cp.float64)
                        self.counts[label] = [0, 0]
                        return super().move(label, indices, kind, adapt)
                    saved = self.scales[label]
                    self.scales[label] = saved * boost
                    try:
                        return super().move(label, indices, kind, adapt)
                    finally:
                        self.scales[label] = saved
            measure = label in ('aligned_ridge', 'spin_radial', 'transport_metric', 'joint')
            if measure:
                before = projected_spins(self.physical[0], self.cp)
                old = self.x[0].copy()
            if self.spin_mode in ('directed', 'cauchy') and kind == 'aligned_ridge' and self.iteration % 8 == 6:
                self.move_spin(label, self.spin_mode)
                label = f'{self.spin_mode}_spin'
            elif self.spin_mode in ('cauchy_extra', 'directed_extra') and kind == 'aligned_ridge' and self.iteration % 8 == 6:
                super().move(label, indices, kind, adapt)
                extra_mode = self.spin_mode.split('_')[0]
                self.move_spin(label, extra_mode)
                label = f'{extra_mode}_extra_spin'
            elif self.spin_mode == 'cauchy_directed_extra' and kind == 'aligned_ridge' and self.iteration % 8 in (2, 6):
                super().move(label, indices, kind, adapt)
                extra_mode = 'cauchy' if self.iteration % 8 == 6 else 'directed'
                self.move_spin(label, extra_mode)
                label = f'{extra_mode}_extra_spin'
            elif self.spin_mode in ('joint_prior_cold', 'joint_prior_cold2') and (kind == 'aligned_ridge' or (self.spin_mode == 'joint_prior_cold2' and kind == 'metric' and self.iteration % 4 == 0)):
                super().move(label, indices, kind, adapt)
                self._joint_prior_cold(label)
                label = 'joint_prior_spin'
            elif self.spin_mode == 'cd_swap':
                if kind == 'aligned_ridge':
                    if self.iteration % 8 == 2:
                        super().move(label, indices, kind, adapt)
                    else:
                        extra_mode = 'cauchy' if (self.iteration // 8) % 2 == 0 else 'directed'
                        self.move_spin(label, extra_mode)
                        label = f'{extra_mode}_swap_spin'
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'cd_mix':
                if kind == 'aligned_ridge':
                    if self.iteration % 8 == 2:
                        self.move_spin(label, 'directed')
                        label = 'directed_swap_spin'
                    else:
                        super().move(label, indices, kind, adapt)
                        self.move_spin(label, 'cauchy')
                        label = 'cauchy_extra_spin'
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'cd_swap2':
                if kind == 'aligned_ridge':
                    extra_mode = 'directed' if self.iteration % 8 == 2 else 'cauchy'
                    self.move_spin(label, extra_mode)
                    label = f'{extra_mode}_swap_spin'
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'cauchy_eff':
                if kind == 'aligned_ridge' and self.iteration % 8 == 6:
                    super().move(label, indices, kind, adapt)
                    self.move_spin(label, 'cauchy')
                    label = 'cauchy_extra_spin'
                elif kind == 'metric' and self.iteration % 16 == 12:
                    self._effective_spin_move()
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'split_ridge':
                if kind == 'aligned_ridge':
                    if self.iteration % 8 == 2:
                        self._move_mass_split()
                    else:
                        self._move_h_split()
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'eff_spin':
                if kind == 'metric' and self.iteration % 16 == 12:
                    self._effective_spin_move()
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'ens_shift2':
                every = int(os.environ.get('GWPT_ENS_EVERY', '2'))
                trigger = kind == 'aligned_ridge'
                if every <= 2:
                    trigger = trigger or (kind == 'metric' and self.iteration % 4 == 0)
                if trigger:
                    super().move(label, indices, kind, adapt)
                    self._ens_shift2(label)
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'ens_shift':
                if kind == 'aligned_ridge' and self.iteration % int(os.environ.get('GWPT_ENS_EVERY', '8')) == 2:
                    super().move(label, indices, kind, adapt)
                    self._ens_shift(label)
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode in ('rw_de', 'rw_sky', 'rw_joint'):
                replace = (self.spin_mode == 'rw_de' or
                           (self.spin_mode == 'rw_sky' and label == 'sky') or
                           (self.spin_mode == 'rw_joint' and label == 'joint'))
                if kind == 'de' and replace:
                    self._rw_de(label, indices)
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'slice_spin':
                if kind == 'aligned_ridge':
                    super().move(label, indices, kind, adapt)
                    self._slice_spin(label)
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'cd2_a2cold':
                if kind == 'aligned_ridge' and self.iteration % 8 in (2, 4, 6):
                    super().move(label, indices, kind, adapt)
                    rem = self.iteration % 8
                    if rem == 2:
                        self.move_spin(label, 'directed')
                        label = 'directed_extra_spin'
                    elif rem == 4:
                        self.move_prior_spin(label, force=1, cold_only=True)
                        label = 'a2_cold_prior'
                    else:
                        self.move_spin(label, 'cauchy')
                        label = 'cauchy_extra_spin'
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'cd_boost':
                import os as _os
                boost = float(_os.environ.get('GWPT_SPIN_RADIAL_BOOST', '1.5'))
                if kind == 'spin_radial' and not adapt:
                    cp = self.cp
                    if label not in self.scales:
                        self.scales[label] = cp.full(self.groups, boost, dtype=cp.float64)
                        self.counts[label] = [0, 0]
                        return super().move(label, indices, kind, adapt)
                    saved = self.scales[label]
                    self.scales[label] = saved * boost
                    try:
                        return super().move(label, indices, kind, adapt)
                    finally:
                        self.scales[label] = saved
                if kind == 'aligned_ridge' and self.iteration % 8 in (2, 6):
                    super().move(label, indices, kind, adapt)
                    extra_mode = 'cauchy' if self.iteration % 8 == 6 else 'directed'
                    self.move_spin(label, extra_mode)
                    label = f'{extra_mode}_extra_spin'
                else:
                    super().move(label, indices, kind, adapt)
            elif self.spin_mode == 'cd_cold' and kind == 'aligned_ridge' and self.iteration % 8 in (2, 6):
                super().move(label, indices, kind, adapt)
                extra_mode = 'cauchy' if self.iteration % 8 == 6 else 'directed'
                self.move_spin(label, extra_mode, cold_only=True)
                label = f'{extra_mode}_cold_spin'
            elif self.spin_mode == 'cd_a2prior' and kind == 'aligned_ridge' and self.iteration % 8 in (2, 6):
                super().move(label, indices, kind, adapt)
                extra_mode = 'cauchy' if self.iteration % 8 == 6 else 'directed'
                self.move_spin(label, extra_mode)
                label = f'{extra_mode}_extra_spin'
            elif self.spin_mode == 'cd_a2prior' and kind == 'metric' and self.iteration % 4 == 0:
                super().move(label, indices, kind, adapt)
                self.move_prior_spin(label, force=1)
                label = 'a2_prior_spin'
            elif self.spin_mode == 'prior_at_extra' and (kind == 'aligned_ridge' or (kind == 'metric' and self.iteration % 4 == 0)):
                super().move(label, indices, kind, adapt)
                if not hasattr(self, 'at_counter'):
                    self.at_counter = 0
                choice = (1, 2, 3)[self.at_counter % 3]
                self.at_counter += 1
                self.move_prior_spin(label, force=choice, cold_only=True)
                label = 'prior_at_spin'
            elif self.spin_mode in ('prior1_extra', 'prior1_2_extra') and (kind == 'aligned_ridge' or (self.spin_mode == 'prior1_2_extra' and kind == 'metric' and self.iteration % 4 == 0)):
                super().move(label, indices, kind, adapt)
                self.move_prior_spin(label, cold_only=True)
                label = 'prior_spin'
            elif self.spin_mode == 'spin_indep_extra' and kind == 'aligned_ridge':
                super().move(label, indices, kind, adapt)
                self.move_prior_spin(label, cold_only=True)
                label = 'prior_spin'
            elif self.spin_mode == 'cauchy_directed2_a2indep' and kind == 'aligned_ridge' and (self.iteration % 8 in (2, 4, 6) or self.iteration % 16 == 0):
                super().move(label, indices, kind, adapt)
                rem = self.iteration % 8
                if rem == 2 or rem == 4:
                    self.move_spin(label, 'directed')
                    label = 'directed_extra_spin'
                elif rem == 6:
                    self.move_spin(label, 'cauchy')
                    label = 'cauchy_extra_spin'
                else:
                    self.move_prior_spin(label, force=1)
                    label = 'a2_prior_spin'
            elif self.spin_mode == 'cauchy_directed_a2indep' and kind == 'aligned_ridge' and self.iteration % 8 in (2, 4, 6):
                super().move(label, indices, kind, adapt)
                rem = self.iteration % 8
                if rem == 2:
                    self.move_spin(label, 'directed')
                    label = 'directed_extra_spin'
                elif rem == 4:
                    self.move_prior_spin(label, force=1)
                    label = 'a2_prior_spin'
                else:
                    self.move_spin(label, 'cauchy')
                    label = 'cauchy_extra_spin'
            elif self.spin_mode == 'cauchy_directed2_extra' and kind == 'aligned_ridge' and self.iteration % 8 in (2, 4, 6):
                super().move(label, indices, kind, adapt)
                extra_mode = 'cauchy' if self.iteration % 8 == 6 else 'directed'
                self.move_spin(label, extra_mode)
                label = f'{extra_mode}_extra_spin'
            elif self.spin_mode == 'alternating_radial' and kind == 'spin_radial' and self.iteration % 8 == 5:
                spin = (self.iteration // 8) % 2
                self.move_spin(label, 'single_radial', spin)
                label = f'spin_radial_{spin + 1}'
            else:
                super().move(label, indices, kind, adapt)
            if measure:
                cp = self.cp
                if not hasattr(self, 'cold_metrics'):
                    self.cold_metrics = {}
                if label not in self.cold_metrics:
                    self.cold_metrics[label] = cp.zeros(7, dtype=cp.float64)
                metrics = self.cold_metrics[label]
                after = projected_spins(self.physical[0], cp)
                metrics[0] += self.walkers
                metrics[1] += cp.count_nonzero(cp.any(self.x[0] != old, axis=-1))
                metrics[2:] += cp.sum((after - before) ** 2, axis=0)

        def de_cold_spin(self, gamma=1.0, cols=(2, 3, 4, 5, 6, 7)):
            """Cold-only differential-evolution (gamma=1) move on the spin block."""
            cp = self.cp
            nw = self.x.shape[1]
            key = f'{self.seed}:{self.iteration}:de_cold'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            i = cp.arange(nw)
            u1 = self.rng.random_sample(nw)
            u2 = self.rng.random_sample(nw)
            j = cp.asarray((u1 * nw).astype(cp.int64))
            k = cp.asarray((u2 * nw).astype(cp.int64))
            j = cp.where(j == i, (j + 1) % nw, j)
            k = cp.where(k == i, (k + 1) % nw, k)
            old = self.x[0]
            new = old.copy()
            for c in cols:
                new[:, c] = old[:, c] + gamma * (old[j, c] - old[k, c])
            new = self.model.normalize_positions_device(new[None, ...])[0]
            result = self.transport.evaluate(new)
            log_ratio = (result['log_likelihood'] - self.ll[0]) + (result['log_prior'] - self.lp[0])
            valid = result['valid']
            take = valid & (cp.log(self.rng.random_sample(nw)) < log_ratio)
            self.x[0] = cp.where(take[:, None], new, old)
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                sub = arr[0]
                mask = take[(...,) + (None,) * (sub.ndim - 1)]
                arr[0] = cp.where(mask, result[key2].reshape(sub.shape), sub)

        def move_prior_spin(self, label, force=None, cold_only=False):
            """Independence MH draw of one spin coordinate from its uniform prior."""
            if cold_only:
                return self._move_prior_spin_cold(label, force)
            import math
            cp = self.cp
            key = f'{self.seed}:{self.iteration}:{label}:prior'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            if force is None:
                count = getattr(self, 'rotation_counter', 0)
                choice = count % 4
                self.rotation_counter = count + 1
            else:
                choice = int(force)
            new = self.x.copy()
            uniform = self.rng.random_sample(new.shape[:-1])
            u = cp.asarray(uniform, dtype=cp.float64)
            if choice in (0, 1):
                # prior on a_i is Uniform(0, 0.99): proposal == prior, exact
                draw = 0.99 * u
                col = 2 + choice
                new[..., col] = cp.log(draw) - cp.log(0.99 - draw)
            else:
                # prior on tilt is uniform in cos(theta): draw cos ~ U(-1, 1)
                cos_draw = 1.0 - 2.0 * u
                draw = cp.arccos(cos_draw)
                col = 4 + (choice - 2)
                new[..., col] = cp.log(draw) - cp.log(math.pi - draw)
            result = self.transport.evaluate(new.reshape(-1, new.shape[-1]))
            shape = (self.groups, self.walkers)
            ll = result['log_likelihood'].reshape(shape)
            lp = result['log_prior'].reshape(shape)
            log_ratio = self.beta[:, None] * (ll - self.ll)
            take = result['valid'].reshape(shape) & (cp.log(self.rng.random_sample(shape)) < log_ratio)
            self.x = cp.where(take[..., None], new, self.x)
            for field, key2 in FIELDS:
                old = getattr(self, field)
                mask = take[(...,) + (None,) * (old.ndim - 2)]
                setattr(self, field, cp.where(mask, result[key2].reshape(old.shape), old))

        def _move_mass_split(self):
            """2D Gaussian RW on (Mc,q) native coordinates, cold ensemble only (symmetric proposal)."""
            cp = self.cp
            self.scales.setdefault('aligned_ridge', cp.full(self.groups, 0.5))
            self.counts.setdefault('aligned_ridge', [0, 0])
            scale = float(os.environ.get('GWPT_SPLIT_SCALE', '0.25'))
            old = self.x[0]
            sd = cp.asarray(self.physical[0][:, :2].std(axis=0))
            key = f'{self.seed}:{self.iteration}:mass_split'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            delta = scale * sd * cp.asarray(self.rng.standard_normal((len(old), 2)))
            new = old.copy()
            new[:, 0] += delta[:, 0]; new[:, 1] += delta[:, 1]
            result = self.transport.evaluate(new)
            dll = cp.where(result['valid'], result['log_likelihood'], -cp.inf) - self.ll[0]
            dlp = cp.where(result['valid'], result['log_prior'], -cp.inf) - self.lp[0]
            log_ratio = dll + dlp
            take = cp.log(cp.asarray(self.rng.random_sample(len(old)))) < log_ratio
            self.x[0] = cp.where(take[:, None], new, old)
            for field, result_key in FIELDS:
                arr = getattr(self, field)
                mask = take[(...,) + (None,) * (arr[0].ndim - 1)]
                arr[0] = cp.where(mask, result[result_key].reshape(arr[0].shape), arr[0])
            tot = self.counts.setdefault('mass_split', [0, 0]); tot[0] += int(take.sum()); tot[1] += len(take)

        @staticmethod
        def _h_from_phys(phys, cp):
            a1, a2, t1, t2 = phys[:, 2], phys[:, 3], phys[:, 4], phys[:, 5]
            h1 = a1 * cp.cos(t1); h2 = a2 * cp.cos(t2)
            r1 = a1 * cp.sin(t1); r2 = a2 * cp.sin(t2)
            return h1, h2, r1, r2

        @staticmethod
        def _log_jac(h, r, a, t, cp):
            P = 0.99 / (a * (0.99 - a)) * h / a
            Q = math.pi / (t * (math.pi - t)) * (-r / (a * a))
            return 0.5 * cp.log(P * P + Q * Q)

        def _move_h_split(self):
            """2D move on (h1,h2) at fixed radii (exact surface Jacobian)."""
            cp = self.cp
            self.scales.setdefault('aligned_ridge', cp.full(self.groups, 0.5))
            self.counts.setdefault('aligned_ridge', [0, 0])
            scale = float(os.environ.get('GWPT_SPLIT_HSCALE', '0.35'))
            phys = self.physical[0]
            h1, h2, r1, r2 = self._h_from_phys(phys, cp)
            old = self.x[0]
            cell = cp.stack([h1, h2], axis=1)
            sd = cell.std(axis=0)
            key = f'{self.seed}:{self.iteration}:h_split'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            delta = scale * sd * cp.asarray(self.rng.standard_normal((len(old), 2)))
            nh1 = h1 + delta[:, 0]; nh2 = h2 + delta[:, 1]
            na1 = cp.sqrt(nh1 * nh1 + r1 * r1); na2 = cp.sqrt(nh2 * nh2 + r2 * r2)
            nt1 = cp.arctan2(r1, nh1); nt2 = cp.arctan2(r2, nh2)
            valid = (na1 < 0.99) & (na2 < 0.99) & (nt1 > 1e-6) & (nt1 < math.pi - 1e-6) & (nt2 > 1e-6) & (nt2 < math.pi - 1e-6)
            new = old.copy()
            new[:, 2] = cp.log(na1) - cp.log(0.99 - na1)
            new[:, 3] = cp.log(na2) - cp.log(0.99 - na2)
            new[:, 4] = cp.log(nt1) - cp.log(math.pi - nt1)
            new[:, 5] = cp.log(nt2) - cp.log(math.pi - nt2)
            result = self.transport.evaluate(new)
            dll = cp.where(result['valid'], result['log_likelihood'], -cp.inf) - self.ll[0]
            dlp = cp.where(result['valid'], result['log_prior'], -cp.inf) - self.lp[0]
            logJ_old = self._log_jac(h1, r1, phys[:, 2], phys[:, 4], cp) + self._log_jac(h2, r2, phys[:, 3], phys[:, 5], cp)
            logJ_new = self._log_jac(nh1, r1, na1, nt1, cp) + self._log_jac(nh2, r2, na2, nt2, cp)
            log_ratio = dll + dlp + cp.where(valid, logJ_new - logJ_old, -cp.inf)
            take = cp.asarray(self.rng.random_sample(len(old)))
            take = cp.log(take) < log_ratio
            self.x[0] = cp.where(take[:, None], new, old)
            for field, result_key in FIELDS:
                arr = getattr(self, field)
                mask = take[(...,) + (None,) * (arr[0].ndim - 1)]
                arr[0] = cp.where(mask, result[result_key].reshape(arr[0].shape), arr[0])
            tot = self.counts.setdefault('h_split', [0, 0]); tot[0] += int(take.sum()); tot[1] += len(take)
            if tot[1] % 200 == 0:
                print('h_split acceptance %.3f mass_split %.3f' % (tot[0]/tot[1], (self.counts.get('mass_split',[0,1])[0]/max(1,self.counts.get('mass_split',[0,1])[1]))), flush=True)

        def _effective_spin_move(self):
            """Exact R H^n R spin-prior refresh at fixed q, chi_eff, chi_p (equal-budget metric slot)."""
            from .effective_spin_proposal import effective_spin_proposal
            cp = self.cp
            key = f'{self.seed}:{self.iteration}:effective_spin'.encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
            rng = np.random.default_rng(seed)
            candidate, correction, valid = effective_spin_proposal(
                self.x.get(), self.physical.get(), rng)
            new = cp.asarray(candidate)
            result = self.transport.evaluate(new.reshape(-1, new.shape[-1]))
            shape = (self.groups, self.walkers)
            ratio = (self.beta[:, None] * (result['log_likelihood'].reshape(shape) - self.ll)
                     + result['log_prior'].reshape(shape) - self.lp + cp.asarray(correction))
            take = (cp.asarray(valid) & result['valid'].reshape(shape)
                    & (cp.asarray(np.log(rng.random(shape))) < ratio))
            self.x = cp.where(take[..., None], new, self.x)
            for field, result_key in FIELDS:
                old = getattr(self, field)
                mask = take[(...,) + (None,) * (old.ndim - 2)]
                setattr(self, field, cp.where(mask, result[result_key].reshape(old.shape), old))
            totals = self.counts.setdefault('effective_spin', [0, 0])
            totals[0] += int(take.sum()); totals[1] += self.groups * self.walkers

        def _ens_shift2(self, label):
            """Collective cold-ensemble translation along a fixed slow-mode direction (physical spin coords)."""
            cp = self.cp
            scale = float(os.environ.get('GWPT_ENS_SCALE', '0.3'))
            v = cp.asarray(np.array([float(x) for x in os.environ.get('GWPT_ENS_DIR', '0,0,-0.36,0.68,0.62').split(',')]))
            key = f'{self.seed}:{self.iteration}:{label}:ensshift2'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            old = self.x[0]
            phys = self.physical[0]
            # posterior-like scales from current cold ensemble scatter
            sd = cp.asarray(phys[:, 2:6].std(axis=0))
            z = self.rng.standard_normal(1)
            d = scale * sd * v[:4] * z
            new_phys = phys.copy()
            a1 = cp.clip(new_phys[:, 2] + d[0], 1e-6, .99 - 1e-6)
            a2 = cp.clip(new_phys[:, 3] + d[1], 1e-6, .99 - 1e-6)
            t1 = cp.clip(new_phys[:, 4] + d[2], 1e-6, math.pi - 1e-6)
            t2 = cp.clip(new_phys[:, 5] + d[3], 1e-6, math.pi - 1e-6)
            new = old.copy()
            new[:, 2] = cp.log(a1) - cp.log(.99 - a1)
            new[:, 3] = cp.log(a2) - cp.log(.99 - a2)
            new[:, 4] = cp.log(t1) - cp.log(math.pi - t1)
            new[:, 5] = cp.log(t2) - cp.log(math.pi - t2)
            result = self.transport.evaluate(new)
            dll = cp.where(result['valid'], result['log_likelihood'], -cp.inf) - self.ll[0]
            dlp = cp.where(result['valid'], result['log_prior'], -cp.inf) - self.lp[0]
            log_ratio = cp.sum(dll) + cp.sum(dlp)
            if not hasattr(self, '_ens2_acc'):
                self._ens2_acc = [0, 0]
            self._ens2_acc[1] += 1
            if bool(cp.log(self.rng.random_sample(1))[0] < log_ratio):
                self._ens2_acc[0] += 1
                self.x[0] = new
                for field, key2 in FIELDS:
                    arr = getattr(self, field)
                    arr[0] = result[key2].reshape(arr[0].shape)
            if self._ens2_acc[1] % 200 == 0:
                print('ens2 acceptance %.3f (%d/%d)' % (self._ens2_acc[0]/self._ens2_acc[1], self._ens2_acc[0], self._ens2_acc[1]), flush=True)

        def _ens_shift(self, label):
            """Collective translation of the cold ensemble's spin block (targets the shared slow mode)."""
            cp = self.cp
            sd = float(os.environ.get('GWPT_ENS_SHIFT', '0.1'))
            key = f'{self.seed}:{self.iteration}:{label}:ensshift'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            delta = sd * self.rng.standard_normal(4)
            old = self.x[0]
            new = old.copy()
            new[:, 2:6] = new[:, 2:6] + delta
            new = self.model.normalize_positions_device(new[None, ...])[0]
            result = self.transport.evaluate(new)
            dll = cp.where(result['valid'], result['log_likelihood'], -cp.inf) - self.ll[0]
            dlp = cp.where(result['valid'], result['log_prior'], -cp.inf) - self.lp[0]
            log_ratio = cp.sum(dll) + cp.sum(dlp)
            u = cp.log(self.rng.random_sample(1))[0]
            if not bool(u < log_ratio):
                return
            self.x[0] = new
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                arr[0] = result[key2].reshape(arr[0].shape)

        def _rw_de(self, label, indices):
            """Replace DE moves with independent Gaussian random-walk moves (removes ensemble coupling)."""
            cp = self.cp
            cols = tuple(int(c) for c in indices)
            sd = cp.asarray(self.x.reshape(-1, self.x.shape[-1]).std(axis=0), dtype=cp.float64)
            scale = cp.maximum(0.3 * sd[list(cols)], 1e-6)
            key = f'{self.seed}:{self.iteration}:{label}:rwde'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            old = self.x.copy()
            noise = self.rng.standard_normal(old.shape[:-1] + (len(cols),)) * scale
            new = old.copy()
            for k, c in enumerate(cols):
                new[..., c] = old[..., c] + noise[..., k]
            new = self.model.normalize_positions_device(new)
            result = self.transport.evaluate(new.reshape(-1, new.shape[-1]))
            shape = old.shape[:2]
            ll = result['log_likelihood'].reshape(shape)
            lp = result['log_prior'].reshape(shape)
            ratio = self.beta[:, None] * (ll - self.ll) + (lp - self.lp)
            take = result['valid'].reshape(shape) & (cp.log(self.rng.random_sample(shape)) < ratio)
            self.x = cp.where(take[..., None], new, old)
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                mask = take[(...,) + (None,) * (arr.ndim - 2)]
                arr[...] = cp.where(mask, result[key2].reshape(arr.shape), arr)

        def _slice_spin(self, label, width=1.5, max_steps=8, max_shrink=30):
            """Exact univariate slice sampling on one spin coordinate per call (cold only)."""
            cp = self.cp
            if not hasattr(self, 'slice_counter'):
                self.slice_counter = 0
            coord = (2, 3, 4, 5)[self.slice_counter % 4]
            self.slice_counter += 1
            key = f'{self.seed}:{self.iteration}:{label}:slice'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            old = self.x[0]
            n = old.shape[0]

            def logdensity(xcol):
                cand = old.copy()
                cand[:, coord] = xcol
                res = self.transport.evaluate(cand)
                lp = cp.where(res['valid'], res['log_prior'], -cp.inf)
                ll = cp.where(res['valid'], res['log_likelihood'], -cp.inf)
                return ll + lp, res, cand

            f0 = self.ll[0] + self.lp[0]
            logy = f0 + cp.log(self.rng.random_sample(n))
            xc = old[:, coord]
            u = self.rng.random_sample(n)
            left = xc - width * u
            right = left + width
            fL, _, _ = logdensity(left)
            fR, _, _ = logdensity(right)
            for _ in range(max_steps):
                extL = fL > logy
                extR = fR > logy
                if not (bool(cp.any(extL)) or bool(cp.any(extR))):
                    break
                if bool(cp.any(extL)):
                    left = cp.where(extL, left - width, left)
                    fL, _, _ = logdensity(left)
                if bool(cp.any(extR)):
                    right = cp.where(extR, right + width, right)
                    fR, _, _ = logdensity(right)
            accept = cp.zeros(n, dtype=cp.bool_)
            newcol = xc.copy()
            for _ in range(max_shrink):
                if bool(cp.all(accept)):
                    break
                draw = left + (right - left) * self.rng.random_sample(n)
                fD, _, _ = logdensity(draw)
                ok = (fD > logy) & ~accept
                newcol = cp.where(ok, draw, newcol)
                accept = accept | ok
                still = ~accept
                right = cp.where(still & (draw < xc), draw, right)
                left = cp.where(still & (draw >= xc), draw, left)
            new = old.copy()
            new[:, coord] = newcol
            result = self.transport.evaluate(new)
            acc = accept & result['valid']
            self.x[0] = cp.where(acc[:, None], new, old)
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                sub = arr[0]
                mask = acc[(...,) + (None,) * (sub.ndim - 1)]
                arr[0] = cp.where(mask, result[key2].reshape(sub.shape), sub)

        def _joint_prior_cold(self, label):
            """Joint independence MH draw of (a1,a2,tilt1,tilt2) from the exact prior, cold only."""
            cp = self.cp
            key = f'{self.seed}:{self.iteration}:{label}:jointprior'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            old = self.x[0]
            n = old.shape[0]
            new = old.copy()
            u = self.rng.random_sample((n, 4))
            for k in range(2):
                draw = 0.99 * u[:, k]
                new[:, 2 + k] = cp.log(draw) - cp.log(0.99 - draw)
            for k in range(2):
                cos_draw = 1.0 - 2.0 * u[:, 2 + k]
                draw = cp.arccos(cos_draw)
                new[:, 4 + k] = cp.log(draw) - cp.log(math.pi - draw)
            result = self.transport.evaluate(new)
            log_ratio = result['log_likelihood'] - self.ll[0]
            take = result['valid'] & (cp.log(self.rng.random_sample(n)) < log_ratio)
            self.x[0] = cp.where(take[:, None], new, old)
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                sub = arr[0]
                mask = take[(...,) + (None,) * (sub.ndim - 1)]
                arr[0] = cp.where(mask, result[key2].reshape(sub.shape), sub)

        def _move_spin_cold(self, label, mode, spin=None):
            cp = self.cp
            key = f'{self.seed}:{self.iteration}:{label}:coldspin'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            old = self.x[0]
            p = self.physical[0]
            if mode == 'directed':
                jump = directed_scale * self.rng.standard_normal(old.shape[0])
                new, correction, supported = directed_proposal(old, p, jump, cp, ridge)
            elif mode == 'cauchy':
                random = self.rng.random_sample((old.shape[0], 2))
                new, correction, supported = axial_independence(old, p, random, cp, ridge, directed_proposal)
            else:
                random = self.rng.random_sample((old.shape[0], 2))
                new, correction, supported = radial(old, p, random, spin_indices=(spin,), xp=cp)
            result = self.transport.evaluate(new)
            ratio = (result['log_likelihood'] - self.ll[0]) + (result['log_prior'] - self.lp[0]) + correction
            take = supported & result['valid'] & (cp.log(self.rng.random_sample(old.shape[0])) < ratio)
            self.x[0] = cp.where(take[:, None], new, old)
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                sub = arr[0]
                mask = take[(...,) + (None,) * (sub.ndim - 1)]
                arr[0] = cp.where(mask, result[key2].reshape(sub.shape), sub)

        def _move_prior_spin_cold(self, label, force=None):
            cp = self.cp
            if force is None:
                count = getattr(self, 'rotation_counter', 0)
                choice = count % 4
                self.rotation_counter = count + 1
            else:
                choice = int(force)
            key = f'{self.seed}:{self.iteration}:{label}:coldprior'.encode()
            self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
            old = self.x[0]
            new = old.copy()
            u = self.rng.random_sample(old.shape[:1])
            if choice in (0, 1):
                draw = 0.99 * u
                new[:, 2 + choice] = cp.log(draw) - cp.log(0.99 - draw)
            else:
                cos_draw = 1.0 - 2.0 * u
                draw = cp.arccos(cos_draw)
                new[:, 4 + (choice - 2)] = cp.log(draw) - cp.log(math.pi - draw)
            result = self.transport.evaluate(new)
            log_ratio = result['log_likelihood'] - self.ll[0]
            take = result['valid'] & (cp.log(self.rng.random_sample(old.shape[0])) < log_ratio)
            self.x[0] = cp.where(take[:, None], new, old)
            for field, key2 in FIELDS:
                arr = getattr(self, field)
                sub = arr[0]
                mask = take[(...,) + (None,) * (sub.ndim - 1)]
                arr[0] = cp.where(mask, result[key2].reshape(sub.shape), sub)

        def move_spin(self, label, mode, spin=None, cold_only=False):
            cp = self.cp
            if cold_only:
                return self._move_spin_cold(label, mode, spin)
            proposals, corrections, supports, uniforms = [], [], [], []
            for side in (0, 1):
                key = f'{self.seed}:{self.iteration}:{label}:{side}'.encode()
                self.rng.seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
                shape = (self.groups, self.half)
                section = slice(side * self.half, (side + 1) * self.half)
                x = self.x[:, section]
                p = self.physical[:, section]
                if mode == 'directed':
                    jump = directed_scale * self.rng.standard_normal(shape)
                    new, correction, supported = directed_proposal(x, p, jump, cp, ridge)
                else:
                    random = self.rng.random_sample((*shape, 2))
                    if mode == 'cauchy':
                        new, correction, supported = axial_independence(
                            x.reshape(-1, x.shape[-1]), p.reshape(-1, p.shape[-1]),
                            random.reshape(-1, 2), cp, ridge, directed_proposal)
                    else:
                        new, correction, supported = radial(x, p, random, spin_indices=(spin,), xp=cp)
                proposals.append(new.reshape(x.shape))
                corrections.append(correction.reshape(shape))
                supports.append(supported.reshape(shape))
                uniforms.append(self.rng.random_sample(shape))
            new = cp.concatenate(proposals, axis=1)
            correction = cp.concatenate(corrections, axis=1)
            supported = cp.concatenate(supports, axis=1)
            uniform = cp.concatenate(uniforms, axis=1)
            result = self.transport.evaluate(new.reshape(-1, new.shape[-1]))
            shape = (self.groups, self.walkers)
            log_likelihood = result['log_likelihood'].reshape(shape)
            log_prior = result['log_prior'].reshape(shape)
            log_ratio = self.beta[:, None] * (log_likelihood - self.ll) + (log_prior - self.lp) + correction
            take = supported & result['valid'].reshape(shape) & (cp.log(uniform) < log_ratio)
            self.x = cp.where(take[..., None], new, self.x)
            for field, key in FIELDS:
                old = getattr(self, field)
                mask = take[(...,) + (None,) * (old.ndim - 2)]
                setattr(self, field, cp.where(mask, result[key].reshape(old.shape), old))

    model._catalog_sampler_class = SpinSampler
    return mode
