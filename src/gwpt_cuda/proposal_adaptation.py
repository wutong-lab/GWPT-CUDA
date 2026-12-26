"""Learn per-temperature proposal covariances during discarded warmup."""

from collections import deque
from dataclasses import dataclass
import hashlib

import numpy as np


def proposal_cholesky(samples, periods):
    """Fit symmetric Gaussian increments without correlating diffuse angles."""
    samples = np.asarray(samples, dtype=np.float64).copy()
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError("proposal fitting needs at least two samples")
    if not np.isfinite(samples).all():
        raise ValueError("proposal fitting received nonfinite samples")
    diffuse = []
    for column, period in periods.items():
        if not 0 <= column < samples.shape[1] or period <= 0:
            raise ValueError("invalid periodic proposal coordinate")
        angle = samples[:, column] * (2 * np.pi / period)
        center = np.exp(1j * angle).mean()
        middle = np.angle(center) * period / (2 * np.pi)
        samples[:, column] = (samples[:, column] - middle + period / 2) % period - period / 2
        if abs(center) < 0.5:
            diffuse.append(column)

    covariance = np.atleast_2d(np.cov(samples, rowvar=False))
    variance = np.maximum(np.diag(covariance), 1e-10)
    covariance[diffuse, :] = 0.0
    covariance[:, diffuse] = 0.0
    covariance = 0.9 * covariance + 0.1 * np.diag(variance)
    covariance = (covariance + covariance.T) / 2.0
    covariance += np.eye(covariance.shape[0]) * max(float(variance.max()) * 1e-10, 1e-12)
    return np.linalg.cholesky(covariance)


@dataclass(frozen=True)
class ProposalMetric:
    source_chol: np.ndarray
    ridge_chol: np.ndarray

    def install(self, sampler):
        temperatures = sampler.temperatures
        source_chol = np.asarray(self.source_chol, dtype=np.float64)
        ridge_chol = np.asarray(self.ridge_chol, dtype=np.float64)
        if source_chol.shape != (temperatures, 14, 14) or ridge_chol.shape != (temperatures, 4, 4):
            raise ValueError("proposal metric does not match the temperature layout")
        if not np.isfinite(source_chol).all() or not np.isfinite(ridge_chol).all():
            raise ValueError("nonfinite proposal metric")
        cp = sampler.cp
        # One symmetric Gaussian at each temperature uses the existing MH move.
        sampler.centers = cp.zeros((temperatures, 1, sampler.dim), dtype=cp.float64)
        sampler.bank_chol = cp.asarray(source_chol[:, None])
        sampler.chol = cp.asarray(np.repeat(source_chol[:, None], sampler.walkers, axis=1))
        sampler.aligned_chol = cp.asarray(ridge_chol)
        sampler.metric_hash = hashlib.sha256(source_chol.tobytes() + ridge_chol.tobytes()).hexdigest()
        sampler.proposal_metric = ProposalMetric(source_chol.copy(), ridge_chol.copy())

    def save(self, path):
        from ._backend.generic_model import save_npz

        save_npz(path, source_chol=self.source_chol, ridge_chol=self.ridge_chol)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            source_chol = np.asarray(data["source_chol"], dtype=np.float64)
            ridge_chol = np.asarray(data["ridge_chol"], dtype=np.float64)
        return cls(source_chol, ridge_chol)


def learn_proposals(sampler, sweeps, should_stop, progress):
    """Update the existing moves in windows, then settle with frozen proposals."""
    from gwpe_cuda.aligned_ridge_transport import ridge_coordinates
    from gwpe_cuda.event_inference import PERIODS
    from gwpe_cuda.transport_sampler_candidate import SOURCE

    source_periods = {column: PERIODS[index] for column, index in enumerate(SOURCE) if index in PERIODS}
    source_columns = sampler.cp.asarray(SOURCE)
    source_history = deque(maxlen=64)
    ridge_history = deque(maxlen=64)
    metric = None
    for index in range(1, sweeps + 1):
        if should_stop():
            return None
        sampler.step(True)
        if index % 8 == 0 or index == sweeps:
            source_history.append(sampler.x[..., source_columns].get())
            ridge_history.append(ridge_coordinates(sampler.physical, sampler.cp).get())
        if index % 256 and index != sweeps:
            continue

        source = np.concatenate(tuple(source_history), axis=1)
        ridge = np.concatenate(tuple(ridge_history), axis=1)
        first_fit = metric is None
        metric = ProposalMetric(
            np.stack([proposal_cholesky(points, source_periods) for points in source]),
            np.stack([proposal_cholesky(points, {}) for points in ridge]),
        )
        metric.install(sampler)
        if first_fit:
            sampler.scales["transport_metric"].fill(0.45)
            sampler.scales["aligned_ridge"].fill(0.5)
        progress("LEARNING_PROPOSALS", index)

    for index in range(256):
        if should_stop():
            return None
        sampler.step(False)
    progress("SETTLING_PROPOSALS", 256)
    return metric
