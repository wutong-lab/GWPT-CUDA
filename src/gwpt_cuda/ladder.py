"""Pure temperature-ladder helpers used by the adaptive PT runner."""
from __future__ import annotations
import numpy as np


def choose_insert_edges(rates, threshold=0.05, capacity=2, reserve_hot=True):
    """Return edge indices to split.

    A hot edge (the last one) gets the first slot whenever its swap rate is
    below threshold; remaining slots go to the lowest-rate edges.
    """
    rates = np.asarray(rates, dtype=float)
    if capacity <= 0 or rates.size == 0:
        return []
    chosen = []
    if reserve_hot and rates[-1] < threshold:
        chosen.append(int(rates.size - 1))
    for i in np.argsort(rates):
        i = int(i)
        if len(chosen) >= capacity:
            break
        if i not in chosen and rates[i] < threshold:
            chosen.append(i)
    return chosen


def insert_midpoints(betas, indices):
    """Insert geometric midpoints at ``indices`` and return descending betas."""
    betas = np.asarray(betas, dtype=float)
    mids = [float(np.sqrt(betas[i] * betas[i + 1])) for i in indices]
    if not mids:
        return betas.copy(), []
    return np.sort(np.r_[betas, mids])[::-1], mids
