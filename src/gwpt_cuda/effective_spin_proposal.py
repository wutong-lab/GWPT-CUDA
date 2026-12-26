"""Reversible spin-prior updates at fixed mass ratio, chi_eff, and chi_p.

The spin prior is uniform in each magnitude and isotropic in each tilt.
In h=a*cos(tilt), r=a*sin(tilt), its density is proportional to
r/(h*h+r*r). The proposal applies a palindromic sequence R H**n R.
R samples both the dominant-precession branch and the subordinate radius
from their exact conditional prior. H is an independence MH update of
h1 at fixed h1+q*h2 and fixed radii, using the spin prior alone.
Each subkernel is reversible for that prior, hence so is the composition.

The full sampler must still evaluate the candidate with its waveform and
apply beta*delta(log_likelihood) + delta(full_native_prior) + correction.
Only the four spin-coordinate prior factors cancel in the correction.
"""

import numpy as np

SPIN_MAX = .99


def spin_native_log_prior(magnitude, tilt):
    """Spin density in native logit-magnitude/logit-tilt coordinates."""
    return np.sum(
        np.log(magnitude) + np.log(SPIN_MAX - magnitude) - np.log(SPIN_MAX)
        + np.log(tilt) + np.log(np.pi - tilt) - np.log(np.pi)
        + np.log(np.sin(tilt)), axis=-1)


def radial_branch_weights(h, precession, coefficient):
    """Unnormalized branch probabilities at fixed h1, h2, and chi_p."""
    radius_limit = np.sqrt(np.maximum(SPIN_MAX**2 - h*h, 0.))
    dominant = np.column_stack((precession, precession / coefficient))
    subordinate_limit = np.minimum(dominant[:, ::-1], radius_limit[:, ::-1])
    log_h = np.log(np.abs(h[:, ::-1]))
    integral = .5 * (np.logaddexp(2*log_h, 2*np.log(subordinate_limit)) - 2*log_h)
    log_weight = (np.log(dominant) - np.log(h*h + dominant*dominant)
                  + np.log(integral))
    log_weight[:, 1] -= np.log(coefficient)
    allowed = (dominant > 0) & (dominant < radius_limit)
    return np.where(allowed, log_weight, -np.inf), subordinate_limit


def resample_radii(h, precession, coefficient, rng):
    """Gibbs update of (r1, r2) on max(r1, coefficient*r2)=chi_p."""
    weights, limits = radial_branch_weights(h, precession, coefficient)
    probability_first = np.exp(weights[:, 0] - np.logaddexp(weights[:, 0], weights[:, 1]))
    first = rng.random(len(h)) < probability_first
    subordinate = np.where(first, 1, 0)
    row = np.arange(len(h))
    fixed_h = np.abs(h[row, subordinate])
    limit = limits[row, np.where(first, 0, 1)]
    log_low = np.log(fixed_h)
    log_high = np.log(np.hypot(fixed_h, limit))
    magnitude = np.exp(log_low + rng.random(len(h)) * (log_high - log_low))
    radius = np.sqrt(np.maximum((magnitude - fixed_h) * (magnitude + fixed_h), 0.))
    out = np.column_stack((precession, precession / coefficient))
    out[row, subordinate] = radius
    return out


def axial_step(h, radius, q, weighted_sum, rng):
    """Prior-only MH update of aligned spin at fixed effective spin."""
    limit = np.sqrt(np.maximum(SPIN_MAX**2 - radius*radius, 0.))
    low = np.maximum(-limit[:, 0], weighted_sum - q*limit[:, 1])
    high = np.minimum(limit[:, 0], weighted_sum + q*limit[:, 1])
    centers = np.column_stack((np.zeros(len(h)), weighted_sum))
    widths = np.column_stack((radius[:, 0], q*radius[:, 1]))
    start = np.arctan((low[:, None] - centers) / widths)
    span = np.arctan((high[:, None] - centers) / widths) - start
    row = np.arange(len(h))
    component = rng.integers(0, 2, len(h))
    angle = start[row, component] + rng.random(len(h))*span[row, component]
    draw = centers[row, component] + widths[row, component]*np.tan(angle)
    candidate = np.column_stack((draw, (weighted_sum - draw)/q))

    def proposal_density(value):
        unit = (value[:, None] - centers) / widths
        terms = -np.log(widths) - np.log1p(unit*unit) - np.log(span)
        return np.logaddexp(terms[:, 0], terms[:, 1])

    ratio = (np.log(h*h + radius*radius).sum(axis=1)
             - np.log(candidate*candidate + radius*radius).sum(axis=1)
             + proposal_density(h[:, 0]) - proposal_density(draw))
    take = (np.log(rng.random(len(h))) < ratio) & (draw > low) & (draw < high)
    return np.where(take[:, None], candidate, h)


def effective_spin_proposal(native, physical, rng, axial_steps=8):
    """Return one joint spin candidate and its exact native MH correction.

    NumPy handles the small geometry calculations. The caller converts the
    resulting candidate to its compute backend once, before waveform work.
    Other source coordinates, distance transport z, and calibration retain
    their input values.
    """
    original_shape = native.shape
    old = np.asarray(physical).reshape(-1, physical.shape[-1])
    new = np.asarray(native).reshape(-1, native.shape[-1]).copy()
    q = old[:, 1]
    magnitude, tilt = old[:, 2:4], old[:, 4:6]
    h, radius = magnitude*np.cos(tilt), magnitude*np.sin(tilt)
    weighted_sum = h[:, 0] + q*h[:, 1]
    coefficient = q*(4*q+3)/(4+3*q)
    precession = np.maximum(radius[:, 0], coefficient*radius[:, 1])
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        radius = resample_radii(h, precession, coefficient, rng)
        for _ in range(axial_steps):
            h = axial_step(h, radius, q, weighted_sum, rng)
        radius = resample_radii(h, precession, coefficient, rng)
        new_magnitude = np.hypot(h, radius)
        new_tilt = np.arctan2(radius, h)
        new[:, 2:4] = np.log(new_magnitude) - np.log(SPIN_MAX-new_magnitude)
        new[:, 4:6] = np.log(new_tilt) - np.log(np.pi-new_tilt)
        correction = (spin_native_log_prior(magnitude, tilt)
                      - spin_native_log_prior(new_magnitude, new_tilt))
    valid = np.isfinite(new).all(axis=1) & np.isfinite(correction)
    valid &= (new_magnitude > 0).all(axis=1) & (new_magnitude < SPIN_MAX).all(axis=1)
    valid &= (new_tilt > 0).all(axis=1) & (new_tilt < np.pi).all(axis=1)
    # Floating-point boundary failures become self proposals with finite inputs.
    new[~valid] = np.asarray(native).reshape(new.shape)[~valid]
    correction[~valid] = 0.
    return new.reshape(original_shape), correction.reshape(original_shape[:-1]), valid.reshape(original_shape[:-1])
