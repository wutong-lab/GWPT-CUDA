"""Support-aware Fisher probes for the discarded pilot only.

Port of gwtc5_cuda_two_event_20261015_r02_cpu_math/operations/
support_aware_geometry.py. Eight anchors fit within 224 waveform rows.
"""
import time
import numpy as np


def _derivative(transport, x, index, step):
    cp = transport.cp
    trial = np.repeat(x[:, None, :], 2, axis=1)
    rows = np.arange(len(x))
    trial[rows, 0, index] += step
    trial[rows, 1, index] -= step
    signal, result = transport.signal_at_transformed(cp.asarray(trial.reshape(-1, trial.shape[-1])))
    valid = result['valid'].get().reshape(-1, 2).all(axis=1)
    slope = (signal[0::2] - signal[1::2]) / (2*step)
    return slope, valid


def _regularized(fisher, regularizer):
    # (P^-1 + beta F)^-1 in P-whitened coordinates, no matrix inverse.
    if not np.isfinite(fisher).all():
        raise FloatingPointError('nonfinite Fisher matrix')
    L = np.linalg.cholesky(regularizer)
    w = L.T @ fisher @ L
    values, vectors = np.linalg.eigh((w+w.T)/2)
    a = L @ vectors
    cov = (a/(1+np.maximum(values, 0.))) @ a.T
    cov = (cov+cov.T)/2
    cov += np.eye(len(cov))*max(np.diag(cov).max()*1e-13, 1e-16)
    np.linalg.cholesky(cov)
    return cov


def build_metrics(transport, positions, prior_covariances, betas):
    from gwpe_cuda.transport_sampler_candidate import SOURCE
    cp, model = transport.cp, transport.base
    start = time.perf_counter()
    shape = positions.shape[:2]
    anchors = np.asarray(positions).reshape(-1, positions.shape[-1])
    P = np.asarray(prior_covariances).reshape(-1, 14, 14)
    beta = np.broadcast_to(np.asarray(betas)[:, None], shape).ravel()
    if len(P) != len(anchors) or not np.all((beta > 0) & (beta <= 1)):
        raise ValueError('invalid pilot geometry')
    epsilon = 1e-4
    axes = np.asarray(SOURCE)
    retries, fallback, invalid = [0]*4, [], 0
    output = np.empty_like(P)
    for start_row in range(0, len(anchors), 8):
        x = anchors[start_row:start_row+8]
        deriv, valid = _derivative(transport, np.repeat(x, 14, axis=0),
                                   np.tile(axes, len(x)), epsilon)
        invalid += int((~valid).sum())
        for depth in range(4):
            ids = np.flatnonzero(~valid)
            if not len(ids):
                break
            retries[depth] += len(ids)
            new, ok = _derivative(transport, x[ids//14], axes[ids%14], epsilon/4**(depth+1))
            deriv[cp.asarray(ids)] = new
            valid[ids] = ok
            del new
        deriv[cp.asarray(~valid)] = 0.
        jac = deriv.reshape(len(x), 14, model.inverse_psd.shape[0], -1)
        f = (model.factor * cp.einsum('kicf,kjcf,cf->kij', jac.conj(), jac,
                                     model.inverse_psd).real).get()
        del deriv, jac
        for i, complete in enumerate(valid.reshape(-1, 14).all(axis=1)):
            row = start_row+i
            if complete:
                output[row] = _regularized(beta[row]*f[i], P[row])
            else:
                fallback.append(row)
                output[row] = P[row]
    return output.reshape(*shape, 14, 14), dict(
        seconds=time.perf_counter()-start, anchors=len(anchors), initial_invalid_pairs=invalid,
        nominal_step=epsilon, retry_pairs=retries, fallback_anchors=fallback,
        requested_wave_rows=28*len(anchors)+2*sum(retries))
