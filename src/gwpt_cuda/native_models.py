"""Adapters that expose native CUDA waveform classes through the
``EventPosterior.waveform`` interface: ``evaluate_device(raw[11]) ->
(waveforms[N,2,nfreq], status[N])``.

The 11 raw waveform coordinates produced by the vendored
``event_coordinates`` CUDA kernel are:

    [0] mass1 [Msun], [1] mass2 [Msun],
    [2:5] S1x,S1y,S1z, [5:8] S2x,S2y,S2z (source frame, z along orbital L at
    the 20 Hz reference; the same frame LAL's precessing public interface
    expects),
    [8] luminosity distance [Mpc], [9] inclination (L-N angle) [rad],
    [10] orbital/coalescence phase [rad].

Classes wired here (all already validated against LALSuite inside the
event-source package):

* ``IMRPhenomXHM``  -> ``XHMNative`` (7 parameters).
* ``IMRPhenomPv2``  -> ``PhenomPv2Native`` (10 source parameters; the complete
  strict-FP64 workspace including LAL's peak-time/phase origin).
* ``TaylorF2``      -> ``TaylorF2Native`` (10 parameters; frozen W08 BNS
  domain: component masses 1-3 Msun, |chi_z| <= 0.05, lambdas 0-5000).

``IMRPhenomXPHM`` keeps the vendored XPHMST default kernel.
"""
from __future__ import annotations

import os

import numpy as np

# 1 Mpc in metres (matches lal.PC_SI * 1e6 used by the LAL reference recipe).
MPC_SI = 3.0856775814913673e22


class _TunedKernel:
    """Launch-geometry proxy for a CuPy ``RawKernel``.

    Keeps the kernel's total thread count identical and only changes the
    threads-per-block partitioning (the kernels are per-lane independent, so
    the result stays bit-identical; the scan verified ``max|delta| == 0``).
    """

    def __init__(self, kernel, threads):
        self._kernel = kernel
        self._threads = int(threads)
        self.name = kernel.name

    def __call__(self, grid=None, block=None, args=None, *extra, **kwargs):
        if grid is None or block is None:
            return self._kernel(grid, block, args, *extra, **kwargs)
        old_grid = tuple(grid) if isinstance(grid, tuple) else (grid,)
        old_block = tuple(block) if isinstance(block, tuple) else (block,)
        if len(old_grid) != 1:
            return self._kernel(grid, block, args, *extra, **kwargs)
        total = old_grid[0] * old_block[0]
        threads = max(1, min(self._threads, total))
        return self._kernel(
            ((total + threads - 1) // threads,), (threads,), args, *extra, **kwargs
        )


# Launch geometry measured on RTX 4070 SUPER (2026-11-25): the Pv2
# state-parallel kernels and the fused twist-up kernel are fastest with 32 and
# 64 threads per block respectively (4.45 -> 4.24 ms per 256-state prepare,
# 1.05x, bit-identical output).  TaylorF2's two kernels already saturate the
# SMs with their default 128-thread blocks: an apparent 1.08x scan gain was GPU
# clock ramp and disappeared under interleaved A/B (1.566 vs 1.565 ms), so its
# default geometry is kept.
PV2_STATE_BLOCK = 32
PV2_TWIST_UP_BLOCK = 64


def _apply_pv2_launch_tuning(workspace) -> bool:
    if os.environ.get("GWPT_NATIVE_LAUNCH_TUNING", "1") == "0":
        return False
    try:
        targets = (
            (workspace.mapper, "kernel"),
            (workspace.euler, "coefficient_kernel"),
            (workspace.euler, "angle_kernel"),
            (workspace.aligned.ringdown, "kernel"),
            (workspace.aligned.ringdown, "qnm_spline_kernel"),
            (workspace.convention, "kernel"),
            (workspace.peak_time, "kernel"),
        )
        for owner, attribute in targets:
            kernel = getattr(owner, attribute)
            setattr(owner, attribute, _TunedKernel(kernel, PV2_STATE_BLOCK))
        workspace.kernel = _TunedKernel(workspace.kernel, PV2_TWIST_UP_BLOCK)
        return True
    except Exception:  # event-source layout changed: keep the default geometry
        return False



class XHMNative:
    """Aligned-spin + higher-mode IMRPhenomXHM (native CUDA kernel).

    Maps the 11 raw waveform coordinates produced by ``EventPosterior`` to the
    kernel's 7 parameters: (mass1, mass2, chi1z, chi2z, distance, inclination,
    coa_phase).
    """

    parameter_names = ("mass1", "mass2", "chi1z", "chi2z", "distance",
                       "inclination", "coa_phase")

    def __init__(self, frequency, reference_frequency):
        import cupy as _cp
        from ._backend.gwpe_cuda.phenomxhm_cuda import PhenomXHMCuda
        # The XHM class tries to set a 64 MB malloc heap; if the event factory
        # already configured a larger heap, CUDA rejects lowering it.  Keep the
        # existing limit and tolerate the error.
        _orig = _cp.cuda.runtime.deviceSetLimit
        def _safe(kind, value):
            try:
                _orig(kind, value)
            except Exception:
                pass
        _cp.cuda.runtime.deviceSetLimit = _safe
        try:
            self._w = PhenomXHMCuda(frequency, reference_frequency)
        finally:
            _cp.cuda.runtime.deviceSetLimit = _orig

    # Tuned launch layout (measured 2026-11-25): default pb=32/eb=128 was
    # 9.59 ms for 256 states; pb=8/eb=128 is 5.71 ms (1.68x).  On 256 states a
    # 32-thread block gives only 8 blocks -> 8 SMs; 8-thread blocks spread over
    # all SMs.
    prepare_block = 8
    eval_block = 128

    def evaluate_device(self, raw):
        cp = self._w.cp
        p = cp.stack([raw[:, 0], raw[:, 1], raw[:, 4], raw[:, 7],
                      raw[:, 8], raw[:, 9], raw[:, 10]], axis=1)
        w = self._w
        count, freqs = p.shape[0], w.frequency.size
        if w.storage is None or w.output.shape[0] != count:
            w.storage = cp.empty(count * w.state_bytes, dtype=cp.uint8)
            w.output = cp.empty((count, 2, freqs), dtype=cp.complex128)
            w.flags = cp.zeros(count, dtype=cp.int32)
        w.flags.fill(0)
        import numpy as np
        pb, eb = self.prepare_block, self.eval_block
        w.prepare_kernel(((count + pb - 1) // pb,), (pb,),
                         (p, w.storage, np.int32(count), np.float64(w.fmin),
                          np.float64(w.fmax), np.float64(w.reference_frequency), w.flags))
        w.evaluate_kernel(((count * freqs + eb - 1) // eb,), (eb,),
                          (w.storage, w.frequency, w.output, np.int32(count),
                           np.int32(freqs), w.flags))
        return w.output, w.flags

    def close(self):
        try:
            self._w.storage = self._w.output = self._w.flags = None
        except Exception:
            pass

class PhenomPv2Native:
    """Complete strict-FP64 IMRPhenomPv2 native CUDA polarizations.

    ``PhenomPv2FullWorkspace.evaluate_device(source_parameters[10],
    distance_m)`` returns ``(h_plus, h_cross, status)`` where the 10 source
    parameters are ordered as ``PHENOMPV2_SOURCE_PARAMETER_ORDER``::

        mass1, mass2, s1x, s1y, s1z, s2x, s2y, s2z, coa_phase, inclination

    which is exactly raw[0:2], raw[2:8], raw[10], raw[9].  ``distance_m`` is
    a device vector in metres (raw[8] is in Mpc).

    A device-tuned launch geometry is applied to the workspace kernels
    (32-thread state-parallel kernels, 64-thread fused twist-up kernel;
    1.05x on the 256-state prepare, bit-identical output).
    """

    parameter_names = ("mass1", "mass2", "spin1x", "spin1y", "spin1z",
                       "spin2x", "spin2y", "spin2z", "coa_phase", "inclination")

    def __init__(self, frequency, reference_frequency):
        import cupy as cp
        from ._backend.gwpe_cuda.phenompv2_cuda import PhenomPv2FullWorkspace
        self.cp = cp
        freq = frequency.get() if hasattr(frequency, "get") else np.asarray(frequency)
        freq = np.ascontiguousarray(freq, dtype=np.float64)
        self._w = PhenomPv2FullWorkspace(
            cp,
            cp.asarray(freq),
            reference_frequency_hz=float(reference_frequency),
        )
        self.frequency_host = freq
        self.reference_frequency = float(reference_frequency)
        self._lal_setup = None
        # device-tuned launch geometry (see constants above); falls back to
        # the event-source defaults if the component layout is not recognised.
        self.launch_tuning_applied = _apply_pv2_launch_tuning(self._w)

    def evaluate_device(self, raw):
        cp = self.cp
        source = cp.stack(
            [raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4],
             raw[:, 5], raw[:, 6], raw[:, 7], raw[:, 10], raw[:, 9]],
            axis=1,
        )
        distance_m = raw[:, 8] * MPC_SI
        plus, cross, status = self._w.evaluate_device(source, distance_m)
        # stack() copies out of the workspace's reusable polarization buffer.
        wave = cp.stack((plus, cross), axis=1)
        if getattr(self, "allow_host_fallback", True) and bool(cp.any(status)):
            from ._backend.gwpe_cuda.waveforms import WaveformStatusCode
            from .hybrid_common import _lal_setup, cpu_waveform_single
            failed = cp.asnumpy(cp.flatnonzero(status == int(WaveformStatusCode.OUTSIDE_DOMAIN)))
            status = status.copy()
            for idx, row in zip(failed, cp.asnumpy(raw[failed])):
                masses = row[:2]
                if (not np.isfinite(row).all() or min(masses) <= 0 or max(masses) <= 18 * min(masses)
                        or row[8] <= 0 or not 0 <= row[9] <= np.pi
                        or np.linalg.norm(row[2:5]) > 1 or np.linalg.norm(row[5:8]) > 1):
                    continue
                if self._lal_setup is None:
                    self._lal_setup = _lal_setup(self.frequency_host, "IMRPhenomPv2")
                result = cpu_waveform_single(row, self._lal_setup, "IMRPhenomPv2",
                                             reference_frequency=self.reference_frequency)
                if np.isfinite(result).all():
                    wave[idx] = cp.asarray(result)
                    status[idx] = int(WaveformStatusCode.OK)
        return wave, status

    def close(self):
        try:
            self._w.close()
        except Exception:
            pass


class TaylorF2Native:
    """Frozen W08 strict-FP64 TaylorF2 native CUDA polarizations.

    ``TaylorF2WaveformWorkspace.evaluate_device(parameters[10])`` returns
    ``(h_plus, h_cross, status, canonical)`` with ``parameter_order``::

        mass1, mass2, chi1z, chi2z, lambda1, lambda2, distance,
        coa_phase, inclination, delta_tc

    The event's raw coordinates carry no tidal deformability (lambda1=lambda2=0)
    and no time offset (delta_tc=0); the aligned spins are raw[4], raw[7],
    exactly the Cartesian z components emitted by the event coordinate kernel.
    Distance is in Mpc and the reference frequency is LAL's 20 Hz.

    Note: the event-source TaylorF2 workspace is the frozen W08 *BNS* model
    (component masses 1-3 Msun, |chi_z| <= 0.05).  It classifies any other
    input as OUTSIDE_DOMAIN by design; the adapter passes that status through
    unchanged rather than silently extrapolating the model.
    """

    parameter_names = ("mass1", "mass2", "chi1z", "chi2z", "lambda1",
                       "lambda2", "distance", "coa_phase", "inclination",
                       "delta_tc")

    def __init__(self, frequency, reference_frequency):
        import cupy as cp
        from ._backend.gwpe_cuda.taylorf2_cuda import TaylorF2WaveformWorkspace
        self.cp = cp
        freq = frequency.get() if hasattr(frequency, "get") else np.asarray(frequency)
        freq = np.ascontiguousarray(freq, dtype=np.float64)
        self._w = TaylorF2WaveformWorkspace(
            freq, reference_frequency_hz=float(reference_frequency)
        )

    def evaluate_device(self, raw):
        cp = self.cp
        states = int(raw.shape[0])
        params = cp.empty((states, 10), dtype=cp.float64)
        params[:, 0] = raw[:, 0]
        params[:, 1] = raw[:, 1]
        params[:, 2] = raw[:, 4]
        params[:, 3] = raw[:, 7]
        params[:, 4] = 0.0          # lambda1 (no tidal information in raw coords)
        params[:, 5] = 0.0          # lambda2
        params[:, 6] = raw[:, 8]    # distance [Mpc]
        params[:, 7] = raw[:, 10]   # coa_phase
        params[:, 8] = raw[:, 9]    # inclination
        params[:, 9] = 0.0          # delta_tc (coalescence time offset)
        plus, cross, status, _canonical = self._w.evaluate_device(params)
        return cp.stack((plus, cross), axis=1), status

    def close(self):
        try:
            self._w.close()
        except Exception:
            pass


class XASNative:
    """Aligned-spin, 22-mode IMRPhenomXAS (native FP64 CUDA kernel).

    Same 7-parameter interface as :class:`XHMNative`; transverse spins are
    ignored exactly as in the event's aligned-model LAL reference.
    """

    parameter_names = ("mass1", "mass2", "chi1z", "chi2z", "distance",
                       "inclination", "coa_phase")

    def __init__(self, frequency, reference_frequency):
        import cupy as _cp
        from ._backend.gwpe_cuda.phenomxas_native import PhenomXASCuda
        _orig = _cp.cuda.runtime.deviceSetLimit
        def _safe(kind, value):
            try:
                _orig(kind, value)
            except Exception:
                pass
        _cp.cuda.runtime.deviceSetLimit = _safe
        try:
            self._w = PhenomXASCuda(frequency, reference_frequency)
        finally:
            _cp.cuda.runtime.deviceSetLimit = _orig

    def evaluate_device(self, raw):
        cp = self._w.cp
        p = cp.stack([raw[:, 0], raw[:, 1], raw[:, 4], raw[:, 7],
                      raw[:, 8], raw[:, 9], raw[:, 10]], axis=1)
        return self._w.evaluate_device(p)

    def close(self):
        try:
            self._w.storage = self._w.output = self._w.flags = None
        except Exception:
            pass


class XPNative:
    """Precessing-spin, 22-mode IMRPhenomXP (native FP64 CUDA kernel).

    Full Cartesian-spin PhenomX model: LAL's MSA Euler angles
    (``PhenomXPrecVersion = 223``, the ``IMRPhenomXP`` default) evaluated by the
    device-side LAL precession port, the native NNLO fallback (102) whenever the
    MSA system fails to initialise, and then the 22-mode twist-up plus the
    ``2*zeta`` polarization rotation of LAL's ``IMRPhenomXPGenerateFD``.
    Consumes all 11 raw coordinates directly (masses, six source-frame spin
    components, distance, inclination, phase).
    """

    parameter_names = ("mass1", "mass2", "spin1x", "spin1y", "spin1z",
                       "spin2x", "spin2y", "spin2z", "distance",
                       "inclination", "coa_phase")

    def __init__(self, frequency, reference_frequency):
        from ._backend.gwpe_cuda.phenomxpx_native import PhenomXPxCuda
        self._w = PhenomXPxCuda(frequency, reference_frequency)

    def evaluate_device(self, raw):
        return self._w.evaluate_device(raw)

    def close(self):
        try:
            self._w.close()
        except Exception:
            pass


class HMNative:
    """Aligned-spin IMRPhenomHM with higher modes (native FP64 CUDA).

    Uses the package's fast native path
    (``_backend/gwpe_cuda/phenomhm_fast.py``): the reviewed bbhx 1.2.3
    PhenomD/PhenomHM device math (vendored source, NVRTC-compiled) launched with
    tuned geometry, the LAL 1003-point natural PhenomD QNM spline, the LAL
    reference-frequency/time-origin (C2MRD) convention and a fused FP64
    polarization-synthesis kernel.  This reproduces the event snapshot's
    accepted W02 backend numerically (relative L2 ~1e-12 vs LAL) without its
    fixed 256-thread/one-block-per-state launch cost.

    ``evaluate_device(raw)`` maps the 11 raw waveform coordinates to the 7
    aligned parameters (mass1, mass2, chi1z, chi2z, distance[Mpc], inclination,
    coa_phase) = raw[0], raw[1], raw[4], raw[7], raw[8], raw[9], raw[10] and
    returns ``(wave[N,2,nfreq] complex128, status[N] int32)``.

    The gate-free evaluation covers the whole event prior (mass ratio up to 20
    while the model is calibrated to 18); it stays finite and LAL-equivalent at
    the q=20, chirp-mass and spin edges (checked relative L2 <= 4.9e-13).
    """

    parameter_names = ("mass1", "mass2", "chi1z", "chi2z", "distance",
                       "inclination", "coa_phase")

    def __init__(self, frequency, reference_frequency):
        import numpy as _np
        from ._backend.gwpe_cuda.phenomhm_fast import FastPhenomHM
        self.cp = __import__("cupy")
        self._fast = None
        self._fallback = None
        try:
            self._fast = FastPhenomHM(frequency, reference_frequency)
        except Exception as exc:  # NVRTC unavailable: keep the accepted W02 path
            from ._backend.gwpe_cuda.waveforms import W02PhenomHMNativeCudaBackend
            freq = (frequency.get() if hasattr(frequency, "get")
                    else _np.asarray(frequency))
            backend = W02PhenomHMNativeCudaBackend()
            backend.prepare(
                {"model": "IMRPhenomHM",
                 "modes": [[2, 2], [2, 1], [3, 3], [3, 2], [4, 4], [4, 3]],
                 "precision": "fp64",
                 "reference_frequency_hz": float(reference_frequency),
                 "parameter_names": list(backend._REQUIRED_PARAMETERS)},
                {"frequency_hz": _np.ascontiguousarray(freq, dtype=_np.float64)})
            self._fallback = backend
            self.fallback_reason = "%s: %s" % (type(exc).__name__, str(exc)[:200])

    def evaluate_device(self, raw):
        if self._fast is not None:
            return self._fast.evaluate_device(raw)
        cp = self.cp
        backend = self._fallback
        count = int(raw.shape[0])
        index = {name: i for i, name in enumerate(backend.parameter_names)}
        matrix = cp.zeros((count, len(index)), dtype=cp.float64)
        matrix[:, index["mass1"]] = raw[:, 0]
        matrix[:, index["mass2"]] = raw[:, 1]
        matrix[:, index["chi1z"]] = raw[:, 4]
        matrix[:, index["chi2z"]] = raw[:, 7]
        matrix[:, index["distance"]] = raw[:, 8]
        matrix[:, index["coa_phase"]] = raw[:, 10]
        matrix[:, index["inclination"]] = raw[:, 9]
        working = backend._canonicalize(matrix)
        plus, cross = backend._evaluate_valid_polarizations(working)
        wave = cp.empty((count, 2, int(plus.shape[1])), dtype=cp.complex128)
        wave[:, 0, :] = plus
        wave[:, 1, :] = cross
        return wave, cp.zeros(count, dtype=cp.int32)

    def close(self):
        for worker in (self._fast, self._fallback):
            try:
                worker.close()
            except Exception:
                pass

class PhenomDNative:
    """Aligned-spin, 22-mode IMRPhenomD (native FP64 CUDA).

    Uses the event snapshot's accepted ``W01PhenomDNativeCudaBackend`` for the
    BBHx-1.2.3 FP64 CUDA amplitude/phase carrier, the LAL-IMMRPhenomD
    ``C2MRD`` connection correction and the fused polarization postprocess.
    The public ``evaluate_device`` of that backend substitutes a safe row for
    states outside its documented domain (q <= 18); the event prior allows
    q >= 0.05, so the gate-free internal evaluation is used instead.  This is
    the same kernel path for in-domain states and stays finite at the prior
    edges (verified against LAL IMRPhenomD at q = 0.05).
    """

    parameter_names = ("mass1", "mass2", "chi1z", "chi2z", "distance",
                       "inclination", "coa_phase")

    def __init__(self, frequency, reference_frequency):
        import numpy as _np
        import cupy as _cp
        from ._backend.gwpe_cuda.waveforms import W01PhenomDNativeCudaBackend

        freq_host = (_cp.asnumpy(frequency)
                     if isinstance(frequency, _cp.ndarray)
                     else _np.asarray(frequency, dtype=_np.float64))
        self._b = W01PhenomDNativeCudaBackend()
        self._b.prepare(
            {"model": "IMRPhenomD", "modes": ((2, 2),), "precision": "fp64",
             "reference_frequency_hz": float(reference_frequency)},
            {"frequency_hz": _np.ascontiguousarray(freq_host, dtype=_np.float64)},
        )
        self._index = {name: i for i, name in enumerate(self._b.parameter_names)}
        self.cp = self._b.cp
        bins = int(self._b.frequency_host.size)
        if int(self._b.waveform_frequency_host.size) - bins != 0:
            # Only happens when the reference frequency is not on the grid;
            # the event grids contain the reference frequency exactly.
            raise ValueError("PhenomD native requires the reference frequency on the grid")

    def evaluate_device(self, raw):
        cp = self.cp
        count = int(raw.shape[0])
        matrix = cp.zeros((count, len(self._index)), dtype=cp.float64)
        chi1 = raw[:, 4]
        chi2 = raw[:, 7]
        matrix[:, self._index["mass1"]] = raw[:, 0]
        matrix[:, self._index["mass2"]] = raw[:, 1]
        # BBHx consumes (spin magnitude, cos(tilt)); the event coordinate is
        # chi_z = a * cos(tilt), so (|chi_z|, sign(chi_z)) reproduces it.
        matrix[:, self._index["spin1"]] = cp.abs(chi1)
        matrix[:, self._index["spin2"]] = cp.abs(chi2)
        matrix[:, self._index["costilt1"]] = cp.sign(chi1)
        matrix[:, self._index["costilt2"]] = cp.sign(chi2)
        matrix[:, self._index["distance"]] = raw[:, 8]
        matrix[:, self._index["coa_phase"]] = raw[:, 10]
        matrix[:, self._index["inclination"]] = raw[:, 9]
        plus, cross = self._b._evaluate_valid(self._b._canonicalize(matrix))
        wave = cp.stack([plus, cross], axis=1)
        return wave, cp.zeros(count, dtype=cp.int32)

    def close(self):
        try:
            self._b.close()
        except Exception:
            pass


NATIVE_MODELS = {
    "IMRPhenomXPHM": None,           # already the EventPosterior default (XPHMST)
    "IMRPhenomXHM": XHMNative,       # wired here
    "IMRPhenomPv2": PhenomPv2Native,  # wired here
    "TaylorF2": TaylorF2Native,      # wired here
    "IMRPhenomXAS": XASNative,        # step 4
    "IMRPhenomD": PhenomDNative,      # step 4
    "IMRPhenomXP": XPNative,          # step 6
    "IMRPhenomHM": HMNative,          # step 7
}


def make_native(name, frequency, reference_frequency):
    factory = NATIVE_MODELS.get(name)
    if factory is None:
        raise KeyError(f"no native CUDA adapter for {name!r}")
    return factory(frequency, reference_frequency)
