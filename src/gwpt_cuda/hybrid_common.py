"""Shared CPU-waveform machinery for the CPU-prepare / GPU-likelihood hybrid probes.

CPU waveform = lalsimulation IMRPhenomXPHM with the exact recipe that was
validated against the event's CUDA waveform to ~2e-7 relative L2:
  SimInspiralChooseFDWaveformSequence(phiRef=p[10], m1=p[0]*MSUN, m2=p[1]*MSUN,
      *p[2:8], f_ref=20, distance=p[8]*1e6*PC, inclination=p[9], dict,
      IMRPhenomXPHM, frequency sequence 20..448 Hz, df=0.125 (3425 bins))
with dict options PhenomXPrecVersion=320, PhenomXPFinalSpinMod=2,
PhenomXHMReleaseVersion=122022, PhenomXHMThresholdMband=0 and
PhenomXPHMThresholdMband=0.

A ProcessPoolExecutor is created ONCE. Results are written by the workers
directly into a multiprocessing.shared_memory buffer, so no 28 MB pickle ever
crosses a pipe.  The pool is created with the *fork* start method and the shm
ndarray is placed in a module global BEFORE the pool is created, so the
workers inherit the mapping from the parent (no per-child attach bookkeeping).
This also means the pool must be created before the parent initialises CUDA.

Worker input: raw 11-parameter waveform coordinates in the order
(mass1, mass2, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z,
 distance[Mpc], inclination[rad], coa_phase[rad]).
"""
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# Default frequency grid (8 s, df = 0.125 Hz).
DF = 0.125
F_MIN = 20.0
F_MAX = 448.0
NBINS = int(round((F_MAX - F_MIN) / DF)) + 1  # 3425
FREQ_ASSUMED = np.arange(F_MIN, F_MAX + 0.5 * DF, DF, dtype=np.float64)

REFERENCE_DISTANCE_MPC = 500.0  # amplitude-transport reference distance

# worker-visible globals, inherited through fork
_SHARED = {}


def _lal_setup(freq, approximant="IMRPhenomXPHM"):
    import lal
    import lalsimulation as lalsim
    seq = lal.CreateREAL8Sequence(len(freq))
    seq.data[:] = np.asarray(freq, dtype=np.float64)
    opt = lal.CreateDict()
    if getattr(lalsim, approximant, None) is None:
        raise ValueError("unknown LAL approximant %r" % (approximant,))
    # PhenomX-specific options only for the PhenomX family; other approximants
    # ignore or reject them.
    if approximant == "IMRPhenomXPHM":
        for flag, value in (('PhenomXPrecVersion', 320),
                            ('PhenomXPFinalSpinMod', 2),
                            ('PhenomXHMReleaseVersion', 122022)):
            getattr(lalsim, 'SimInspiralWaveformParamsInsert' + flag)(opt, value)
        lalsim.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(opt, 0.0)
        lalsim.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(opt, 0.0)
    elif approximant == "IMRPhenomXHM":
        lalsim.SimInspiralWaveformParamsInsertPhenomXHMReleaseVersion(opt, 122022)
        lalsim.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(opt, 0.0)
    elif approximant == "IMRPhenomXP":
        lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(opt, 223)
    elif approximant == "TaylorF2":
        lalsim.SimInspiralWaveformParamsInsertPNPhaseOrder(opt, 7)
        lalsim.SimInspiralWaveformParamsInsertPNSpinOrder(opt, 7)
        lalsim.SimInspiralWaveformParamsInsertPNTidalOrder(opt, 14)
        lalsim.SimInspiralWaveformParamsInsertPNAmplitudeOrder(opt, 0)
    return lal, lalsim, seq, opt


def _init_worker():
    """Runs once in every worker.  lal objects are inherited from the parent
    (see CpuWavePool) unless unavailable, in which case build them here."""
    if 'lal' not in _SHARED:
        _SHARED['lal'], _SHARED['lalsim'], _SHARED['seq'], _SHARED['opt'] = \
            _lal_setup(_SHARED['freq'], _SHARED.get('approximant', 'IMRPhenomXPHM'))


    if _SHARED.get('approximant') == "IMRPhenomXP":
        # Set this once per worker rather than once for every waveform row.
        from threadpoolctl import threadpool_limits
        _SHARED['xp_threads'] = threadpool_limits(limits=1, user_api="openmp")


def _waveform_chunk(task):
    """task = (destination_row_offset, raw rows as (k,11) float64 ndarray)."""
    dst, rows = task
    lal = _SHARED['lal']
    lalsim = _SHARED['lalsim']
    seq = _SHARED['seq']
    opt = _SHARED['opt']
    name = _SHARED['approximant']
    aligned = bool(_SHARED.get('aligned_only', False))
    wave = _SHARED['wave']
    for i in range(len(rows)):
        cpu_waveform_single(rows[i], (lal, lalsim, seq, opt), name, aligned,
                            _SHARED['reference_frequency'], out=wave[dst + i])
    return dst


def cpu_waveform_single(raw_row, setup=None, approximant="IMRPhenomXPHM", aligned_only=False,
                        reference_frequency=20.0, out=None):
    """Reference single-state CPU waveform (returns (2,nbins) complex128)."""
    if setup is None:
        setup = _lal_setup(FREQ_ASSUMED, approximant)
    lal, lalsim, seq, opt = setup
    p = np.asarray(raw_row, dtype=np.float64)
    if approximant == "TaylorF2":
        if not (np.all(np.isfinite(p)) and np.all((1 <= p[:2]) & (p[:2] <= 3))
                and max(abs(p[4]), abs(p[7])) <= 0.05 and p[8] > 0 and 0 <= p[9] <= np.pi):
            raise ValueError("outside the frozen TaylorF2 BNS domain")
        isco = 1 / (6**1.5 * np.pi * (p[0] + p[1]) * lal.MTSUN_SI)
        cutoff = min(isco, lalsim.SimInspiralContactFrequency(p[0], 0., p[1], 0.))
        if not 0 < reference_frequency <= cutoff:
            raise ValueError("TaylorF2 reference frequency outside the inspiral band")
    if aligned_only or approximant == "TaylorF2":
        s1x = s1y = s2x = s2y = 0.0
        s1z, s2z = float(p[4]), float(p[7])
    else:
        s1x, s1y, s1z = float(p[2]), float(p[3]), float(p[4])
        s2x, s2y, s2z = float(p[5]), float(p[6]), float(p[7])
    m1, m2 = float(p[0]), float(p[1])
    if approximant == "IMRPhenomHM" and m1 > 0 and m2 > 0:
        # Match the W02 CUDA convention at the equal-mass roundoff boundary.
        # The unguarded HM carrier can return NaN for eta rounded above 1/4.
        total = m1 + m2
        if 1.0 - 4.0 * (m1 * m2 / (total * total)) <= 64.0 * np.finfo(np.float64).eps:
            m1 = m2 = 0.5 * total
    hp, hc = lalsim.SimInspiralChooseFDWaveformSequence(
        float(p[10]), m1 * lal.MSUN_SI, m2 * lal.MSUN_SI,
        s1x, s1y, s1z, s2x, s2y, s2z,
        float(reference_frequency), float(p[8]) * 1e6 * lal.PC_SI, float(p[9]),
        opt, getattr(lalsim, approximant), seq)
    if out is None:
        out = np.empty((2, len(seq.data)), dtype=np.complex128)
    out[0] = hp.data.data
    out[1] = hc.data.data
    if approximant == "TaylorF2":
        out[:, seq.data > cutoff] = 0
    return out


class CpuWavePool:
    """One ProcessPoolExecutor + one shared buffer, created once and reused.

    prepare(raw) writes (n,2,nbins) complex128 into shared memory and returns
    a numpy view of the completed rows.  prepare_async(raw) returns a
    (futures, view) pair so the caller can overlap GPU work and then call
    wait().
    """

    def __init__(self, n_workers=16, max_states=512, chunk=8,
                 freq=FREQ_ASSUMED, verbose=True, approximant="IMRPhenomXPHM",
                 aligned_only=False, reference_frequency=20.0):
        import lal  # noqa: F401  (imported in the parent so fork children inherit it)
        import lalsimulation  # noqa: F401
        from multiprocessing import shared_memory

        self.approximant = str(approximant)
        self.aligned_only = bool(aligned_only)
        self.n_workers = int(n_workers)
        self.max_states = int(max_states)
        self.chunk = int(chunk)
        self.freq = np.asarray(freq, dtype=np.float64)
        self.nbins = len(self.freq)
        self.bytes = self.max_states * 2 * self.nbins * 16

        t0 = time.perf_counter()
        self.shm = shared_memory.SharedMemory(create=True, size=self.bytes)
        self.wave = np.ndarray((self.max_states, 2, self.nbins),
                               dtype=np.complex128, buffer=self.shm.buf)
        self.wave[:] = 0
        _SHARED['freq'] = self.freq
        _SHARED['wave'] = self.wave
        _SHARED['approximant'] = self.approximant
        _SHARED['aligned_only'] = self.aligned_only
        _SHARED['reference_frequency'] = float(reference_frequency)
        try:
            _SHARED['lal'], _SHARED['lalsim'], _SHARED['seq'], _SHARED['opt'] = \
                _lal_setup(self.freq, self.approximant)
        except Exception:
            pass  # workers will build their own copy in _init_worker
        ctx = mp.get_context('fork')
        self.exe = ProcessPoolExecutor(self.n_workers, mp_context=ctx,
                                       initializer=_init_worker)
        # touch every worker once so lal initialisation is not inside timings
        warm_row = np.array([[40.0, 30.0, 0.1, -0.1, 0.2, -0.2, 0.1, -0.1,
                              500.0, 1.0, 0.0]])
        if self.approximant == "TaylorF2":
            warm_row[0, :8] = (1.5, 1.3, 0, 0, 0.01, 0, 0, -0.01)
        self._warm = list(self.exe.map(_waveform_chunk,
                                       [(0, warm_row.copy())] * self.n_workers,
                                       chunksize=1))
        self.create_seconds = time.perf_counter() - t0
        self.total_states = 0
        self.total_seconds = 0.0
        if verbose:
            print('CpuWavePool workers=%d approximant=%s aligned_only=%s shm=%.1fMB create=%.2fs' %
                  (n_workers, self.approximant, self.aligned_only, self.bytes / 1024**2, self.create_seconds),
                  flush=True)

    # -- submission API -------------------------------------------------
    def submit(self, raw, offset=0):
        raw = np.ascontiguousarray(raw, dtype=np.float64)
        n = len(raw)
        assert offset + n <= self.max_states
        k = self.chunk
        futures = []
        for start in range(0, n, k):
            stop = min(start + k, n)
            futures.append(self.exe.submit(_waveform_chunk,
                                           (offset + start, raw[start:stop].copy())))
        return futures

    def wait(self, futures, n, offset=0):
        for f in futures:
            f.result()
        self.total_states += n
        return self.wave[offset:offset + n]

    def prepare(self, raw, offset=0):
        t0 = time.perf_counter()
        n = len(raw)
        futures = self.submit(raw, offset)
        out = self.wait(futures, n, offset)
        self.total_seconds += time.perf_counter() - t0
        return out

    def prepare_async(self, raw, offset=0):
        """Return (futures, n, offset); caller does wait() after GPU launch."""
        raw = np.ascontiguousarray(raw, dtype=np.float64)
        return self.submit(raw, offset), len(raw), offset

    def close(self):
        try:
            self.exe.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        try:
            self.shm.close()
            self.shm.unlink()
        except Exception:
            pass
