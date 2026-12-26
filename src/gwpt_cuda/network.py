"""Bind one validated observation to the R14 sampler in a fresh process."""

from pathlib import Path
import sys
import numpy as np
import lal

from .injection import response
from .wave_backend import Waveforms, settings
from .observation import contract, describe, require, waveform

NETWORK_DIR = Path(__file__).resolve().parent / "_network" / "src"
if str(NETWORK_DIR) not in sys.path:
    sys.path.insert(0, str(NETWORK_DIR))
from gwpe_cuda import event_inference as inference

require(
    Path(inference.__file__).resolve().parent == NETWORK_DIR / "gwpe_cuda",
    "a different event is already bound, use a new Python process",
)


class Network(inference.EventPosterior):
    def __init__(self, data, model, pool, xp, *, backend=None):
        meta = describe(data)
        self.contract = contract(meta["event"], waveform(model))
        bounds = tuple(map(tuple, self.contract["source_bounds"]))
        require(inference.BOUNDS in ((), bounds), "different priors require a fresh process")
        inference.BOUNDS = bounds
        self.contract.update(
            input_sha256=meta["input_sha256"], geometry_sha256=meta["geometry_sha256"]
        )
        self.channels = tuple(meta["channels"])
        self.ndet = len(self.channels)
        self.ndim = meta["dimension"]
        self.profile = self.contract["profile"]
        self.reference_index = self.time_reference_index = None
        self.names = list(inference.SOURCE_NAMES)
        self.names[11] = "geocent_time_offset"
        self.names.extend(
            f"{d}_{typ}_{k}"
            for d in self.channels
            for typ in ("amplitude", "phase")
            for k in range(10)
        )
        self.cp = xp
        self.pool = pool
        self.model = model
        self.trigger = float(data["trigger_time"])
        self.start = float(data["start_time"])
        self.gmst_trigger = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(self.trigger))
        self.chunk_size = 64
        self.rows = 0
        self.use_fused = True
        self.factor = 4.0 / self.contract["duration"]
        self.data = data
        for k in (
            "response",
            "location",
            "distance_grid",
            "distance_density",
            "frequency",
            "inverse_psd",
            "calibration_basis",
        ):
            setattr(self, k, xp.asarray(data[k], order="C", dtype=xp.float64))
        self.freq = data["frequency"]
        self.safe = xp.asarray(
            self.contract["safe_physical_point"] + [0.0] * (20 * self.ndet), dtype=xp.float64
        )
        self.data_fd = data["strain"]
        self.inv = data["inverse_psd"]
        self.basis = data["calibration_basis"]
        self.mean = data["calibration_mean"]
        self.sigma = data["calibration_sigma"]
        self.wd = np.conj(self.data_fd) * self.inv
        self.weighted_data = xp.asarray(self.wd, order="C", dtype=xp.complex128)
        self.calibration_mean = xp.asarray(self.mean.ravel(), dtype=xp.float64)
        self.calibration_sigma = xp.asarray(self.sigma.ravel(), dtype=xp.float64)
        if xp is not np:
            self.kernel = xp.RawKernel((NETWORK_DIR / "project.cu").read_text(), "project")

        self.engine = Waveforms(xp, model, self.frequency, pool, backend or settings())

    def schema(self):
        return dict(
            target_sha256=self.contract["input_sha256"],
            parameters=self.names,
            contract=self.contract,
            shape="sweep,ensemble,walker,parameter",
            time="geocentric seconds relative to trigger",
            calibration="standard normal z, node = mean + sigma * z, amplitude before phase",
            mean=self.mean.tolist(),
            sigma=self.sigma.tolist(),
        )

    def cpu_geometry(self, p):
        return np.stack(
            [
                response(x, self.data["location"], self.data["response"], self.trigger, self.start)
                for x in p
            ]
        )

    def project_cpu(self, p, w, g=None):
        if g is None:
            g = self.cpu_geometry(p)
        nodes = self.mean + self.sigma * p[:, 15:].reshape(len(p), self.ndet, 20)
        amp, phase = [np.einsum("ndk,dkf->ndf", v, self.basis) for v in np.split(nodes, 2, axis=-1)]
        h = g[:, :, 0, None] * w[:, None, 0] + g[:, :, 1, None] * w[:, None, 1]
        return (
            h
            * np.exp(-2j * np.pi * g[:, :, 2, None] * self.freq)
            * (1 + amp)
            * (2 + 1j * phase)
            / (2 - 1j * phase)
        )

    def ab_cpu(self, p, w, g=None):
        h = self.project_cpu(p, w, g)
        return self.factor * np.stack(
            [(self.wd * h).real.sum(-1), (self.inv * abs(h) ** 2).sum(-1)], axis=-1
        )

    def waveforms_device(self, physical):
        self.rows += len(physical)
        return self.engine(physical)

    def close(self):
        try:
            self.engine.close()
        finally:
            if self.pool is not None:
                self.pool.close()

    def channel_ab(self, p, w):
        cp = self.cp
        n = len(p)
        if (
            p.shape != (n, self.ndim)
            or w.shape != (n, 2, len(self.freq))
            or p.dtype != cp.float64
            or w.dtype != cp.complex128
            or not n
        ):
            raise ValueError("invalid projection layout")
        ab = cp.empty((n, self.ndet, 2), dtype=cp.float64)
        beams = self.response_and_delay(p)[:3]
        args = tuple(
            cp.ascontiguousarray(v)
            for v in (
                p,
                *beams,
                w,
                self.frequency,
                self.weighted_data,
                self.inverse_psd,
                self.calibration_mean,
                self.calibration_sigma,
                self.calibration_basis,
            )
        )
        self.kernel(
            (n * self.ndet,),
            (256,),
            (*args, ab, np.int32(self.ndet), np.int32(len(self.freq)), np.float64(self.factor)),
        )
        return ab

    def fused(self, p, w):
        a, b = self.channel_ab(p, w).sum(1).T
        if not bool(self.cp.all(self.cp.isfinite(a) & self.cp.isfinite(b) & (b > 0))):
            raise ValueError("invalid network coefficients")
        return a, b
