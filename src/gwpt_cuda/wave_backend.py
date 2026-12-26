"""Recovery waveform routing. The projection and PT pipeline are shared by all backends."""

from pathlib import Path
import numpy as np

from .waveforms_registry import get_waveform

BACKENDS = ("cpu", "cuda", "split")
BBHX = {"IMRPhenomD", "IMRPhenomHM", "IMRPhenomPv2"}


def settings(name="cpu", fraction=None):
    if name not in BACKENDS:
        raise ValueError("waveform_backend must be cpu, cuda or split")
    if name == "split":
        if fraction is None:
            fraction = 0.5
        if type(fraction) not in (int, float) or not 0.0 < fraction < 1.0:
            raise ValueError("gpu_fraction must be strictly between 0 and 1")
        fraction = float(fraction)
    elif fraction is not None:
        raise ValueError("gpu_fraction requires waveform_backend=split")
    return dict(waveform_backend=name, gpu_fraction=fraction)


def label(name, fraction):
    return {
        "cpu": "LALSuite CPU",
        "cuda": "native CUDA",
        "split": f"split LALSuite CPU + native CUDA (gpu_fraction={fraction})",
    }[name] + " + CUDA projection"


def check_grid(model, frequency, min_q):
    f = np.asarray(frequency)
    if not get_waveform(model)["native_cuda"]:
        raise ValueError(f"{model} has no native CUDA implementation")
    if not np.any(f == 20.0):
        raise ValueError("native waveforms require the 20 Hz reference bin in the waveform grid")
    if model == "IMRPhenomPv2" and min_q < 1 / 18:
        raise ValueError(
            "native IMRPhenomPv2 requires mass_ratio >= 1/18. Use the cpu backend for a wider prior."
        )


def route(chirp_mass, fraction):
    """Stable routing under row packing, PT swaps, cache replay and changes to fast parameters."""
    # Quantization is used only as the routing key. Both engines receive the original values.
    x = np.floor(np.asarray(chirp_mass, dtype=np.float64) * 1e5).astype(np.uint64)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    x ^= x >> 31
    return (x >> 11) < int(fraction * (1 << 53))


def coordinate_source(aligned):
    # The event generator expects a fixed 55-column HL row. Pack only the first
    # 11 source coordinates, independent of detector count and calibration layout.
    header = Path(__file__).parent / "_backend/gwpe_cuda/event_coordinates_generated.cuh"
    s = header.read_text()
    if s.count("p+=55*i;") != 1:
        raise RuntimeError("unrecognized waveform coordinate kernel")
    s = s.replace("p+=55*i;", "p+=11*i;")
    if aligned:
        s, marker, _ = s.partition(
            "int code=XLALSimInspiralTransformPrecessingNewInitialConditions("
        )
        if not marker:
            raise RuntimeError("missing spin transformation")
        s += """
        raw[2]=raw[3]=raw[5]=raw[6]=0.;
        raw[4]=p[2]*cos(p[4]); raw[7]=p[3]*cos(p[5]); raw[9]=p[8];
        }
        """
    return s


class Native:
    """One native waveform workspace, or the trusted event's bound XPHM implementation."""

    def __init__(self, cp, model, frequency, prepared=None):
        self.cp = cp
        self.model = model
        self.bins = len(frequency)
        self.owned = prepared is None
        if prepared is not None:
            self.workspace = prepared.waveform
            self.coordinates = prepared.raw_coordinates
            return
        from .native_models import make_native
        from ._backend.gwpe_cuda.phenomxphmst_cuda import PhenomXPHMSpinTaylorCuda

        if model in BBHX:
            from importlib.metadata import version, PackageNotFoundError

            try:
                for pkg in ("bbhx", "bbhx-cuda12x"):
                    if version(pkg) != "1.2.3":
                        raise ImportError(
                            f"{model} requires {pkg} 1.2.3, install gwpt-cuda[native]"
                        )
            except PackageNotFoundError as error:
                raise ImportError(f"{model} needs BBHx CUDA, install gwpt-cuda[native]") from error
        info = get_waveform(model)
        if model == "IMRPhenomXPHM":
            self.workspace = PhenomXPHMSpinTaylorCuda(frequency, 20.0)
        else:
            self.workspace = make_native(model, frequency, 20.0)
        if model == "IMRPhenomPv2":
            self.workspace.allow_host_fallback = False
        self.module = cp.RawModule(
            code=coordinate_source(info["aligned_only"]),
            options=("--std=c++17", "--fmad=false"),
            backend="nvrtc",
        )
        self.transform = self.module.get_function("event_coordinates")

    def coordinates(self, p):
        raw = self.cp.empty((len(p), 11), dtype=self.cp.float64)
        self.transform(
            ((len(p) + 127) // 128,),
            (128,),
            (self.cp.ascontiguousarray(p[:, :11]), raw, np.int32(len(p))),
        )
        return raw

    def evaluate(self, p):
        cp = self.cp
        if p.ndim != 2 or p.shape[1] < 11 or p.dtype != cp.float64 or not len(p):
            raise ValueError("expected a nonempty FP64 batch of physical coordinates")
        # Workspace buffers can be overwritten by the next call. Always own the returned array.
        result = cp.empty((len(p), 2, self.bins), dtype=cp.complex128)
        for start in range(0, len(p), 256):
            block = p[start : start + 256]
            raw = self.coordinates(block)
            wave, status = self.workspace.evaluate_device(raw)
            if (
                wave.shape != (len(block), 2, self.bins)
                or wave.dtype != cp.complex128
                or status.shape != (len(block),)
            ):
                raise RuntimeError("invalid native waveform layout")
            failed = (
                (status != 0) | ~cp.isfinite(raw).all(axis=1) | ~cp.isfinite(wave).all(axis=(1, 2))
            )
            if bool(cp.any(failed)):
                idx = int(cp.argmax(failed))
                raise RuntimeError(
                    f"{self.model} CUDA waveform failure in row {start+idx}, status {int(status[idx])}"
                )
            result[start : start + len(block)] = wave
        return result

    def close(self):
        if self.owned:
            self.workspace.close()


class Waveforms:
    """Dispatch unchanged states. All counters refer to this invocation only."""

    def __init__(self, cp, model, frequency, pool, config, prepared=None):
        self.cp = cp
        self.model = model
        self.pool = pool
        self.prepared = prepared
        self.mode = config["waveform_backend"]
        self.fraction = config["gpu_fraction"]
        self.native = None if self.mode == "cpu" else Native(cp, model, frequency, prepared)
        self.cpu_rows = self.cuda_rows = 0

    def host_coordinates(self, p):
        if self.prepared is not None:
            return self.cp.asnumpy(self.prepared.raw_coordinates(p))
        from .injection import raw

        return [raw(v, self.model) for v in self.cp.asnumpy(p[:, :15])]

    def __call__(self, p):
        cp = self.cp
        if not len(p):
            raise ValueError("empty waveform request")
        if self.mode == "cuda":
            result = self.native.evaluate(p)
            self.cuda_rows += len(p)
            return result
        parts = []
        for i in range(0, len(p), self.pool.max_states):
            block = p[i : i + self.pool.max_states]
            if self.mode == "cpu":
                buf = self.pool.prepare(self.host_coordinates(block))
                parts.append(cp.asarray(buf, blocking=True))
                self.cpu_rows += len(block)
                continue
            gpu = route(cp.asnumpy(block[:, 0]), self.fraction)
            ng = int(gpu.sum())
            if not ng:
                parts.append(
                    cp.asarray(self.pool.prepare(self.host_coordinates(block)), blocking=True)
                )
            elif ng == len(block):
                parts.append(self.native.evaluate(block))
            else:
                gi, ci = cp.asarray(np.flatnonzero(gpu)), cp.asarray(np.flatnonzero(~gpu))
                pending = self.pool.prepare_async(self.host_coordinates(block[ci]))
                try:
                    w = self.native.evaluate(block[gi])
                finally:
                    host = self.pool.wait(*pending)
                y = cp.empty((len(block), *w.shape[1:]), dtype=w.dtype)
                y[gi] = w
                y[ci] = cp.asarray(host, blocking=True)
                parts.append(y)
            self.cuda_rows += ng
            self.cpu_rows += len(block) - ng
        return parts[0] if len(parts) == 1 else cp.concatenate(parts)

    def receipt(self):
        return dict(
            waveform_backend=self.mode,
            gpu_fraction=self.fraction,
            cpu_rows=self.cpu_rows,
            cuda_rows=self.cuda_rows,
            scope="current invocation including cache audits",
            routing="chirp_mass_hash_v1" if self.mode == "split" else self.mode,
        )

    def close(self):
        if self.native is not None:
            self.native.close()
