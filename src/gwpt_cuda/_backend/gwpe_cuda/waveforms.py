"""General strict-FP64 waveform contracts and executable CUDA adapters.

The public result types deliberately distinguish source-frame polarizations
from detector strain.  Detector response is therefore applied by one guarded
operation instead of being hidden in a quadrupole-only waveform convention.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Mapping

import numpy as np

from .errors import ConfigurationError, ExecutionError
# Source-only columns in the original GWTC-1 matrix. Calibration is applied by the network.
PARAMETER_NAMES = (
    "mass1",
    "mass2",
    "spin1",
    "spin2",
    "costilt1",
    "costilt2",
    "distance",
    "coa_phase",
    "inclination",
    "delta_tc",
    "ra",
    "dec",
    "polarization",
)


class WaveformStatusCode(IntEnum):
    """Per-state outcome; unsupported science options fail before execution."""

    OK = 0
    OUTSIDE_DOMAIN = 1
    NUMERICAL_FAILURE = 2
    INVALID_INPUT = 3


STATUS_MEANINGS = {
    int(WaveformStatusCode.OK): "ok",
    int(WaveformStatusCode.OUTSIDE_DOMAIN): "outside_documented_model_domain",
    int(WaveformStatusCode.NUMERICAL_FAILURE): "valid_domain_numerical_failure",
    int(WaveformStatusCode.INVALID_INPUT): "non_finite_or_malformed_input",
}


class UnsupportedWaveformOptionError(ConfigurationError):
    """Raised rather than silently changing model, modes, or frame."""


class WaveformContractError(ExecutionError):
    """Raised when a backend violates its declared array/device contract."""


def _dtype(array: object) -> np.dtype:
    try:
        return np.dtype(getattr(array, "dtype"))
    except (TypeError, ValueError) as exc:
        raise WaveformContractError("waveform arrays must expose a NumPy-compatible dtype") from exc


def _shape(array: object) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in getattr(array, "shape"))
    except (TypeError, ValueError) as exc:
        raise WaveformContractError("waveform arrays must expose a concrete shape") from exc


@dataclass(frozen=True)
class WaveformBatch:
    """Unprojected source polarizations resident in the backend array module."""

    h_plus: object
    h_cross: object
    status: object
    canonical_parameters: object
    representation: str = "source_frame_polarizations"

    def __post_init__(self) -> None:
        plus_shape = _shape(self.h_plus)
        cross_shape = _shape(self.h_cross)
        status_shape = _shape(self.status)
        parameter_shape = _shape(self.canonical_parameters)
        if len(plus_shape) != 2 or plus_shape != cross_shape:
            raise WaveformContractError("h_plus and h_cross must share shape [batch, frequency]")
        if status_shape != (plus_shape[0],):
            raise WaveformContractError("waveform status must have shape [batch]")
        if len(parameter_shape) != 2 or parameter_shape[0] != plus_shape[0]:
            raise WaveformContractError("canonical parameters must have shape [batch, parameter]")
        if _dtype(self.h_plus) != np.dtype(np.complex128) or _dtype(self.h_cross) != np.dtype(np.complex128):
            raise WaveformContractError("strict FP64 polarizations must be complex128")
        if _dtype(self.canonical_parameters) != np.dtype(np.float64):
            raise WaveformContractError("strict FP64 waveform parameters must be float64")
        if _dtype(self.status) != np.dtype(np.int32):
            raise WaveformContractError("waveform status must be int32")
        if self.representation != "source_frame_polarizations":
            raise WaveformContractError("WaveformBatch must contain unprojected source polarizations")


@dataclass(frozen=True)
class W01CarrierBatch:
    """Internal strict-FP64 IMRPhenomD carrier before polarization expansion.

    This is an execution-only view used by the direct W01 likelihood fusion.
    It deliberately keeps the public :class:`WaveformBatch` contract intact:
    callers that request a waveform still receive audited h+/hx arrays.
    """

    amplitude: object
    phase: object
    c2mrd: object
    status: object
    canonical_parameters: object

    def __post_init__(self) -> None:
        amplitude_shape = _shape(self.amplitude)
        if len(amplitude_shape) != 2 or _shape(self.phase) != amplitude_shape:
            raise WaveformContractError(
                "W01 amplitude and phase must share shape [batch, waveform_frequency]"
            )
        batch = amplitude_shape[0]
        if _shape(self.c2mrd) != (batch,) or _shape(self.status) != (batch,):
            raise WaveformContractError("W01 carrier vectors must have shape [batch]")
        parameter_shape = _shape(self.canonical_parameters)
        if len(parameter_shape) != 2 or parameter_shape[0] != batch:
            raise WaveformContractError(
                "W01 canonical parameters must have shape [batch, parameter]"
            )
        for name, value in (
            ("amplitude", self.amplitude),
            ("phase", self.phase),
            ("c2mrd", self.c2mrd),
            ("canonical_parameters", self.canonical_parameters),
        ):
            if _dtype(value) != np.dtype(np.float64):
                raise WaveformContractError(f"strict FP64 W01 {name} must be float64")
        if _dtype(self.status) != np.dtype(np.int32):
            raise WaveformContractError("W01 carrier status must be int32")


@dataclass(frozen=True)
class ModeBatch:
    """Optional mode output; mode order and frame are inseparable metadata."""

    h_lm: object
    status: object
    mode_index: tuple[tuple[int, int], ...]
    mode_frame: str
    frequency_convention: str

    def __post_init__(self) -> None:
        modes = tuple(tuple(int(value) for value in mode) for mode in self.mode_index)
        object.__setattr__(self, "mode_index", modes)
        shape = _shape(self.h_lm)
        if len(shape) != 3 or shape[1] != len(modes):
            raise WaveformContractError("h_lm must have shape [batch, mode, frequency]")
        if _shape(self.status) != (shape[0],):
            raise WaveformContractError("mode status must have shape [batch]")
        if _dtype(self.h_lm) != np.dtype(np.complex128):
            raise WaveformContractError("strict FP64 modes must be complex128")
        if _dtype(self.status) != np.dtype(np.int32):
            raise WaveformContractError("mode status must be int32")
        if not self.mode_frame or not self.frequency_convention:
            raise WaveformContractError("mode output requires frame and frequency conventions")


@dataclass(frozen=True)
class DetectorStrainBatch:
    strain: object
    status: object
    projection_count: int = 1
    representation: str = "detector_strain"

    def __post_init__(self) -> None:
        shape = _shape(self.strain)
        if len(shape) != 2 or _shape(self.status) != (shape[0],):
            raise WaveformContractError("detector strain/status shapes disagree")
        if _dtype(self.strain) != np.dtype(np.complex128):
            raise WaveformContractError("strict FP64 detector strain must be complex128")
        if self.projection_count != 1 or self.representation != "detector_strain":
            raise WaveformContractError("detector strain must record exactly one response projection")


class WaveformBackend(ABC):
    """Minimum device backend required by the version-2 architecture."""

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def prepare(
        self,
        science_spec: Mapping[str, Any],
        execution_context: Mapping[str, Any],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def evaluate_device(self, parameters: object) -> WaveformBatch:
        raise NotImplementedError

    def evaluate_modes_device(self, parameters: object) -> ModeBatch:
        del parameters
        raise UnsupportedWaveformOptionError(
            f"{self.capabilities()['model']} does not expose accepted device mode output"
        )

    def close(self) -> None:
        return None


class W01PhenomDNativeCudaBackend(WaveformBackend):
    """Accepted BBHx/LAL-convention W01 implementation behind the general API."""

    _MPC_SI = 3.0856775814913673e22
    _LAL_MTSUN_SI = 4.925490947641267e-6
    _BBHX_MTSUN_SI = 4.925491025873693e-6
    _MODE_TO_POLARIZATION = math.sqrt(5.0 / (16.0 * math.pi))
    _EQUAL_MASS_FLOOR = 64.0 * np.finfo(np.float64).eps

    def __init__(self) -> None:
        self._prepared = False
        self._capabilities: dict[str, Any] | None = None

    def capabilities(self) -> dict[str, Any]:
        if self._capabilities is not None:
            return deepcopy(self._capabilities)
        return {
            "model": "IMRPhenomD",
            "implementation_version": "bbhx-1.2.3-plus-lal-phenomd-convention-v1",
            "precision": {"real": "float64", "complex": "complex128"},
            "modes": [[2, 2]],
            "mode_output_available": False,
            "polarization_representation": "source_frame_polarizations",
            "status_codes": deepcopy(STATUS_MEANINGS),
            "prepared": False,
        }

    def prepare(
        self,
        science_spec: Mapping[str, Any],
        execution_context: Mapping[str, Any],
    ) -> None:
        if science_spec.get("model") != "IMRPhenomD":
            raise UnsupportedWaveformOptionError("W01 backend only implements IMRPhenomD")
        modes = tuple(tuple(mode) for mode in science_spec.get("modes", ()))
        if modes != ((2, 2),):
            raise UnsupportedWaveformOptionError("W01 backend supports exactly mode (2,2)")
        if science_spec.get("precision") != "fp64":
            raise UnsupportedWaveformOptionError("W01 backend requires strict FP64")
        reference_hz = float(science_spec.get("reference_frequency_hz", 20.0))
        if reference_hz != 20.0:
            raise UnsupportedWaveformOptionError("accepted W01 backend requires reference_frequency_hz=20")
        frequency = np.asarray(execution_context.get("frequency_hz"))
        if (
            frequency.dtype != np.float64
            or frequency.ndim != 1
            or not frequency.size
            or not np.all(np.isfinite(frequency))
            or np.any(frequency <= 0.0)
            or np.any(np.diff(frequency) <= 0.0)
        ):
            raise WaveformContractError("W01 frequency_hz must be finite, increasing float64 [frequency]")
        exact_reference = np.flatnonzero(frequency == reference_hz)
        if exact_reference.size:
            waveform_frequency = frequency
            reference_index = int(exact_reference[0])
            data_offset = 0
        elif frequency[0] > reference_hz:
            waveform_frequency = np.concatenate((np.asarray([reference_hz]), frequency))
            reference_index = 0
            data_offset = 1
        else:
            raise WaveformContractError("frequency grid crosses 20 Hz without containing it")

        try:
            import cupy as cp
            from ..gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
            preload_cuda_runtime()
            from bbhx.waveforms import phenomhm as bbhx_phenomhm
            from bbhx.waveforms.phenomhm import PhenomHMAmpPhase
            from .phenomd_lal_convention import build_cuda_c2mrd_kernel
            from .phenomd_postprocess import PhenomDPostprocessor
        except ImportError as exc:
            raise ExecutionError(f"W01 native CUDA dependencies are unavailable: {exc}") from exc

        self.cp = cp
        self.parameter_names = tuple(PARAMETER_NAMES)
        self.frequency_host = frequency.copy()
        self.frequency = cp.asarray(frequency)
        self.waveform_frequency_host = waveform_frequency
        self.waveform_frequency = cp.asarray(waveform_frequency)
        self.reference_index = reference_index
        self.data_offset = data_offset
        self.native_waveform = PhenomHMAmpPhase(force_backend="cuda12x", run_phenomd=True)
        self._bbhx_msun_si = float(bbhx_phenomhm.MSUN_SI)
        self._bbhx_dspin = float(bbhx_phenomhm.dspin)
        self._bbhx_workspace: dict[str, Any] | None = None
        self.postprocessor = PhenomDPostprocessor(cp)
        self.lal_c2mrd_kernel = build_cuda_c2mrd_kernel(cp)
        # Keep invalid proposals on the device without launching BBHx with
        # malformed physical parameters.  The fixed row is only an execution
        # placeholder: evaluate_device restores the original status and NaN
        # output mask after the full, fixed-shape batch has been evaluated.
        safe_parameters = np.zeros(len(self.parameter_names), dtype=np.float64)
        safe_parameters[:13] = (
            36.0,
            30.0,
            0.2,
            0.1,
            1.0,
            1.0,
            440.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        self.safe_parameters = cp.asarray(safe_parameters)

        def trusted_device_parameters(m1, m2, chi1z, chi2z):
            return tuple(cp.asarray(value, dtype=cp.float64) for value in (m1, m2, chi1z, chi2z))

        self.native_waveform._sanity_check_params = trusted_device_parameters
        self._capabilities = {
            **self.capabilities(),
            "prepared": True,
            "frequency_bins": int(frequency.size),
            "waveform_frequency_bins": int(waveform_frequency.size),
            "reference_frequency_hz": reference_hz,
            "parameter_names": list(self.parameter_names),
            "workspace": "BBHx amplitude/phase plus FP64 polarization postprocess",
        }
        self._prepared = True

    def _bbhx_workspace_for(self, batch: int) -> dict[str, Any]:
        """Return fixed-shape BBHx storage reused by the W01 hot path.

        BBHx ``run_wave`` allocates and copies a full tiled frequency grid,
        three waveform planes, ringdown arrays, and parameter arrays on every
        call. PTDE evaluates the same batch shape repeatedly, so retaining one
        strict-FP64 workspace removes allocator/driver work without changing
        the waveform kernel or its inputs. A shape change replaces the cache;
        this keeps memory bounded after runtime tuning selects its final chunk.
        """

        workspace = self._bbhx_workspace
        frequency_bins = int(self.waveform_frequency_host.size)
        if (
            workspace is not None
            and int(workspace["batch"]) == batch
            and int(workspace["frequency_bins"]) == frequency_bins
        ):
            return workspace

        cp = self.cp
        num_per_parameter = batch * frequency_bins
        workspace = {
            "batch": batch,
            "frequency_bins": frequency_bins,
            # BBHx 1.2.3's Cython pointer adapter requires owning 1-D CuPy
            # arrays; a contiguous row view of one 2-D allocation is not
            # accepted reliably and leaves the ringdown outputs untouched.
            "parameters": tuple(cp.empty(batch, dtype=cp.float64) for _ in range(6)),
            "masses_si": tuple(cp.empty(batch, dtype=cp.float64) for _ in range(2)),
            "reference_frequency": cp.full(batch, 20.0, dtype=cp.float64),
            "frequency": cp.broadcast_to(
                self.waveform_frequency[None, :], (batch, frequency_bins)
            ).copy().reshape(-1),
            "waveform_carrier": cp.empty(3 * num_per_parameter, dtype=cp.float64),
            "fringdown": cp.empty(batch, dtype=cp.float64),
            "fdamp": cp.empty(batch, dtype=cp.float64),
        }
        self._bbhx_workspace = workspace
        return workspace

    def _run_bbhx_persistent(self, columns: Mapping[str, object], batch: int) -> None:
        """Run the unchanged BBHx FP64 kernels with persistent device buffers."""

        cp = self.cp
        native = self.native_waveform
        workspace = self._bbhx_workspace_for(batch)
        parameters = workspace["parameters"]
        masses_si = workspace["masses_si"]
        mass_scale = self._LAL_MTSUN_SI / self._BBHX_MTSUN_SI

        cp.multiply(columns["mass1"], mass_scale, out=parameters[0])
        cp.multiply(columns["mass2"], mass_scale, out=parameters[1])
        cp.multiply(columns["spin1"], columns["costilt1"], out=parameters[2])
        cp.multiply(columns["spin2"], columns["costilt2"], out=parameters[3])
        cp.multiply(columns["distance"], self._MPC_SI, out=parameters[4])
        cp.copyto(parameters[5], columns["coa_phase"])
        cp.multiply(parameters[0], self._bbhx_msun_si, out=masses_si[0])
        cp.multiply(parameters[1], self._bbhx_msun_si, out=masses_si[1])

        native.length = int(workspace["frequency_bins"])
        native.num_modes = 1
        native.num_bin_all = batch
        native.nparams = 3
        native.num_per_param = batch * native.length
        native.num_per_bin = native.length
        native.modes = native.allowable_modes
        native.waveform_carrier = workspace["waveform_carrier"]
        native.freqs = workspace["frequency"]
        native.fringdown = workspace["fringdown"]
        native.fdamp = workspace["fdamp"]
        # ``run_wave`` used zero-initialized arrays. Preserve that contract in
        # case a future BBHx kernel leaves any out-of-domain element untouched.
        native.waveform_carrier.fill(0.0)
        native.fringdown.fill(0.0)
        native.fdamp.fill(0.0)

        native.phenomd_ringdown_freqs(
            native.fringdown,
            native.fdamp,
            parameters[0],
            parameters[1],
            parameters[2],
            parameters[3],
            batch,
            native.y_rd,
            native.c1_rd,
            native.c2_rd,
            native.c3_rd,
            native.y_dm,
            native.c1_dm,
            native.c2_dm,
            native.c3_dm,
            self._bbhx_dspin,
        )
        native.waveform_gen(
            native.waveform_carrier,
            native.ells_default,
            native.mms_default,
            native.freqs,
            masses_si[0],
            masses_si[1],
            parameters[2],
            parameters[3],
            parameters[4],
            workspace["reference_frequency"],
            1,
            native.length,
            batch,
            native.fringdown,
            native.fdamp,
            True,
        )

    def _matrix(self, parameters: object):
        cp = self.cp
        if _dtype(parameters) != np.dtype(np.float64):
            raise WaveformContractError("W01 parameters must already be float64")
        matrix = cp.asarray(parameters)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.ndim != 2 or matrix.shape[1] != len(self.parameter_names):
            raise WaveformContractError(
                f"W01 parameters must have shape [batch, {len(self.parameter_names)}]"
            )
        return matrix

    def _canonicalize(self, matrix):
        cp = self.cp
        working = matrix.copy()
        swap = working[:, 0] < working[:, 1]
        selected = working[:, :6].copy()
        working[:, 0] = cp.where(swap, selected[:, 1], selected[:, 0])
        working[:, 1] = cp.where(swap, selected[:, 0], selected[:, 1])
        working[:, 2] = cp.where(swap, selected[:, 3], selected[:, 2])
        working[:, 3] = cp.where(swap, selected[:, 2], selected[:, 3])
        working[:, 4] = cp.where(swap, selected[:, 5], selected[:, 4])
        working[:, 5] = cp.where(swap, selected[:, 4], selected[:, 5])
        eta = working[:, 0] * working[:, 1] / (working[:, 0] + working[:, 1]) ** 2
        near_equal = 1.0 - 4.0 * eta <= self._EQUAL_MASS_FLOOR
        center = 0.5 * (working[:, 0] + working[:, 1])
        working[:, 0] = cp.where(near_equal, center, working[:, 0])
        working[:, 1] = cp.where(near_equal, center, working[:, 1])
        return working

    def _validity(self, working):
        cp = self.cp
        finite = cp.all(cp.isfinite(working), axis=1)
        ratio = working[:, 0] / working[:, 1]
        domain = (
            (working[:, 0] > 0.0)
            & (working[:, 1] > 0.0)
            & (ratio <= 18.0)
            & (working[:, 2] >= 0.0)
            & (working[:, 2] <= 0.99)
            & (working[:, 3] >= 0.0)
            & (working[:, 3] <= 0.99)
            & (working[:, 4] >= -1.0)
            & (working[:, 4] <= 1.0)
            & (working[:, 5] >= -1.0)
            & (working[:, 5] <= 1.0)
            & (working[:, 6] > 0.0)
            & (working[:, 8] >= 0.0)
            & (working[:, 8] <= math.pi)
        )
        return finite, domain

    def _evaluate_carrier_valid(self, working):
        cp = self.cp
        requested_batch = int(working.shape[0])
        padding = (-requested_batch) % 4
        padded = (
            cp.concatenate((working, cp.repeat(working[-1:], padding, axis=0)), axis=0)
            if padding
            else working
        )
        columns = {name: padded[:, index] for index, name in enumerate(self.parameter_names)}
        batch = int(padded.shape[0])
        self._run_bbhx_persistent(columns, batch)
        parameters = self._bbhx_workspace["parameters"]
        chi1z = parameters[2]
        chi2z = parameters[3]
        phase = self.native_waveform.phase[:, 0, :]
        c2mrd = self.lal_c2mrd_kernel(
            columns["mass1"],
            columns["mass2"],
            chi1z,
            chi2z,
            self.native_waveform.fringdown[:batch],
            self.native_waveform.fdamp[:batch],
        )
        return (
            self.native_waveform.amp[:requested_batch, 0, :],
            phase[:requested_batch],
            c2mrd[:requested_batch],
            padded,
        )

    def _evaluate_valid(self, working):
        requested_batch = int(working.shape[0])
        amplitude, phase, c2mrd, padded = self._evaluate_carrier_valid(working)
        plus, cross = self.postprocessor(
            amplitude,
            phase,
            self.waveform_frequency,
            padded,
            c2mrd,
            reference_index=self.reference_index,
            reference_hz=20.0,
            mtsun=self._LAL_MTSUN_SI,
            normalization=self._MODE_TO_POLARIZATION,
        )
        return (
            plus[:requested_batch, self.data_offset :],
            cross[:requested_batch, self.data_offset :],
        )

    def evaluate_carrier_device(self, parameters: object) -> W01CarrierBatch:
        """Return the BBHx amplitude/phase carrier without materializing h+/hx.

        The method is intentionally W01-specific and is consumed only by the
        direct fused likelihood. Invalid proposals still execute through the
        fixed safe row and retain their original device status, matching
        :meth:`evaluate_device` without a host synchronization.
        """

        if not self._prepared:
            raise WaveformContractError("W01 backend must be prepared before evaluation")
        cp = self.cp
        matrix = self._matrix(parameters)
        working = self._canonicalize(matrix)
        finite, domain = self._validity(working)
        valid = finite & domain
        safe = cp.where(valid[:, None], working, self.safe_parameters[None, :])
        amplitude, phase, c2mrd, _ = self._evaluate_carrier_valid(safe)
        numerical = (
            cp.all(cp.isfinite(amplitude), axis=1)
            & cp.all(cp.isfinite(phase), axis=1)
            & cp.isfinite(c2mrd)
        )
        status = cp.where(
            ~finite,
            int(WaveformStatusCode.INVALID_INPUT),
            cp.where(
                ~domain,
                int(WaveformStatusCode.OUTSIDE_DOMAIN),
                cp.where(
                    ~numerical,
                    int(WaveformStatusCode.NUMERICAL_FAILURE),
                    int(WaveformStatusCode.OK),
                ),
            ),
        ).astype(cp.int32, copy=False)
        return W01CarrierBatch(amplitude, phase, c2mrd, status, working)

    def evaluate_device(self, parameters: object) -> WaveformBatch:
        if not self._prepared:
            raise WaveformContractError("W01 backend must be prepared before evaluation")
        cp = self.cp
        matrix = self._matrix(parameters)
        working = self._canonicalize(matrix)
        batch = int(working.shape[0])
        finite, domain = self._validity(working)
        valid = finite & domain
        safe = cp.where(valid[:, None], working, self.safe_parameters[None, :])
        evaluated_plus, evaluated_cross = self._evaluate_valid(safe)
        numerical = cp.all(cp.isfinite(evaluated_plus), axis=1) & cp.all(
            cp.isfinite(evaluated_cross), axis=1
        )
        status = cp.where(
            ~finite,
            int(WaveformStatusCode.INVALID_INPUT),
            cp.where(
                ~domain,
                int(WaveformStatusCode.OUTSIDE_DOMAIN),
                cp.where(
                    ~numerical,
                    int(WaveformStatusCode.NUMERICAL_FAILURE),
                    int(WaveformStatusCode.OK),
                ),
            ),
        ).astype(cp.int32, copy=False)
        nan = cp.asarray(cp.nan + 1j * cp.nan, dtype=cp.complex128)
        plus = cp.where(valid[:, None], evaluated_plus, nan)
        cross = cp.where(valid[:, None], evaluated_cross, nan)
        return WaveformBatch(plus, cross, status, working)

    def close(self) -> None:
        for name in (
            "native_waveform",
            "postprocessor",
            "lal_c2mrd_kernel",
            "safe_parameters",
            "_bbhx_workspace",
            "frequency",
            "waveform_frequency",
        ):
            if hasattr(self, name):
                delattr(self, name)
        self._prepared = False
        self._capabilities = None


class W02PhenomHMNativeCudaBackend(WaveformBackend):
    """Strict-FP64 BBHx CUDA modes with fused general HM polarizations."""

    _MPC_SI = 3.0856775814913673e22
    _LAL_MTSUN_SI = 4.925490947641267e-6
    _BBHX_MTSUN_SI = 4.925491025873693e-6
    _EQUAL_MASS_FLOOR = 64.0 * np.finfo(np.float64).eps
    _AVAILABLE_MODES = ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3))
    _REQUIRED_PARAMETERS = (
        "mass1",
        "mass2",
        "chi1z",
        "chi2z",
        "distance",
        "coa_phase",
        "inclination",
        "delta_tc",
    )

    def __init__(self) -> None:
        self._prepared = False
        self._capabilities: dict[str, Any] | None = None

    def capabilities(self) -> dict[str, Any]:
        if self._capabilities is not None:
            return deepcopy(self._capabilities)
        return {
            "model": "IMRPhenomHM",
            "implementation_version": "bbhx-1.2.3-hm-lal-convention-fused-fp64-v2",
            "precision": {"real": "float64", "complex": "complex128"},
            "modes": [list(mode) for mode in self._AVAILABLE_MODES],
            "mode_output_available": True,
            "mode_output_index_policy": "negative_m_with_positive_frequency_support",
            "mode_frame": "source_orbital_L_aligned_frame",
            "polarization_representation": "source_frame_polarizations",
            "status_codes": deepcopy(STATUS_MEANINGS),
            "runtime_dependencies": {"bbhx_cuda": "1.2.3", "jax": False, "ripple": False},
            "prepared": False,
        }

    def prepare(
        self,
        science_spec: Mapping[str, Any],
        execution_context: Mapping[str, Any],
    ) -> None:
        if science_spec.get("model") != "IMRPhenomHM":
            raise UnsupportedWaveformOptionError("W02 backend only implements IMRPhenomHM")
        modes = tuple(tuple(int(value) for value in mode) for mode in science_spec.get("modes", ()))
        if not modes or len(set(modes)) != len(modes):
            raise UnsupportedWaveformOptionError("W02 requires a non-empty, duplicate-free mode set")
        unsupported = tuple(mode for mode in modes if mode not in self._AVAILABLE_MODES)
        if unsupported:
            raise UnsupportedWaveformOptionError(
                f"W02 backend does not implement modes {unsupported!r}"
            )
        if science_spec.get("precision") != "fp64":
            raise UnsupportedWaveformOptionError("W02 backend requires strict FP64")
        reference_hz = float(science_spec.get("reference_frequency_hz", 20.0))
        if not np.isfinite(reference_hz) or reference_hz <= 0.0:
            raise UnsupportedWaveformOptionError(
                "W02 backend requires a finite positive reference frequency"
            )
        parameter_names = tuple(
            str(name)
            for name in science_spec.get("parameter_names", self._REQUIRED_PARAMETERS)
        )
        missing = set(self._REQUIRED_PARAMETERS) - set(parameter_names)
        if missing or len(set(parameter_names)) != len(parameter_names):
            raise UnsupportedWaveformOptionError(
                f"W02 parameter axis is missing or duplicates {sorted(missing)!r}"
            )
        frequency = np.asarray(execution_context.get("frequency_hz"))
        if (
            frequency.dtype != np.float64
            or frequency.ndim != 1
            or not frequency.size
            or not np.all(np.isfinite(frequency))
            or np.any(frequency <= 0.0)
            or np.any(np.diff(frequency) <= 0.0)
        ):
            raise WaveformContractError(
                "W02 frequency_hz must be finite, increasing float64 [frequency]"
            )
        exact_reference = np.flatnonzero(frequency == reference_hz)
        if exact_reference.size == 1:
            waveform_frequency = frequency
            reference_index = int(exact_reference[0])
            data_offset = 0
        elif frequency[0] > reference_hz:
            waveform_frequency = np.concatenate(
                (np.asarray([reference_hz], dtype=np.float64), frequency)
            )
            reference_index = 0
            data_offset = 1
        else:
            raise WaveformContractError(
                "W02 frequency grid crosses the reference frequency without containing it"
            )

        try:
            import cupy as cp
            from ..gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
            preload_cuda_runtime()
            from bbhx.waveforms.phenomhm import PhenomHMAmpPhase
            from .phenomhm_cuda import LALPhenomDRingdownSpline, PhenomHMPostprocessor
        except ImportError as exc:
            raise ExecutionError(f"W02 native CUDA dependencies are unavailable: {exc}") from exc

        work_modes = modes if (2, 2) in modes else ((2, 2),) + modes
        self.cp = cp
        self.parameter_names = parameter_names
        self.parameter_index = {
            name: index for index, name in enumerate(self.parameter_names)
        }
        self.selected_modes = modes
        self.work_modes = work_modes
        self.reference_mode_index = work_modes.index((2, 2))
        self.frequency_host = frequency.copy()
        self.waveform_frequency_host = waveform_frequency.copy()
        self.frequency = cp.asarray(frequency)
        self.waveform_frequency = cp.asarray(waveform_frequency)
        self.reference_frequency_hz = reference_hz
        self.reference_frequency_index = reference_index
        self.data_offset = data_offset
        self.mode_ell = cp.asarray([mode[0] for mode in modes], dtype=cp.int32)
        self.mode_m = cp.asarray([mode[1] for mode in modes], dtype=cp.int32)
        self.work_mode_index = cp.asarray(
            [work_modes.index(mode) for mode in modes], dtype=cp.int32
        )
        self.native_waveform = PhenomHMAmpPhase(
            force_backend="cuda12x", run_phenomd=False
        )
        self.lal_phenomd_ringdown = LALPhenomDRingdownSpline(cp)
        self.native_waveform.backend.get_phenomd_ringdown_frequencies = (
            self.lal_phenomd_ringdown
        )

        def trusted_device_parameters(m1, m2, chi1z, chi2z):
            return tuple(
                cp.asarray(value, dtype=cp.float64)
                for value in (m1, m2, chi1z, chi2z)
            )

        self.native_waveform._sanity_check_params = trusted_device_parameters
        self.postprocessor = PhenomHMPostprocessor(cp)
        self._capabilities = {
            **self.capabilities(),
            "prepared": True,
            "selected_modes": [list(mode) for mode in modes],
            "work_modes": [list(mode) for mode in work_modes],
            "hidden_reference_mode": (2, 2) not in modes,
            "frequency_bins": int(frequency.size),
            "waveform_frequency_bins": int(waveform_frequency.size),
            "reference_frequency_hz": reference_hz,
            "parameter_names": list(parameter_names),
            "workspace": (
                "BBHx FP64 amplitudes/phases with the LAL 1003-point natural "
                "PhenomD QNM spline plus fused CUDA LAL-convention mode "
                "conversion or polarization synthesis"
            ),
        }
        self._prepared = True

    def _matrix(self, parameters: object):
        cp = self.cp
        if not isinstance(parameters, cp.ndarray):
            raise WaveformContractError("W02 parameters must already be a CuPy device array")
        if parameters.dtype != cp.float64:
            raise WaveformContractError("W02 parameters must already be float64")
        matrix = parameters[None, :] if parameters.ndim == 1 else parameters
        if matrix.ndim != 2 or matrix.shape[1] != len(self.parameter_names):
            raise WaveformContractError(
                f"W02 parameters must have shape [batch, {len(self.parameter_names)}]"
            )
        return matrix

    def _canonicalize(self, matrix):
        cp = self.cp
        working = matrix.copy()
        m1_index = self.parameter_index["mass1"]
        m2_index = self.parameter_index["mass2"]
        chi1_index = self.parameter_index["chi1z"]
        chi2_index = self.parameter_index["chi2z"]
        swap = working[:, m1_index] < working[:, m2_index]
        m1 = working[:, m1_index].copy()
        m2 = working[:, m2_index].copy()
        chi1 = working[:, chi1_index].copy()
        chi2 = working[:, chi2_index].copy()
        working[:, m1_index] = cp.where(swap, m2, m1)
        working[:, m2_index] = cp.where(swap, m1, m2)
        working[:, chi1_index] = cp.where(swap, chi2, chi1)
        working[:, chi2_index] = cp.where(swap, chi1, chi2)
        eta = (
            working[:, m1_index]
            * working[:, m2_index]
            / (working[:, m1_index] + working[:, m2_index]) ** 2
        )
        near_equal = 1.0 - 4.0 * eta <= self._EQUAL_MASS_FLOOR
        center = 0.5 * (working[:, m1_index] + working[:, m2_index])
        working[:, m1_index] = cp.where(near_equal, center, working[:, m1_index])
        working[:, m2_index] = cp.where(near_equal, center, working[:, m2_index])
        return working

    def _validity(self, working):
        cp = self.cp
        index = self.parameter_index
        finite = cp.all(cp.isfinite(working), axis=1)
        ratio = working[:, index["mass1"]] / working[:, index["mass2"]]
        domain = (
            (working[:, index["mass1"]] > 0.0)
            & (working[:, index["mass2"]] > 0.0)
            & (ratio <= 18.0)
            & (working[:, index["chi1z"]] >= -0.99)
            & (working[:, index["chi1z"]] <= 0.99)
            & (working[:, index["chi2z"]] >= -0.99)
            & (working[:, index["chi2z"]] <= 0.99)
            & (working[:, index["distance"]] > 0.0)
            & (working[:, index["inclination"]] >= 0.0)
            & (working[:, index["inclination"]] <= math.pi)
        )
        return finite, domain

    def _native_valid(self, working):
        from .phenomhm_cuda import phenomd_peak_time_terms

        cp = self.cp
        requested_batch = int(working.shape[0])
        padding = (-requested_batch) % 4
        padded = (
            cp.concatenate((working, cp.repeat(working[-1:], padding, axis=0)), axis=0)
            if padding
            else working
        )
        index = self.parameter_index
        m1 = padded[:, index["mass1"]]
        m2 = padded[:, index["mass2"]]
        chi1z = padded[:, index["chi1z"]]
        chi2z = padded[:, index["chi2z"]]
        batch = int(padded.shape[0])
        zeros = cp.zeros(batch, dtype=cp.float64)
        reference = cp.full(batch, self.reference_frequency_hz, dtype=cp.float64)
        mass_scale = self._LAL_MTSUN_SI / self._BBHX_MTSUN_SI
        self.native_waveform.run_wave(
            m1 * mass_scale,
            m2 * mass_scale,
            chi1z,
            chi2z,
            padded[:, index["distance"]] * self._MPC_SI,
            zeros,
            reference,
            zeros,
            length=self.waveform_frequency_host.size,
            freqs=self.waveform_frequency,
            modes=list(self.work_modes),
        )
        ringdown_shape = (batch, len(self.work_modes) + 1)
        fring = self.native_waveform.fringdown.reshape(ringdown_shape)[:, -1]
        fdamp = self.native_waveform.fdamp.reshape(ringdown_shape)[:, -1]
        f_peak, _, t0_bbhx, c2mrd = phenomd_peak_time_terms(
            m1, m2, chi1z, chi2z, fring, fdamp, xp=cp
        )
        arguments = (
            self.native_waveform.amp,
            self.native_waveform.phase,
            self.waveform_frequency,
            padded,
            f_peak,
            t0_bbhx,
            c2mrd,
            self.mode_ell,
            self.mode_m,
            self.work_mode_index,
        )
        keywords = {
            "reference_mode_index": self.reference_mode_index,
            "reference_frequency_index": self.reference_frequency_index,
            "mass1_index": index["mass1"],
            "mass2_index": index["mass2"],
            "coa_phase_index": index["coa_phase"],
            "reference_hz": self.reference_frequency_hz,
            "mtsun": self._LAL_MTSUN_SI,
        }
        return padded, requested_batch, arguments, keywords

    def _evaluate_valid_polarizations(self, working):
        padded, requested_batch, arguments, keywords = self._native_valid(working)
        plus, cross = self.postprocessor.polarizations(
            *arguments,
            inclination_index=self.parameter_index["inclination"],
            **keywords,
        )
        del padded
        return (
            plus[:requested_batch, self.data_offset :],
            cross[:requested_batch, self.data_offset :],
        )

    def _evaluate_valid_modes(self, working):
        padded, requested_batch, arguments, keywords = self._native_valid(working)
        modes = self.postprocessor.modes(*arguments, **keywords)
        del padded
        return modes[:requested_batch, :, self.data_offset :]

    def evaluate_device(self, parameters: object) -> WaveformBatch:
        if not self._prepared:
            raise WaveformContractError("W02 backend must be prepared before evaluation")
        cp = self.cp
        matrix = self._matrix(parameters)
        working = self._canonicalize(matrix)
        batch = int(working.shape[0])
        bins = int(self.frequency_host.size)
        status = cp.full(batch, int(WaveformStatusCode.OK), dtype=cp.int32)
        plus = cp.full((batch, bins), cp.nan + 1j * cp.nan, dtype=cp.complex128)
        cross = cp.full_like(plus, cp.nan + 1j * cp.nan)
        finite, domain = self._validity(working)
        status[~finite] = int(WaveformStatusCode.INVALID_INPUT)
        status[finite & ~domain] = int(WaveformStatusCode.OUTSIDE_DOMAIN)
        valid = finite & domain
        if bool(cp.any(valid)):
            indices = cp.flatnonzero(valid)
            valid_plus, valid_cross = self._evaluate_valid_polarizations(working[indices])
            numerical = cp.all(cp.isfinite(valid_plus), axis=1) & cp.all(
                cp.isfinite(valid_cross), axis=1
            )
            plus[indices] = valid_plus
            cross[indices] = valid_cross
            if bool(cp.any(~numerical)):
                status[indices[~numerical]] = int(WaveformStatusCode.NUMERICAL_FAILURE)
        return WaveformBatch(plus, cross, status, working)

    def evaluate_modes_device(self, parameters: object) -> ModeBatch:
        if not self._prepared:
            raise WaveformContractError("W02 backend must be prepared before evaluation")
        cp = self.cp
        matrix = self._matrix(parameters)
        working = self._canonicalize(matrix)
        batch = int(working.shape[0])
        bins = int(self.frequency_host.size)
        status = cp.full(batch, int(WaveformStatusCode.OK), dtype=cp.int32)
        modes = cp.full(
            (batch, len(self.selected_modes), bins),
            cp.nan + 1j * cp.nan,
            dtype=cp.complex128,
        )
        finite, domain = self._validity(working)
        status[~finite] = int(WaveformStatusCode.INVALID_INPUT)
        status[finite & ~domain] = int(WaveformStatusCode.OUTSIDE_DOMAIN)
        valid = finite & domain
        if bool(cp.any(valid)):
            indices = cp.flatnonzero(valid)
            valid_modes = self._evaluate_valid_modes(working[indices])
            numerical = cp.all(cp.isfinite(valid_modes), axis=(1, 2))
            modes[indices] = valid_modes
            if bool(cp.any(~numerical)):
                status[indices[~numerical]] = int(WaveformStatusCode.NUMERICAL_FAILURE)
        return ModeBatch(
            modes,
            status,
            tuple((ell, -mm) for ell, mm in self.selected_modes),
            "source_orbital_L_aligned_frame",
            (
                "LAL_full_frequency_convention_positive_f_negative_m_support; "
                "paired_positive_m_negative_f_by_equatorial_symmetry"
            ),
        )

    def close(self) -> None:
        for name in (
            "native_waveform",
            "lal_phenomd_ringdown",
            "postprocessor",
            "frequency",
            "waveform_frequency",
            "mode_ell",
            "mode_m",
            "work_mode_index",
        ):
            if hasattr(self, name):
                delattr(self, name)
        self._prepared = False
        self._capabilities = None
