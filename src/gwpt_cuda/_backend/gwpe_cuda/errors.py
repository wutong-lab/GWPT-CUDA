"""Public exception hierarchy for :mod:`gwpe_cuda`."""


class GWPEError(Exception):
    """Base class for user-facing GWPE failures."""


class ConfigurationError(GWPEError, ValueError):
    """Raised when an analysis configuration violates schema v2."""


class ExecutionUnavailableError(GWPEError, RuntimeError):
    """Raised when an unvalidated execution path is requested."""


class ExecutionError(GWPEError, RuntimeError):
    """Raised when an accepted dispatch fails before producing a valid Result."""
