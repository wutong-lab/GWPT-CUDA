"""Generate compact-binary waveforms and infer binary black hole parameters."""

__version__ = "1.2.0rc5"
from .api import inject, polarizations, preview, run, template

__all__ = ["inject", "polarizations", "preview", "run", "template", "__version__"]
