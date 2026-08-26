"""Public API for the standalone FastSim FSR Viewer."""

from .document import FSRDocument
from .errors import ViewerError, ViewerExportError, ViewerInputError, ViewerLimitError, ViewerStateError
from .model import RangeQuery, ViewerLimits

__all__ = (
    "FSRDocument",
    "RangeQuery",
    "ViewerError",
    "ViewerExportError",
    "ViewerInputError",
    "ViewerLimitError",
    "ViewerLimits",
    "ViewerStateError",
)

__version__ = "0.1.0a11"
