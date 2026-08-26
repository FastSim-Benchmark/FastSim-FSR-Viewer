"""Viewer-specific errors with safe, user-facing messages."""


class ViewerError(Exception):
    """Base class for expected Viewer failures."""


class ViewerInputError(ViewerError):
    """The selected input cannot be opened or validated safely."""


class ViewerLimitError(ViewerError):
    """A request exceeds a configured resource bound."""


class ViewerExportError(ViewerError):
    """A bounded export could not be produced."""


class ViewerStateError(ViewerError):
    """An operation was attempted after the document or server closed."""

