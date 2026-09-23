"""Resolve a validated document borrowed from a session-owned lease."""

from ..document import FSRDocument


def resolve_training_document(document: object) -> FSRDocument:
    """Borrow, never close or take ownership of, a validated FSR document.

    Session adapters may implement ``borrow_fsr_document()``. The adapter must
    retain its lease until every asynchronous operation completes, including
    cancellation during session shutdown. Only an actual FSRDocument is accepted;
    arbitrary objects exposing some document methods are not sufficient.
    """
    if isinstance(document, FSRDocument):
        return document
    borrow = getattr(document, "borrow_fsr_document", None)
    if callable(borrow):
        borrowed = borrow()
        if isinstance(borrowed, FSRDocument):
            return borrowed
    raise TypeError("document must be an FSRDocument or an active explicit FSR document lease")
