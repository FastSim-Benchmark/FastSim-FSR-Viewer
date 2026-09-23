from __future__ import annotations

import pytest

from fastsim_fsr_viewer.training.document import resolve_training_document


@pytest.mark.parametrize('value', [None, object(), {'document': object()}])
def test_training_document_rejects_implicit_duck_typing(value: object) -> None:
    with pytest.raises(TypeError, match='FSRDocument'):
        resolve_training_document(value)


def test_training_document_rejects_invalid_explicit_borrow() -> None:
    class InvalidLease:
        def borrow_fsr_document(self) -> object:
            return object()

    with pytest.raises(TypeError, match='FSRDocument'):
        resolve_training_document(InvalidLease())


def test_finalized_document_reports_actual_validation_scope(tmp_path) -> None:
    from fastsim_fsr_viewer import FSRDocument
    from ._fixture import write_fixture
    with FSRDocument.open(write_fixture(tmp_path / 'indexed.fsr'), validation='finalized') as document:
        integrity = document.inspect(gap_detail_limit=0)['integrity']
        assert integrity['validation_scope'] == 'finalized'
        assert integrity['validated'] is False
