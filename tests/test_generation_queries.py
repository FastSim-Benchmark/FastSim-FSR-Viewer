"""Queries must not present a different episode as the selected generation."""

from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument

from ._fixture import write_fixture


@pytest.mark.parametrize(("generation", "mode"), [(0, "at_or_after"), (2, "at_or_before")])
@pytest.mark.parametrize("clock", [{"tick": 0}, {"sim_time_s": 0.0}, {}])
def test_camera_query_does_not_cross_generation(tmp_path: Path, generation, mode, clock) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document, pytest.raises(KeyError):
        document.camera_frame("overview", generation=generation, mode=mode, **clock)


def test_camera_nearest_sample_remains_available_within_generation(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        _, metadata = document.camera_frame("overview", generation=1, tick=99)
        assert metadata["generation"] == 1
        assert metadata["tick"] == 2


def test_entity_state_does_not_cross_generation(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        result = document.entity_state("cameras.overview", generation=2, tick=0)
        assert result["values"] == []
