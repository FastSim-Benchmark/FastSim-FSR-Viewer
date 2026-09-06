"""Queries must not present a different episode as the selected generation."""

from pathlib import Path

import pytest
from fastsim_recording_format import FSRReader, FSRWriter

from fastsim_fsr_viewer import FSRDocument, ViewerInputError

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


@pytest.mark.parametrize("declaration_generation", [1, 2])
def test_calibration_declaration_is_resolved_only_in_the_rgb_generation(tmp_path: Path, declaration_generation) -> None:
    original = write_fixture(tmp_path / "source.fsr")
    target = tmp_path / "reset-camera.fsr"
    with original.open("rb") as source, target.open("w+b") as destination:
        reader = FSRReader(source)
        writer = FSRWriter(destination)
        writer.write_manifest(reader.manifest)
        cameras = {key: stream for key, stream in reader.streams.items() if key.startswith("cameras.")}
        for stream in cameras.values():
            writer.define_schema(stream.record_schema_id, {"schema": stream.record_schema_id})
            writer.define_stream(stream.stream_id, stream.record_schema_id, required=False,
                                 media_type=stream.media_type, payload_codec=stream.payload_codec,
                                 attributes=stream.attributes)
        selected = [ref for ref in reader.records() if ref.stream_id in cameras]
        def generation_for(ref):
            return 1 if ref.tick == 0 else (
                declaration_generation if ref.stream_id.endswith("intrinsics") else 2
            )

        # Keep the file's global generation order valid even when an old
        # declaration is deliberately the only one available for new RGB.
        selected.sort(key=lambda ref: (generation_for(ref), ref.record_sequence))
        for sequence, ref in enumerate(selected, 1):
            metadata, data = reader.read_record(ref)
            writer.write_record(ref.stream_id, record_sequence=sequence, source_sequence=ref.source_sequence,
                                generation=generation_for(ref), tick=ref.tick, sim_time_s=ref.sim_time_s,
                                attributes=metadata["attributes"], payload=data)
        writer.finalize(completion={"status": "succeeded"}, last_record_sequence=len(selected))
    with FSRDocument.open(target) as document:
        if declaration_generation == 1:
            with pytest.raises(ViewerInputError, match="no intrinsics declaration"):
                document.camera_calibration("overview", generation=2, tick=2)
        else:
            assert document.camera_calibration("overview", generation=2, tick=2)["generation"] == 2
