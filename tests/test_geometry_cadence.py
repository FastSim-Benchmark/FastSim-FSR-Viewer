"""Real FSR fixtures with independent render and geometry sample clocks."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import pytest
from fastsim_recording_format import (
    RENDER_STATE_PAYLOAD_CODEC,
    FSRGeometryTransform,
    FSRGeometryTransformSnapshot,
    FSRRenderStateFrame,
    FSRRigidRenderState,
    FSRWriter,
    encode_render_state_payload,
)

from fastsim_fsr_viewer import FSRDocument, ViewerLimitError, ViewerLimits


def snapshot(generation: int, tick: int, x: float) -> FSRGeometryTransformSnapshot:
    return FSRGeometryTransformSnapshot(
        run_id="cadence-fixture",
        generation=generation,
        sim_tick=tick,
        sim_time_s=tick / 30,
        sequence=tick + 1,
        world_frame_id="world.dynamic",
        transform_revision=tick + 1,
        transforms=(FSRGeometryTransform("geometry.box", (x, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),),
    )


def write_case(
    path: Path,
    rows: list[tuple[int, int, FSRGeometryTransformSnapshot | None, bool]],
    *, compact: bool = False,
) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(
            {"schema": "fastsim-run-manifest/1", "run_id": "cadence-fixture", "plan_digest": "1" * 64,
             **({"source_data": {"schema": "fastsim-replay-source-data/1", "timeline": "compact",
                                  "payload_clock": "source"}} if compact else {})}
        )
        writer.define_schema("fastsim-render-state-frame/1", {"schema": "fastsim-render-state-frame/1"})
        writer.define_stream(
            "render.state",
            "fastsim-render-state-frame/1",
            required=False,
            media_type="application/octet-stream",
            payload_codec=RENDER_STATE_PAYLOAD_CODEC,
            attributes={"kind": "render.state"},
        )
        writer.write_asset(
            "scene.geometry.index",
            media_type="application/vnd.fastsim.scene-geometry+json",
            payload_codec="fastsim-scene-geometry-zlib-json-v1",
            attributes={"schema": "fastsim-scene-geometry/1"},
            payload=zlib.compress(
                json.dumps(
                    {
                        "schema": "fastsim-scene-geometry/1",
                        "initial_transform": {"world_frame_id": "world.initial"},
                        "entries": [
                            {
                                "geometry_id": "geometry.box",
                                "initial_world_pose": {"xyz_m": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                            }
                        ],
                    }
                ).encode()
            ),
        )
        rigid = FSRRigidRenderState(
            "objects.box", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        )
        for sequence, (generation, tick, geometry, render) in enumerate(rows, start=1):
            writer.write_record(
                "render.state",
                record_sequence=sequence,
                source_sequence=sequence,
                generation=generation,
                tick=tick,
                sim_time_s=tick / 30,
                payload=encode_render_state_payload(FSRRenderStateFrame((), (rigid,) if render else (), (), geometry)),
            )
        writer.finalize(
            completion={"status": "succeeded", "reason_code": "MISSION_SUCCEEDED"},
            last_record_sequence=len(rows),
            primary_integrity="complete",
            command_replayable=False,
        )
    return path


@pytest.fixture
def interleaved(tmp_path: Path) -> Path:
    return write_case(
        tmp_path / "interleaved.fsr",
        [
            (1, 0, None, True),
            (1, 1, snapshot(1, 1, 1.0), False),  # Geometry-only sample.
            (1, 1, None, True),  # Later render at the same tick.
            (1, 2, None, True),
            (1, 3, snapshot(1, 3, 3.0), True),  # Both channels are due.
            (1, 4, None, True),
            (1, 5, snapshot(1, 7, 7.0), False),  # Async geometry sampled ahead of the callback.
            (1, 6, snapshot(2, 0, 99.0), False),  # Async capture crossed a generation barrier.
            (1, 8, None, True),
            (2, 0, None, True),
            (2, 1, snapshot(2, 1, 21.0), False),
            (2, 2, None, True),
        ],
    )


@pytest.mark.parametrize(
    ("generation", "tick", "sample_tick", "x"),
    [(1, 1, 1, 1.0), (1, 2, 1, 1.0), (1, 4, 3, 3.0), (1, 6, 3, 3.0), (1, 8, 7, 7.0), (2, 2, 1, 21.0)],
)
def test_geometry_uses_last_actual_same_generation_sample(interleaved, generation, tick, sample_tick, x):
    with FSRDocument.open(interleaved) as document:
        result = document.geometry_frame(generation=generation, tick=tick)
    assert result["transforms"][0]["position_m"] == [x, 0.0, 0.0]
    assert result["generation"] == generation
    assert result["sim_tick"] == sample_tick
    assert result["sim_time_s"] == sample_tick / 30
    assert result["transform_revision"] == sample_tick + 1


@pytest.mark.parametrize(("generation", "tick"), [(0, 99), (1, 0), (2, 0), (3, 99)])
def test_no_future_or_other_generation_geometry_is_borrowed(interleaved, generation, tick):
    with FSRDocument.open(interleaved) as document:
        result = document.geometry_frame(generation=generation, tick=tick)
    assert result["transforms"][0]["position_m"] == [0.0, 0.0, 0.0]
    assert result["sim_time_s"] is None
    assert result["transform_revision"] is None


def test_geometry_backward_seeks_do_not_reuse_later_snapshot(interleaved):
    with FSRDocument.open(interleaved) as document:
        for generation, tick, x in [(2, 2, 21.0), (1, 8, 7.0), (1, 2, 1.0), (2, 0, 0.0), (1, 4, 3.0)]:
            assert document.geometry_frame(generation=generation, tick=tick)["transforms"][0]["position_m"][0] == x


def test_geometry_search_is_lazy_and_stops_at_first_eligible_snapshot(interleaved, monkeypatch):
    with FSRDocument.open(interleaved) as document:
        assert document._typed_reader is None
        decoded_ticks = []
        decode_ref = document._decode_ref

        def decode(ref):
            decoded_ticks.append((ref.generation, ref.tick))
            return decode_ref(ref)

        monkeypatch.setattr(document, "_decode_ref", decode)
        document.geometry_frame(generation=1, tick=2)
        assert decoded_ticks == [(1, 2), (1, 1), (1, 1)]


def test_geometry_search_limit_fails_explicitly_instead_of_displaying_initial_pose(interleaved):
    with (
        FSRDocument.open(interleaved, limits=ViewerLimits(max_decode_records=2)) as document,
        pytest.raises(ViewerLimitError, match="geometry snapshot search"),
    ):
        document.geometry_frame(generation=1, tick=2)
    with FSRDocument.open(interleaved, limits=ViewerLimits(max_decode_records=3)) as document:
        assert document.geometry_frame(generation=1, tick=2)["sim_tick"] == 1


def test_compact_geometry_preview_uses_output_envelope_not_source_payload(tmp_path: Path) -> None:
    path = write_case(tmp_path / "compact-geometry.fsr",
                      [(1, 0, snapshot(8, 2112, 12.0), True)], compact=True)
    with FSRDocument.open(path) as document:
        result = document.geometry_frame(generation=1, tick=0)
    assert (result["generation"], result["sim_tick"], result["sim_time_s"]) == (1, 0, 0.0)
    assert result["transforms"][0]["position_m"][0] == 12.0
