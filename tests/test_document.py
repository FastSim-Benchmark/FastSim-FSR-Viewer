from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
from fastsim_recording_format import FSRCodecError, FSRReader, FSRTypedReader

from fastsim_fsr_viewer import (
    FSRDocument,
    RangeQuery,
    ViewerInputError,
    ViewerLimits,
    ViewerStateError,
)
from fastsim_fsr_viewer.cache import PreparedFrameCache, PreparedFrameCacheError
from fastsim_fsr_viewer.document import (
    _decimate_comparison_samples,
    _decode_embedded_numeric,
    _joint_axis,
    _joint_position_observation_field,
    _joint_position_observation_unit,
    _observation_axis_label,
    _observation_semantic,
)

from ._fixture import (
    COMPRESSED_RGB_FAILURES,
    DIGEST_A,
    DIGEST_B,
    focal_from_horizontal_fov,
    write_bulk_observation_fixture,
    write_fixture,
    write_gap_only_fixture,
)


def test_inspect_validates_without_typed_payload_decode(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        summary = document.inspect()
        assert summary["integrity"]["validated"] is True
        assert summary["integrity"]["binary_version"] == [1, 2]
        assert summary["integrity"]["integrity_profile"] == "structural-validation"
        assert summary["integrity"]["content_sha256"] is None
        assert summary["integrity"]["primary_integrity"] == "degraded"
        assert summary["integrity"]["command_replayable"] is True
        assert summary["counts"]["gaps"] == 1
        assert summary["gaps"]["details"][0]["reason"] == "drop_oldest"
        streams = {item["stream_id"]: item for item in summary["streams"]}
        assert streams["cameras.overview.rgb"]["record_count"] == 2
        assert streams["observations.numeric"]["gap_count"] == 1
        assert streams["observations.numeric"]["kind"] == "observation"
        assert streams["observations.numeric"]["payload_codec"] == "fastsim-observation-json-v1"
        assert streams["control.applied"]["kind"] == "control.applied"
        assert streams["control.applied"]["payload_codec"] == "fastsim-applied-control-frame-json-v1"
        assert streams["control.results"]["kind"] == "control.results"
        assert document._typed_reader is None  # noqa: SLF001 - proves the lazy boundary


def test_geometry_is_explicitly_absent_by_default(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        summary = document.geometry_summary()
        assert summary == {
            "available": False,
            "configuration_path": "plugins.record.config.streams.geometry.enabled",
            "message": (
                "This FSR does not contain 3D geometry. Enable "
                "plugins.record.config.streams.geometry.enabled to record it."
            ),
            "schema": "fastsim-fsr-viewer-geometry-summary/1",
        }
        with pytest.raises(KeyError):
            document.geometry_index()


def test_geometry_index_resource_and_initial_frame_are_simulator_free(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "geometry.fsr", geometry=True)) as document:
        summary = document.geometry_summary()
        assert summary["available"] is True
        assert summary["entry_count"] == 2
        index = document.geometry_index()
        assert index["schema"] == "fastsim-scene-geometry/1"
        triangle = next(item for item in index["entries"] if item["geometry_id"] == "geometry.triangle")
        asset_id = triangle["resource"]["chunks"][0]["asset_id"]
        payload, attributes = document.geometry_asset(asset_id)
        assert len(payload) == attributes["raw_length"] == triangle["resource"]["byte_size"]
        frame = document.geometry_frame(generation=1, tick=2)
        poses = {item["geometry_id"]: item for item in frame["transforms"]}
        assert poses["geometry.box"]["position_m"] == [0.75, 0.0, 0.5]
        assert poses["geometry.triangle"]["position_m"] == [1.5, 0.0, 0.0]
        assert frame["transform_revision"] == 2
        assert frame["world_frame_id"] == "world.dynamic"


@pytest.mark.parametrize(
    ("integrity", "binary_version", "profile", "has_content_digest"),
    (
        ("fast", [1, 1], "fast-frame-sha256", False),
        ("strong", [1, 0], "strong-sha256-inventory", True),
    ),
)
def test_legacy_digest_profiles_remain_readable(
    tmp_path: Path,
    integrity: Literal["fast", "strong"],
    binary_version: list[int],
    profile: str,
    has_content_digest: bool,
) -> None:
    source = write_fixture(tmp_path / f"{integrity}.fsr", integrity=integrity)
    with FSRDocument.open(source) as document:
        summary = document.inspect()
        frame, metadata = document.camera_frame("overview", generation=1, tick=2, mode="exact")

    assert summary["integrity"]["binary_version"] == binary_version
    assert summary["integrity"]["integrity_profile"] == profile
    assert isinstance(summary["integrity"]["content_sha256"], str) is has_content_digest
    assert frame.startswith(b"\x89PNG")
    assert metadata["tick"] == 2


def test_structural_recording_keeps_explicit_whole_file_identity_available(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "structural.fsr")
    with FSRDocument.open(source) as document:
        assert document.inspect()["integrity"]["content_sha256"] is None
        first = document.file_sha256
        second = document.file_sha256

    assert first == second
    assert len(first) == 64
    assert first == first.lower()


def test_manifest_accessor_does_not_scan_stream_summaries(tmp_path: Path, monkeypatch) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        monkeypatch.setattr(
            document,
            "stream_summaries",
            lambda: (_ for _ in ()).throw(AssertionError("stream indexes were scanned")),
        )
        manifest = document.manifest()
        assert manifest["run_id"] == "viewer-fixture"


@pytest.mark.parametrize(("count", "has_more"), ((2, False), (3, True)))
def test_record_ref_page_distinguishes_exact_cap_from_cap_plus_one(
    tmp_path: Path,
    count: int,
    has_more: bool,
) -> None:
    source = write_bulk_observation_fixture(tmp_path / f"records-{count}.fsr", count=count, value_bytes=1)
    limits = ViewerLimits(max_export_records=2)
    with FSRDocument.open(source, limits=limits) as document:
        page = document.record_ref_page("observations.bulk", limit=2)
        compatible = document.record_refs("observations.bulk", limit=2)

    assert [ref.tick for ref in page.items] == [0, 1]
    assert page.has_more is has_more
    assert compatible == page.items


def test_record_ref_page_has_more_applies_after_query_filtering(tmp_path: Path) -> None:
    source = write_bulk_observation_fixture(tmp_path / "records-filtered.fsr", count=3, value_bytes=1)
    with FSRDocument.open(source, limits=ViewerLimits(max_export_records=2)) as document:
        page = document.record_ref_page(
            "observations.bulk",
            query=RangeQuery(generation=1, start_tick=1, end_tick=2),
            limit=2,
        )

    assert [ref.tick for ref in page.items] == [1, 2]
    assert page.has_more is False


def test_timeline_is_globally_ordered_filtered_and_cursor_paginated(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        page = document.timeline(query=RangeQuery(generation=1, start_tick=1, end_tick=2), limit=4)
        sequences = [item["record_sequence"] for item in page["items"]]
        assert sequences == sorted(sequences)
        assert page["has_more"] is True
        following = document.timeline(
            query=RangeQuery(generation=1, start_tick=1, end_tick=2, after_record_sequence=sequences[-1]),
            limit=20,
        )
        assert all(item["record_sequence"] > sequences[-1] for item in following["items"])
        assert any(item["kind"] == "gap" for item in page["items"] + following["items"])


def test_timeline_accepts_inclusive_record_sequence_bounds(tmp_path: Path) -> None:
    query = RangeQuery(start_record_sequence=6, end_record_sequence=10)
    assert query.contains(1, 0, 0.0, 6)
    assert query.contains(99, 999, None, 10)
    assert not query.contains(1, 0, 0.0, 5)
    assert not query.contains(1, 0, 0.0, 11)
    with pytest.raises(ValueError, match="start_record_sequence"):
        RangeQuery(start_record_sequence=10, end_record_sequence=6)

    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        page = document.timeline(query=query, limit=20)
    assert [item["record_sequence"] for item in page["items"]] == [6, 7, 8, 9, 10]
    assert page["has_more"] is False


def test_timeline_overview_is_bounded_but_spans_the_complete_long_recording_domain(tmp_path: Path) -> None:
    count = 2_501
    source = write_bulk_observation_fixture(tmp_path / "long.fsr", count=count, value_bytes=1)
    with FSRDocument.open(source) as document:
        overview = document.timeline_overview(
            stream_ids=("observations.bulk",),
            points_per_stream=31,
            include_gaps=False,
        )
        assert document._typed_reader is None  # noqa: SLF001 - overview must stay on the immutable index

    assert overview["schema"] == "fastsim-fsr-viewer-timeline-overview/1"
    assert overview["source_record_count"] == count
    assert overview["sampled"] is True
    assert len(overview["items"]) == 31
    sequences = [item["record_sequence"] for item in overview["items"]]
    assert sequences == sorted(sequences)
    assert sequences[0] == 1 and sequences[-1] == count
    assert overview["domain"] == {
        "first_record_sequence": 1,
        "last_record_sequence": count,
        "min_sim_time_s": 0.0,
        "max_sim_time_s": pytest.approx((count - 1) / 60),
        "frame_count": count,
        "simulation_duration_s": pytest.approx((count - 1) / 60),
        "generations": [
            {
                "generation": 1,
                "min_tick": 0,
                "max_tick": count - 1,
                "min_sim_time_s": 0.0,
                "max_sim_time_s": pytest.approx((count - 1) / 60),
                "offset": 0,
                "time_offset_s": 0.0,
            }
        ],
    }


def test_timeline_overview_domain_includes_the_complete_gap_interval(tmp_path: Path) -> None:
    with FSRDocument.open(write_gap_only_fixture(tmp_path / "gap-only.fsr")) as document:
        domain = document.timeline_overview()["domain"]

    assert domain["first_record_sequence"] == 1
    assert domain["last_record_sequence"] == 3
    assert domain["frame_count"] == 3
    assert domain["generations"] == [
        {
            "generation": 1,
            "min_tick": 10,
            "max_tick": 12,
            "min_sim_time_s": None,
            "max_sim_time_s": None,
            "offset": 0,
            "time_offset_s": 0.0,
        }
    ]


def test_typed_numeric_control_lifecycle_and_record_reads(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        series = document.numeric_series("observations.numeric", field="values.robot.joint_position")
        assert series["samples"][0]["value"] == [0.1, 0.2, 0.3]
        authored = next(item for item in document.timeline(stream_ids=("control.authored",))["items"])
        value = document.record("control.authored", authored["record_sequence"])
        assert value["value"]["chunk_id"] == "c1"
        lifecycle = document.decoded_range("run.lifecycle")
        assert [item.decoded["event_kind"] for item in lifecycle] == ["started", "terminal_semantic_cut"]


def test_comparison_lod_preserves_error_extrema_and_invalid_numeric_shape_is_safe() -> None:
    samples = [
        {"generation": 1, "tick": tick, "measured": float(tick), "target": 0.0, "error": float(tick)}
        for tick in range(20)
    ]
    samples[9]["error"] = -99.0
    samples[10]["measured"] = 99.0
    result = _decimate_comparison_samples(samples, pixels=2)
    assert any(item["error"] == -99.0 for item in result)
    assert any(item["measured"] == 99.0 for item in result)
    assert [item["tick"] for item in result] == sorted(item["tick"] for item in result)
    assert _decode_embedded_numeric({"data": "", "dtype": "float64", "shape": ["bad"]}) == {
        "data": "",
        "dtype": "float64",
        "shape": ["bad"],
    }


def test_manifest_axis_lookup_is_dynamic_for_multiple_non_panda_robots() -> None:
    manifest = {
        "control_targets": [
            {
                "entity_id": "robots.alpha",
                "command_spaces": [
                    {"command_space_id": "joint.position@1", "axes": [{"name": "alpha_shoulder", "units": ["rad"]}]}
                ],
            },
            {
                "entity_id": "robots.beta",
                "command_spaces": [
                    {"command_space_id": "joint.position@1", "axes": [{"name": "beta_wrist", "units": ["rad"]}]}
                ],
            },
        ]
    }
    assert _joint_axis(manifest, "robots.alpha", "alpha_shoulder") == (0, "rad")
    assert _joint_axis(manifest, "robots.beta", "beta_wrist") == (0, "rad")
    assert _observation_axis_label("robot.joint_position", 0, manifest["control_targets"]) == "alpha_shoulder"


def test_per_axis_joint_observation_is_exposed_with_its_control_axis() -> None:
    descriptor = {
        "entity_id": "robots.g2",
        "key": "robot.joint_position.idx61_arm_r_joint1",
        "provenance": {"joint_name": "idx61_arm_r_joint1"},
    }
    manifest = {"observations": [descriptor]}

    assert _observation_semantic(descriptor["key"]) == "robot.joint_position"
    assert (
        _observation_axis_label(descriptor["key"], 0, (), descriptor=descriptor)
        == "idx61_arm_r_joint1"
    )
    assert _joint_position_observation_field(
        manifest,
        "robots.g2",
        "idx61_arm_r_joint1",
        aggregate_component=12,
    ) == "observation:robot.joint_position.idx61_arm_r_joint1:0"
    descriptor["unit"] = "rad"
    assert _joint_position_observation_unit(manifest, "robots.g2", "idx61_arm_r_joint1") == "rad"


def test_joint_observation_field_keeps_aggregate_layout_compatibility() -> None:
    manifest = {
        "observations": [
            {"entity_id": "robots.arm", "key": "robot.joint_position"},
        ]
    }

    assert _joint_position_observation_field(
        manifest,
        "robots.arm",
        "wrist",
        aggregate_component=2,
    ) == "observation:robot.joint_position:2"


def test_camera_frame_and_dynamic_record_level_calibration(tmp_path: Path) -> None:
    with FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document:
        cameras = document.camera_summaries()
        assert cameras[0]["camera"] == "overview"
        assert cameras[0]["initial_calibration_digest"] == DIGEST_A
        png, frame = document.camera_frame("overview", generation=1, tick=2, mode="exact")
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert frame["generation"] == 1 and frame["tick"] == 2
        calibration = document.camera_calibration("overview", generation=1, tick=2)
        assert calibration["calibration_digest"] == DIGEST_B
        assert calibration["profile"]["horizontal_fov_degrees"] == 65.0
        assert calibration["intrinsics"][0] == pytest.approx(focal_from_horizontal_fov(320, 65.0))
        assert calibration["translation"] == pytest.approx([2.2, -2.2, 1.6])


@pytest.mark.parametrize("encoding", ("jpeg", "png"))
def test_camera_frame_transparently_decodes_compressed_rgb(tmp_path: Path, encoding: str) -> None:
    with FSRDocument.open(write_fixture(tmp_path / f"{encoding}.fsr", rgb_encoding=encoding)) as document:
        png, frame = document.camera_frame("overview", generation=1, tick=2, mode="exact")

    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert frame["generation"] == 1
    assert frame["tick"] == 2


@pytest.mark.parametrize("encoding", ("jpeg", "png"))
@pytest.mark.parametrize(("defect", "codec_detail"), COMPRESSED_RGB_FAILURES)
def test_compressed_camera_decode_errors_are_viewer_input_errors_at_the_document_boundary(
    tmp_path: Path,
    encoding: str,
    defect: str,
    codec_detail: str,
) -> None:
    source = write_fixture(
        tmp_path / f"{encoding}-{defect}.fsr",
        rgb_encoding=encoding,
        rgb_defect=defect,
    )
    with (
        FSRDocument.open(source) as document,
        pytest.raises(ViewerInputError, match="typed payload could not be decoded safely") as caught,
    ):
        document.camera_frame("overview", generation=1, tick=2, mode="exact")

    assert isinstance(caught.value.__cause__, FSRCodecError)
    assert codec_detail in str(caught.value.__cause__)


def test_typed_camera_read_reuses_the_single_validated_format_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    calls = 0
    original = FSRReader.__init__

    def counted(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        original(self, *args, **kwargs)

    monkeypatch.setattr(FSRReader, "__init__", counted)
    with FSRDocument.open(source) as document:
        document.camera_frame("overview", generation=1, tick=2, mode="exact")
    assert calls == 1


def test_prepared_camera_cache_is_persistent_and_bypasses_payload_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    cache = PreparedFrameCache(tmp_path / "cache")
    with FSRDocument.open(source) as document:
        first = document.prepare_frame_cache(cache, workers=2)
        expected_png, expected_metadata = document.camera_frame("overview", generation=1, tick=2, mode="exact")
    assert first["generated_entries"] == 2
    assert first["reused"] is False

    with FSRDocument.open(source) as document:
        second = document.prepare_frame_cache(cache, workers=2)

        def forbidden_read(self, ref):
            del self, ref
            raise AssertionError("prepared camera frame must not decode the raw FSR payload")

        monkeypatch.setattr(FSRTypedReader, "read", forbidden_read)
        actual_png, actual_metadata = document.camera_frame("overview", generation=1, tick=2, mode="exact")
    assert second["generated_entries"] == 0
    assert second["reused"] is True
    assert actual_png == expected_png
    assert actual_metadata == expected_metadata


def test_prepared_camera_inventory_fails_before_writes_when_namespace_budget_is_impossible(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    with (
        FSRDocument.open(write_fixture(tmp_path / "run.fsr")) as document,
        pytest.raises(PreparedFrameCacheError, match="inventory cannot fit"),
    ):
        document.prepare_frame_cache(cache, workers=1, max_namespace_bytes=127)

    assert cache.stats().namespace_count == 0


def test_camera_calibration_fails_closed_when_same_tick_extrinsics_are_missing(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "missing-pose.fsr", omit_second_pose=True)
    with FSRDocument.open(source) as document, pytest.raises(ViewerInputError, match="committed tick"):
        document.camera_calibration("overview", generation=1, tick=2)


@pytest.mark.parametrize(
    ("overrides", "focal", "message"),
    (
        ({"calibration_digest": DIGEST_A}, None, "profile digest"),
        ({"width_px": 321}, None, "dimensions"),
        ({"projection_model": "orthographic"}, None, "projection_model"),
        ({"pixel_convention": "corner"}, None, "pixel_convention"),
        ({"optical_frame_convention": "opengl"}, None, "optical_frame_convention"),
        ({}, 100.0, "horizontal field of view"),
    ),
)
def test_camera_calibration_profile_and_intrinsics_must_be_internally_consistent(
    tmp_path: Path,
    overrides: dict[str, object],
    focal: float | None,
    message: str,
) -> None:
    source = write_fixture(
        tmp_path / "bad-calibration.fsr",
        second_profile_overrides=overrides,
        second_focal_override=focal,
    )
    with FSRDocument.open(source) as document, pytest.raises(ViewerInputError, match=message):
        document.camera_calibration("overview", generation=1, tick=2)


def test_corruption_symlink_and_use_after_close_fail_closed(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    link = tmp_path / "link.fsr"
    link.symlink_to(source)
    with pytest.raises(ViewerInputError, match="cannot open"):
        FSRDocument.open(link)
    corrupt = tmp_path / "corrupt.fsr"
    payload = bytearray(source.read_bytes())
    payload[-80] ^= 1
    corrupt.write_bytes(payload)
    with pytest.raises(ViewerInputError, match="format, structure, or selected digest-profile"):
        FSRDocument.open(corrupt)
    document = FSRDocument.open(source)
    document.close()
    document.close()
    with pytest.raises(ViewerStateError, match="closed"):
        document.inspect()


def test_manifest_external_uri_is_plain_text_and_never_resolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = write_fixture(tmp_path / "run.fsr", external_uri=True)

    def forbidden(*args, **kwargs):
        del args, kwargs
        raise AssertionError("network resolution must never occur")

    monkeypatch.setattr("socket.getaddrinfo", forbidden)
    with FSRDocument.open(source) as document:
        manifest = document.inspect()["manifest"]
    assert manifest["asset_provenance"]["source"] == "https://example.invalid/never-fetch"
