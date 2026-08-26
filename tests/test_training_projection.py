from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastsim_recording_format import FSRTypedReader, FSRWriter, GapRecord

from fastsim_fsr_viewer import (
    FSRDocument,
    RangeQuery,
    ViewerExportError,
    ViewerInputError,
    ViewerLimitError,
    ViewerLimits,
)
from fastsim_fsr_viewer.training import EpisodeProjection, project_training_episodes
from fastsim_fsr_viewer.training import projection as projection_module


def test_projection_splits_generations_and_aligns_multirate_state_action_and_cameras(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "training.fsr")
    with FSRDocument.open(source) as document:
        projection = EpisodeProjection(document)
        dataset = projection.project()

    assert [axis.full_name for axis in dataset.axes] == [
        "robots.dual/arm/shoulder",
        "robots.dual/arm/elbow",
        "robots.dual/gripper/finger",
    ]
    assert [camera.camera_name for camera in dataset.cameras] == ["front", "wrist"]
    assert [episode.generation for episode in dataset.episodes] == [1, 2]
    assert all(not episode.terminal and episode.truncated for episode in dataset.episodes)
    first = dataset.episodes[0]
    assert [step.tick for step in first.steps] == [0, 1, 3]
    assert first.steps[0].state == (0.0, 0.1, 0.2)
    assert first.steps[0].action == (0.8, 0.9, 0.2)
    assert first.steps[0].action_valid == (True, True, False)
    assert first.steps[1].state == (0.3, 0.4, 0.5)
    assert first.steps[1].action == (0.8, 0.9, 0.25)
    assert first.steps[1].action_valid == (True, True, True)
    assert first.steps[2].state == (0.6, 0.7, 0.8)
    assert first.steps[2].action == first.steps[2].state
    assert first.steps[2].action_valid == (False, False, False)
    assert [frame.camera_name for frame in first.steps[0].camera_frames] == ["front"]
    assert [frame.camera_name for frame in first.steps[1].camera_frames] == ["front", "wrist"]
    # Generation reset clears the old target; the tick-1 command belongs to the
    # observed tick-0 -> tick-2 transition in the new generation.
    assert dataset.episodes[1].steps[0].action_valid == (True, True, False)
    assert dataset.episodes[1].steps[0].action == (1.8, 1.9, 1.2)
    assert dataset.episodes[1].steps[-1].action_valid == (False, False, False)


def test_range_and_total_limits_never_claim_a_partial_episode_is_terminal(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "training.fsr")
    with FSRDocument.open(source) as document:
        ranged = project_training_episodes(
            document,
            query=RangeQuery(generation=1, start_tick=1, end_tick=1),
        )
        limited = project_training_episodes(document, limit=2)

    assert ranged.total_steps == 1
    assert ranged.episodes[0].steps[0].tick == 1
    assert ranged.episodes[0].truncated is True
    assert ranged.episodes[0].terminal is False
    assert limited.total_steps == 2
    assert limited.truncated is True
    assert limited.episodes[0].truncated is True
    assert limited.episodes[0].terminal is False


def test_projection_allows_exact_global_record_caps_across_generations(tmp_path: Path) -> None:
    source = _write_bounded_multigeneration_fixture(
        tmp_path / "exact-cap.fsr",
        observation_counts=(2, 2),
        control_counts=(2, 2),
    )
    with FSRDocument.open(source, limits=ViewerLimits(max_export_records=4)) as document:
        dataset = project_training_episodes(document, include_cameras=False)

    assert dataset.total_steps == 4
    assert [len(episode.steps) for episode in dataset.episodes] == [2, 2]


def test_control_records_share_one_global_cap_across_generations(tmp_path: Path) -> None:
    source = _write_bounded_multigeneration_fixture(
        tmp_path / "control-cap-plus-one.fsr",
        observation_counts=(2, 2),
        control_counts=(2, 3),
    )
    with (
        FSRDocument.open(source, limits=ViewerLimits(max_export_records=4)) as document,
        pytest.raises(
            ViewerLimitError,
            match="control.applied.*exceeds the bounded total decode limit.*across selected generations",
        ),
    ):
        project_training_episodes(document, include_cameras=False)


def test_anchor_exact_cap_is_allowed_but_cap_plus_one_is_rejected(tmp_path: Path) -> None:
    exact = _write_bounded_multigeneration_fixture(
        tmp_path / "anchor-exact-cap.fsr",
        observation_counts=(2, 2),
        control_counts=(1, 1),
    )
    overflow = _write_bounded_multigeneration_fixture(
        tmp_path / "anchor-cap-plus-one.fsr",
        observation_counts=(2, 3),
        control_counts=(1, 1),
    )
    limits = ViewerLimits(max_export_records=4)
    with FSRDocument.open(exact, limits=limits) as document:
        assert project_training_episodes(document, include_cameras=False).total_steps == 4
    with (
        FSRDocument.open(overflow, limits=limits) as document,
        pytest.raises(
            ViewerLimitError,
            match="joint-position fallback clock exceeds the bounded decode limit of 4 records",
        ),
    ):
        project_training_episodes(document, include_cameras=False)


def test_camera_references_allow_exact_global_cap_across_generations(tmp_path: Path) -> None:
    source = _write_bounded_multigeneration_fixture(
        tmp_path / "camera-exact-cap.fsr",
        observation_counts=(1, 1),
        control_counts=(1, 1),
        camera_counts=(2, 2),
    )
    with FSRDocument.open(source, limits=ViewerLimits(max_export_records=4)) as document:
        dataset = project_training_episodes(document)

    assert dataset.total_steps == 2
    assert [camera.camera_name for camera in dataset.cameras] == ["front"]


def test_camera_references_reject_cap_plus_one_across_generations(tmp_path: Path) -> None:
    source = _write_bounded_multigeneration_fixture(
        tmp_path / "camera-cap-plus-one.fsr",
        observation_counts=(1, 1),
        control_counts=(1, 1),
        camera_counts=(2, 3),
    )
    with (
        FSRDocument.open(source, limits=ViewerLimits(max_export_records=4)) as document,
        pytest.raises(
            ViewerLimitError,
            match="training camera references exceed the bounded total limit of 4",
        ),
    ):
        project_training_episodes(document)


@pytest.mark.parametrize("completion_status", ("partial", "unknown"))
def test_partial_or_unknown_recording_end_is_truncated_not_terminal(
    tmp_path: Path,
    completion_status: str,
) -> None:
    source = _write_training_fixture(tmp_path / f"{completion_status}.fsr", completion_status=completion_status)
    with FSRDocument.open(source) as document:
        dataset = project_training_episodes(document)

    assert dataset.episodes[0].terminal is False  # reset is not a task terminal label
    assert dataset.episodes[0].truncated is True
    assert dataset.episodes[1].terminal is False
    assert dataset.episodes[1].truncated is True
    assert dataset.truncated is True


def test_any_intersecting_gap_is_rejected_but_a_disjoint_tick_range_is_allowed(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "gap.fsr", include_gap=True)
    with FSRDocument.open(source) as document:
        with pytest.raises(ViewerInputError, match="rejects FSR gaps"):
            project_training_episodes(document)
        safe = project_training_episodes(
            document,
            query=RangeQuery(generation=1, start_tick=3, end_tick=3),
        )
    assert safe.total_steps == 1
    assert safe.episodes[0].steps[0].tick == 3


def test_camera_pixels_are_not_decoded_until_a_specific_frame_is_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_training_fixture(tmp_path / "lazy.fsr")
    rgb_reads = 0
    original = FSRTypedReader.read

    def counted(self, ref):
        nonlocal rgb_reads
        if ref.stream_id.endswith(".rgb"):
            rgb_reads += 1
        return original(self, ref)

    monkeypatch.setattr(FSRTypedReader, "read", counted)
    with FSRDocument.open(source) as document:
        projection = EpisodeProjection(document)
        dataset = projection.project()
        assert rgb_reads == 0
        frame_ref = dataset.episodes[0].steps[0].camera_frames[0]
        frame = projection.camera_rgb_frame(frame_ref)
        assert rgb_reads == 1
        assert frame.width == 2 and frame.height == 1
        assert frame.pixels_rgb24 == bytes([10, 20, 30, 40, 50, 60])


def test_numeric_only_projection_never_discovers_scans_or_counts_camera_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_training_fixture(tmp_path / "numeric-only.fsr")
    original_record_ref_page = FSRDocument.record_ref_page

    def forbidden_camera_discovery(self: FSRDocument):
        raise AssertionError("numeric-only projection must not discover cameras")

    def forbidden_full_inspection(self: FSRDocument, **kwargs):
        raise AssertionError("numeric-only projection must not scan stream summaries")

    def reject_camera_ref_scan(self: FSRDocument, stream_id=None, **kwargs):
        if isinstance(stream_id, str) and stream_id.startswith("cameras."):
            raise AssertionError(f"numeric-only projection scanned {stream_id}")
        return original_record_ref_page(self, stream_id, **kwargs)

    monkeypatch.setattr(FSRDocument, "inspect", forbidden_full_inspection)
    monkeypatch.setattr(FSRDocument, "camera_summaries", forbidden_camera_discovery)
    monkeypatch.setattr(FSRDocument, "record_ref_page", reject_camera_ref_scan)
    with FSRDocument.open(source, limits=ViewerLimits(max_export_records=9)) as document:
        dataset = project_training_episodes(
            document,
            include_cameras=False,
            camera_names=("front",),
        )

    assert dataset.total_steps == 5
    assert dataset.cameras == ()
    assert all(not step.camera_frames for episode in dataset.episodes for step in episode.steps)


def test_selected_camera_projection_only_discovers_scans_and_counts_that_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_training_fixture(tmp_path / "front-only.fsr")
    original_record_ref_page = FSRDocument.record_ref_page
    scanned_camera_streams: list[str] = []

    def forbidden_broad_camera_discovery(self: FSRDocument):
        raise AssertionError("an explicit camera selection must not enumerate all cameras")

    def observe_ref_scan(self: FSRDocument, stream_id=None, **kwargs):
        if isinstance(stream_id, str) and stream_id.startswith("cameras."):
            scanned_camera_streams.append(stream_id)
        return original_record_ref_page(self, stream_id, **kwargs)

    monkeypatch.setattr(FSRDocument, "camera_summaries", forbidden_broad_camera_discovery)
    monkeypatch.setattr(FSRDocument, "record_ref_page", observe_ref_scan)
    with FSRDocument.open(source, limits=ViewerLimits(max_export_records=9)) as document:
        dataset = project_training_episodes(
            document,
            camera_names=("front", "front"),
        )

    assert [camera.camera_name for camera in dataset.cameras] == ["front"]
    assert scanned_camera_streams == ["cameras.front.rgb", "cameras.front.rgb"]
    assert all(
        frame.camera_name == "front"
        for episode in dataset.episodes
        for step in episode.steps
        for frame in step.camera_frames
    )


def test_explicit_unknown_camera_fails_without_broad_camera_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_training_fixture(tmp_path / "unknown-camera.fsr")

    def forbidden_broad_camera_discovery(self: FSRDocument):
        raise AssertionError("an explicit camera selection must not enumerate all cameras")

    monkeypatch.setattr(FSRDocument, "camera_summaries", forbidden_broad_camera_discovery)
    with (
        FSRDocument.open(source) as document,
        pytest.raises(
            ViewerInputError,
            match="unknown training camera: missing",
        ),
    ):
        project_training_episodes(document, camera_names=("missing",))


def test_cancellation_interrupts_joint_anchor_scanning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_training_fixture(tmp_path / "cancel-anchor-scan.fsr")
    original_iter = FSRDocument.iter_decoded_range
    cancellation_armed = False

    def arm_during_anchor_scan(self: FSRDocument, stream_id: str, **kwargs):
        nonlocal cancellation_armed
        for index, record in enumerate(original_iter(self, stream_id, **kwargs)):
            if stream_id == "observations.numeric" and index == 1:
                cancellation_armed = True
            yield record

    monkeypatch.setattr(FSRDocument, "iter_decoded_range", arm_during_anchor_scan)
    with (
        FSRDocument.open(source) as document,
        pytest.raises(
            ViewerExportError,
            match="training export was cancelled",
        ),
    ):
        project_training_episodes(
            document,
            include_cameras=False,
            cancelled=lambda: cancellation_armed,
        )


def test_cancellation_interrupts_per_anchor_episode_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_training_fixture(tmp_path / "cancel-step-projection.fsr")
    original_apply = projection_module._apply_observation
    cancellation_armed = False

    def arm_after_first_projected_observation(decoded, state, bindings):
        nonlocal cancellation_armed
        original_apply(decoded, state, bindings)
        cancellation_armed = True

    monkeypatch.setattr(projection_module, "_apply_observation", arm_after_first_projected_observation)
    with (
        FSRDocument.open(source) as document,
        pytest.raises(
            ViewerExportError,
            match="training export was cancelled",
        ),
    ):
        project_training_episodes(
            document,
            include_cameras=False,
            cancelled=lambda: cancellation_armed,
        )


def test_joint_position_observations_are_the_fallback_clock_without_a_camera(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "camera-less.fsr", include_cameras=False)
    with FSRDocument.open(source) as document:
        dataset = project_training_episodes(document)

    assert dataset.cameras == ()
    assert [step.tick for step in dataset.episodes[0].steps] == [0, 1, 3]
    assert [step.tick for step in dataset.episodes[1].steps] == [0, 2]


def test_projection_rejects_a_selection_above_the_scalar_memory_budget(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "scalar-budget.fsr", include_cameras=False)
    with (
        FSRDocument.open(
            source,
            limits=ViewerLimits(max_training_scalar_values=12),
        ) as document,
        pytest.raises(ViewerLimitError, match="state/action/validity scalar values"),
    ):
        project_training_episodes(document, include_cameras=False)


def test_projection_rejects_decoded_input_above_the_shared_byte_budget(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "input-byte-budget.fsr", include_cameras=False)
    with (
        FSRDocument.open(
            source,
            limits=ViewerLimits(max_training_input_bytes=1),
        ) as document,
        pytest.raises(ViewerLimitError, match="shared limit of 1 bytes"),
    ):
        project_training_episodes(document, include_cameras=False)


def test_public_reference_methods_are_bounded_and_rgb_decode_is_exact(tmp_path: Path) -> None:
    source = _write_training_fixture(tmp_path / "public.fsr", include_gap=True)
    with FSRDocument.open(source) as document:
        refs = document.record_refs("cameras.front.rgb", limit=2)
        assert len(refs) == 2
        assert [ref.tick for ref in refs] == [0, 2]
        assert document.gap_refs(query=RangeQuery(generation=1, start_tick=0, end_tick=1)) == ()
        assert len(document.gap_refs(query=RangeQuery(generation=1, start_tick=2, end_tick=2))) == 1
        frame = document.camera_rgb_frame(refs[0])
        assert frame.pixels_rgb24 == bytes([10, 20, 30, 40, 50, 60])


@pytest.mark.parametrize("command_space", ("joint.position@1", "joint.trajectory_point@1"))
def test_known_delta_action_is_aligned_with_the_observation_it_causally_follows(
    tmp_path: Path,
    command_space: str,
) -> None:
    source = _write_custom_training_fixture(
        tmp_path / "causal.fsr",
        observations=[_aggregate_observation("robots.arm", 1, "rad")],
        control_targets=[_control_target_for("robots.arm", "arm", (("joint", "rad"),))],
        records=[
            ("observations.numeric", 0, _aggregate_position("robots.arm", [0.0], unit="rad")),
            (
                "control.applied",
                1,
                _applied_command(
                    "robots.arm",
                    "arm",
                    ["joint"],
                    [10.0],
                    ["rad"],
                    command_space=command_space,
                ),
            ),
            ("observations.numeric", 1, _aggregate_position("robots.arm", [1.0], unit="rad")),
            (
                "control.applied",
                2,
                _applied_command(
                    "robots.arm",
                    "arm",
                    ["joint"],
                    [20.0],
                    ["rad"],
                    command_space=command_space,
                ),
            ),
            ("observations.numeric", 2, _aggregate_position("robots.arm", [2.0], unit="rad")),
        ],
    )
    with FSRDocument.open(source) as document:
        dataset = project_training_episodes(document)

    steps = dataset.episodes[0].steps
    assert [step.state for step in steps] == [(0.0,), (1.0,), (2.0,)]
    # apply_tick=1 precedes the tick-1 post-physics observation, so it is action_0.
    assert [step.action for step in steps] == [(10.0,), (20.0,), (2.0,)]
    assert [step.action_valid for step in steps] == [(True,), (True,), (False,)]


@pytest.mark.parametrize(
    ("command_space", "units", "message"),
    [
        ("joint.velocity@1", ["rad/s"], "unsupported command space"),
        ("joint.effort@1", ["N*m"], "unsupported command space"),
        ("joint.position@1", ["m"], "does not match"),
    ],
)
def test_velocity_effort_and_wrong_unit_commands_fail_closed(
    tmp_path: Path,
    command_space: str,
    units: list[str],
    message: str,
) -> None:
    source = _write_custom_training_fixture(
        tmp_path / f"reject-{command_space.replace('.', '-')}.fsr",
        observations=[_aggregate_observation("robots.arm", 1, "rad")],
        control_targets=[_control_target_for("robots.arm", "arm", (("joint", "rad"),))],
        records=[
            ("observations.numeric", 0, _aggregate_position("robots.arm", [0.0], unit="rad")),
            (
                "control.applied",
                1,
                _applied_command(
                    "robots.arm",
                    "arm",
                    ["joint"],
                    [1.0],
                    units,
                    command_space=command_space,
                ),
            ),
            ("observations.numeric", 1, _aggregate_position("robots.arm", [0.1], unit="rad")),
        ],
    )
    with FSRDocument.open(source) as document, pytest.raises(ViewerInputError, match=message):
        project_training_episodes(document)


def test_mixed_unit_per_axis_observations_use_provenance_and_one_anchor_per_tick(
    tmp_path: Path,
) -> None:
    source = _write_custom_training_fixture(
        tmp_path / "mixed-units.fsr",
        # Descriptor order is deliberately opposite to physical joint_index.
        observations=[
            _axis_observation("robots.mobile", "shoulder", 1, "rad"),
            _axis_observation("robots.mobile", "base_x", 0, "m"),
        ],
        control_targets=[
            _control_target_for(
                "robots.mobile",
                "whole",
                (("base_x", "m"), ("shoulder", "rad")),
            )
        ],
        records=[
            ("observations.numeric", 0, _axis_position("robots.mobile", "shoulder", 0.2, "rad")),
            ("observations.numeric", 0, _axis_position("robots.mobile", "base_x", 0.1, "m")),
            (
                "control.applied",
                1,
                _applied_command(
                    "robots.mobile",
                    "whole",
                    ["shoulder", "base_x"],
                    [0.4, 0.3],
                    ["rad", "m"],
                ),
            ),
            ("observations.numeric", 1, _axis_position("robots.mobile", "base_x", 0.11, "m")),
            ("observations.numeric", 1, _axis_position("robots.mobile", "shoulder", 0.21, "rad")),
        ],
    )
    with FSRDocument.open(source) as document:
        dataset = project_training_episodes(document)

    assert [(axis.axis_name, axis.unit, axis.joint_index) for axis in dataset.axes] == [
        ("base_x", "m", 0),
        ("shoulder", "rad", 1),
    ]
    assert dataset.total_steps == 2
    assert dataset.episodes[0].steps[0].state == (0.1, 0.2)
    assert dataset.episodes[0].steps[0].action == (0.3, 0.4)
    assert dataset.episodes[0].steps[0].action_valid == (True, True)
    assert dataset.episodes[0].steps[1].action_valid == (False, False)


@pytest.mark.parametrize("reverse_targets", (False, True))
def test_reordered_overlapping_groups_deduplicate_physical_axes(
    tmp_path: Path,
    reverse_targets: bool,
) -> None:
    targets = [
        _control_target_for("robots.mobile", "whole", (("base_x", "m"), ("shoulder", "rad"))),
        _control_target_for("robots.mobile", "arm", (("shoulder", "rad"),)),
        _control_target_for("robots.mobile", "base", (("base_x", "m"),)),
    ]
    if reverse_targets:
        targets.reverse()
    source = _write_custom_training_fixture(
        tmp_path / f"overlap-{reverse_targets}.fsr",
        observations=[
            _axis_observation("robots.mobile", "shoulder", 1, "rad"),
            _axis_observation("robots.mobile", "base_x", 0, "m"),
        ],
        control_targets=targets,
        records=[
            ("observations.numeric", 0, _axis_position("robots.mobile", "base_x", 0.0, "m")),
            ("observations.numeric", 0, _axis_position("robots.mobile", "shoulder", 0.0, "rad")),
            (
                "control.applied",
                1,
                {
                    "schema_version": "fastsim-applied-control-frame/1",
                    "commands": [
                        _command("robots.mobile", "arm", ["shoulder"], [0.6], ["rad"]),
                        _command("robots.mobile", "base", ["base_x"], [0.5], ["m"]),
                    ],
                },
            ),
            ("observations.numeric", 1, _axis_position("robots.mobile", "shoulder", 0.1, "rad")),
            ("observations.numeric", 1, _axis_position("robots.mobile", "base_x", 0.1, "m")),
        ],
    )
    with FSRDocument.open(source) as document:
        dataset = project_training_episodes(document)

    assert [(axis.axis_name, axis.resource_groups) for axis in dataset.axes] == [
        ("base_x", ("base", "whole")),
        ("shoulder", ("arm", "whole")),
    ]
    assert dataset.episodes[0].steps[0].action == (0.5, 0.6)


def test_conflicting_overlapping_commands_in_one_applied_frame_are_rejected(tmp_path: Path) -> None:
    source = _write_custom_training_fixture(
        tmp_path / "overlap-conflict.fsr",
        observations=[_aggregate_observation("robots.arm", 1, "rad")],
        control_targets=[
            _control_target_for("robots.arm", "arm", (("joint", "rad"),)),
            _control_target_for("robots.arm", "whole", (("joint", "rad"),)),
        ],
        records=[
            ("observations.numeric", 0, _aggregate_position("robots.arm", [0.0], unit="rad")),
            (
                "control.applied",
                1,
                {
                    "schema_version": "fastsim-applied-control-frame/1",
                    "commands": [
                        _command("robots.arm", "arm", ["joint"], [0.5], ["rad"]),
                        _command("robots.arm", "whole", ["joint"], [0.6], ["rad"]),
                    ],
                },
            ),
            ("observations.numeric", 1, _aggregate_position("robots.arm", [0.1], unit="rad")),
        ],
    )
    with FSRDocument.open(source) as document, pytest.raises(ViewerInputError, match="conflicting values"):
        project_training_episodes(document)


@pytest.mark.parametrize(
    ("shape", "unit", "message"),
    [([1], "rad", "does not cover"), ([2], "m", "does not match every declared axis")],
)
def test_aggregate_position_descriptor_must_match_axis_shape_unit_and_coverage(
    tmp_path: Path,
    shape: list[int],
    unit: str,
    message: str,
) -> None:
    descriptor = _aggregate_observation("robots.arm", 2, unit)
    descriptor["shape"] = shape
    source = _write_custom_training_fixture(
        tmp_path / f"aggregate-{shape[0]}-{unit}.fsr",
        observations=[descriptor],
        control_targets=[_control_target_for("robots.arm", "arm", (("joint_a", "rad"), ("joint_b", "rad")))],
        records=[
            (
                "observations.numeric",
                0,
                _aggregate_position("robots.arm", [0.0, 0.0], unit=unit),
            )
        ],
    )
    with FSRDocument.open(source) as document, pytest.raises(ViewerInputError, match=message):
        project_training_episodes(document)


def _write_bounded_multigeneration_fixture(
    path: Path,
    *,
    observation_counts: tuple[int, int],
    control_counts: tuple[int, int],
    camera_counts: tuple[int, int] = (0, 0),
) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(
            {
                "schema": "fastsim-run-manifest/1",
                "run_id": "bounded-multigeneration-fixture",
                "plan_digest": "1" * 64,
                "simulation_contract_digest": "2" * 64,
                "backend": {"alias": "isaaclab"},
                "observations": [_aggregate_observation("robots.arm", 1, "rad")],
                "control_targets": [_control_target_for("robots.arm", "arm", (("joint", "rad"),))],
            }
        )
        writer.define_schema(
            "fastsim-observation-selection/1",
            {"schema": "fastsim-observation-selection/1"},
        )
        writer.define_schema(
            "fastsim-applied-control-frame/1",
            {"schema": "fastsim-applied-control-frame/1"},
        )
        writer.define_stream(
            "observations.numeric",
            "fastsim-observation-selection/1",
            required=True,
            media_type="application/json",
            payload_codec="fastsim-observation-json-v1",
            attributes={"kind": "observation"},
        )
        writer.define_stream(
            "control.applied",
            "fastsim-applied-control-frame/1",
            required=True,
            media_type="application/json",
            payload_codec="fastsim-applied-control-frame-json-v1",
            attributes={"kind": "control.applied"},
        )
        if any(camera_counts):
            writer.define_schema("sensor.camera.rgb/1", {"schema": "sensor.camera.rgb/1"})
            writer.define_stream(
                "cameras.front.rgb",
                "sensor.camera.rgb/1",
                required=False,
                media_type="image/rgb",
                payload_codec="rgb24-srgb",
                attributes={
                    "camera": "front",
                    "camera_role": "rgb",
                    "shape": [1, 2, 3],
                    "dtype": "uint8",
                    "layout": "HWC",
                    "color_space": "srgb",
                    "kind": "media",
                },
            )

        sequence = 1
        stream_sequences: dict[str, int] = {}

        def write(stream_id: str, generation: int, tick: int, payload: object) -> None:
            nonlocal sequence
            stream_sequences[stream_id] = stream_sequences.get(stream_id, 0) + 1
            encoded = payload if isinstance(payload, bytes) else json.dumps(payload, sort_keys=True).encode()
            writer.write_record(
                stream_id,
                record_sequence=sequence,
                source_sequence=stream_sequences[stream_id],
                generation=generation,
                tick=tick,
                sim_time_s=tick / 60,
                attributes={},
                payload=encoded,
            )
            sequence += 1

        for offset, generation in enumerate((1, 2)):
            observations = observation_counts[offset]
            controls = control_counts[offset]
            cameras = camera_counts[offset]
            for tick in range(max(observations, controls, cameras)):
                if tick < cameras:
                    write(
                        "cameras.front.rgb",
                        generation,
                        tick,
                        bytes([10, 20, 30, 40, 50, 60]),
                    )
                if tick < observations:
                    write(
                        "observations.numeric",
                        generation,
                        tick,
                        _aggregate_position("robots.arm", [float(tick)], unit="rad"),
                    )
                if tick < controls:
                    write(
                        "control.applied",
                        generation,
                        tick,
                        _applied_command(
                            "robots.arm",
                            "arm",
                            ["joint"],
                            [float(tick + 1)],
                            ["rad"],
                        ),
                    )
        writer.finalize(
            completion={"status": "succeeded"},
            last_record_sequence=sequence - 1,
            primary_integrity="complete",
            command_replayable=True,
        )
    return path


def _write_training_fixture(
    path: Path,
    *,
    include_cameras: bool = True,
    include_gap: bool = False,
    completion_status: str = "succeeded",
) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(
            {
                "schema": "fastsim-run-manifest/1",
                "run_id": "training-fixture",
                "plan_digest": "1" * 64,
                "simulation_contract_digest": "2" * 64,
                "backend": {"alias": "isaaclab"},
                "observations": [
                    {
                        "key": "robot.joint_position",
                        "entity_id": "robots.dual",
                        "shape": [3],
                        "dtype": "float64",
                        "unit": "rad",
                        "frame": "none",
                        "schema": "robot.joint-position@1",
                    },
                    {
                        "key": "robot.joint_velocity",
                        "entity_id": "robots.dual",
                        "shape": [3],
                        "dtype": "float64",
                        "unit": "rad/s",
                        "frame": "none",
                    },
                ],
                "control_targets": [
                    _control_target("arm", (("shoulder", "rad"), ("elbow", "rad"))),
                    _control_target("gripper", (("finger", "rad"),)),
                ],
            }
        )
        schemas = (
            "fastsim-observation-selection/1",
            "fastsim-applied-control-frame/1",
            "sensor.camera.rgb/1",
            "fastsim-plugin-event-envelope/1",
        )
        for schema in schemas:
            writer.define_schema(schema, {"schema": schema})
        writer.define_stream(
            "observations.numeric",
            "fastsim-observation-selection/1",
            required=True,
            media_type="application/json",
            payload_codec="fastsim-observation-json-v1",
            attributes={"kind": "observation"},
        )
        writer.define_stream(
            "control.applied",
            "fastsim-applied-control-frame/1",
            required=True,
            media_type="application/json",
            payload_codec="fastsim-applied-control-frame-json-v1",
            attributes={"kind": "control.applied"},
        )
        writer.define_stream(
            "plugin.events",
            "fastsim-plugin-event-envelope/1",
            required=False,
            media_type="application/json",
            payload_codec="fastsim-json-v1",
            attributes={"kind": "event"},
        )
        if include_cameras:
            for camera in ("front", "wrist"):
                writer.define_stream(
                    f"cameras.{camera}.rgb",
                    "sensor.camera.rgb/1",
                    required=False,
                    media_type="image/rgb",
                    payload_codec="rgb24-srgb",
                    attributes={
                        "camera": camera,
                        "camera_role": "rgb",
                        "shape": [1, 2, 3],
                        "dtype": "uint8",
                        "layout": "HWC",
                        "color_space": "srgb",
                        "kind": "media",
                    },
                )

        sequence = 1
        stream_sequences: dict[str, int] = {}

        def write(stream_id: str, generation: int, tick: int, payload: object) -> None:
            nonlocal sequence
            stream_sequences[stream_id] = stream_sequences.get(stream_id, 0) + 1
            encoded = payload if isinstance(payload, bytes) else json.dumps(payload, sort_keys=True).encode()
            writer.write_record(
                stream_id,
                record_sequence=sequence,
                source_sequence=stream_sequences[stream_id],
                generation=generation,
                tick=tick,
                sim_time_s=tick / 10,
                attributes={},
                payload=encoded,
            )
            sequence += 1

        def camera(generation: int, tick: int, name: str) -> None:
            write(f"cameras.{name}.rgb", generation, tick, bytes([10, 20, 30, 40, 50, 60]))

        def position(generation: int, tick: int, values: list[float]) -> None:
            write(
                "observations.numeric",
                generation,
                tick,
                {
                    "barrier": False,
                    "values": {
                        "robot.joint_position": {
                            "entity_id": "robots.dual",
                            "value": values,
                        }
                    },
                },
            )

        def velocity(generation: int, tick: int) -> None:
            write(
                "observations.numeric",
                generation,
                tick,
                {
                    "barrier": False,
                    "values": {
                        "robot.joint_velocity": {
                            "entity_id": "robots.dual",
                            "value": [1.0, 1.0, 1.0],
                        }
                    },
                },
            )

        def control(generation: int, tick: int, group: str, axes: list[str], values: list[float]) -> None:
            write(
                "control.applied",
                generation,
                tick,
                {
                    "schema_version": "fastsim-applied-control-frame/1",
                    "commands": [
                        {
                            "resource": {"entity_id": "robots.dual", "group": group},
                            "command_space": "joint.position@1",
                            "dtype": "float64",
                            "axes": axes,
                            "values": values,
                            "units": ["rad"] * len(axes),
                        }
                    ],
                },
            )

        if include_cameras:
            camera(1, 0, "front")
        position(1, 0, [0.0, 0.1, 0.2])
        velocity(1, 0)
        position(1, 1, [0.3, 0.4, 0.5])
        control(1, 1, "arm", ["shoulder", "elbow"], [0.8, 0.9])
        if include_cameras:
            camera(1, 1, "wrist")
            camera(1, 2, "front")
        velocity(1, 2)
        position(1, 3, [0.6, 0.7, 0.8])
        control(1, 3, "gripper", ["finger"], [0.25])
        if include_cameras:
            camera(1, 3, "wrist")
            camera(1, 4, "front")
        if include_gap:
            writer.write_gap(
                GapRecord(
                    stream_id="plugin.events",
                    reason="drop_oldest",
                    first_record_sequence=sequence,
                    last_record_sequence=sequence,
                    first_source_sequence=1,
                    last_source_sequence=1,
                    generation=1,
                    first_tick=2,
                    last_tick=2,
                    item_count=1,
                    byte_count=16,
                )
            )
            sequence += 1
        if include_cameras:
            camera(2, 0, "front")
        position(2, 0, [1.0, 1.1, 1.2])
        velocity(2, 1)
        control(2, 1, "arm", ["shoulder", "elbow"], [1.8, 1.9])
        if include_cameras:
            camera(2, 1, "wrist")
            camera(2, 2, "front")
        position(2, 2, [1.3, 1.4, 1.5])
        writer.finalize(
            completion={"status": completion_status},
            last_record_sequence=sequence - 1,
            primary_integrity="degraded" if include_gap else "complete",
            command_replayable=True,
        )
    return path


def _control_target(group: str, axes: tuple[tuple[str, str], ...]) -> dict[str, object]:
    return {
        "entity_id": "robots.dual",
        "resource_group": group,
        "command_spaces": [
            {
                "command_space_id": "joint.position@1",
                "axes": [{"name": name, "units": [unit]} for name, unit in axes],
            },
            {
                "command_space_id": "joint.trajectory_point@1",
                "axes": [{"name": name, "units": [unit]} for name, unit in axes],
            },
        ],
    }


def _write_custom_training_fixture(
    path: Path,
    *,
    observations: list[dict[str, object]],
    control_targets: list[dict[str, object]],
    records: list[tuple[str, int, object]],
) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(
            {
                "schema": "fastsim-run-manifest/1",
                "run_id": "custom-training-fixture",
                "plan_digest": "1" * 64,
                "simulation_contract_digest": "2" * 64,
                "backend": {"alias": "isaaclab"},
                "observations": observations,
                "control_targets": control_targets,
            }
        )
        writer.define_schema(
            "fastsim-observation-selection/1",
            {"schema": "fastsim-observation-selection/1"},
        )
        writer.define_schema(
            "fastsim-applied-control-frame/1",
            {"schema": "fastsim-applied-control-frame/1"},
        )
        writer.define_stream(
            "observations.numeric",
            "fastsim-observation-selection/1",
            required=True,
            media_type="application/json",
            payload_codec="fastsim-observation-json-v1",
            attributes={"kind": "observation"},
        )
        writer.define_stream(
            "control.applied",
            "fastsim-applied-control-frame/1",
            required=True,
            media_type="application/json",
            payload_codec="fastsim-applied-control-frame-json-v1",
            attributes={"kind": "control.applied"},
        )
        stream_sequences: dict[str, int] = {}
        for sequence, (stream_id, tick, payload) in enumerate(records, start=1):
            stream_sequences[stream_id] = stream_sequences.get(stream_id, 0) + 1
            writer.write_record(
                stream_id,
                record_sequence=sequence,
                source_sequence=stream_sequences[stream_id],
                generation=1,
                tick=tick,
                sim_time_s=tick / 60,
                attributes={},
                payload=json.dumps(payload, sort_keys=True).encode(),
            )
        writer.finalize(
            completion={"status": "succeeded"},
            last_record_sequence=len(records),
            primary_integrity="complete",
            command_replayable=True,
        )
    return path


def _aggregate_observation(entity: str, width: int, unit: str) -> dict[str, object]:
    return {
        "key": "robot.joint_position",
        "entity_id": entity,
        "shape": [width],
        "dtype": "float64",
        "unit": unit,
        "frame": "none",
        "schema": "robot.joint-position@1",
    }


def _axis_observation(entity: str, joint: str, index: int, unit: str) -> dict[str, object]:
    return {
        "key": f"robot.joint_position.{joint}",
        "entity_id": entity,
        "shape": [1],
        "dtype": "float64",
        "unit": unit,
        "frame": "none",
        "schema": "robot.joint-position-axis@1",
        "provenance": {
            "joint_name": joint,
            "joint_index": index,
            "joint_position_unit": unit,
        },
    }


def _control_target_for(
    entity: str,
    group: str,
    axes: tuple[tuple[str, str], ...],
) -> dict[str, object]:
    return {
        "entity_id": entity,
        "resource_group": group,
        "command_spaces": [
            {
                "command_space_id": space,
                "axes": [{"name": name, "units": [unit]} for name, unit in axes],
            }
            for space in ("joint.position@1", "joint.trajectory_point@1")
        ],
    }


def _aggregate_position(entity: str, values: list[float], *, unit: str) -> dict[str, object]:
    return {
        "barrier": False,
        "values": {
            "robot.joint_position": {
                "entity_id": entity,
                "unit": unit,
                "shape": [len(values)],
                "value": values,
            }
        },
    }


def _axis_position(entity: str, joint: str, value: float, unit: str) -> dict[str, object]:
    return {
        "barrier": False,
        "values": {
            f"robot.joint_position.{joint}": {
                "entity_id": entity,
                "unit": unit,
                "shape": [1],
                "value": [value],
            }
        },
    }


def _applied_command(
    entity: str,
    group: str,
    axes: list[str],
    values: list[float],
    units: list[str],
    *,
    command_space: str = "joint.position@1",
) -> dict[str, object]:
    return {
        "schema_version": "fastsim-applied-control-frame/1",
        "commands": [_command(entity, group, axes, values, units, command_space=command_space)],
    }


def _command(
    entity: str,
    group: str,
    axes: list[str],
    values: list[float],
    units: list[str],
    *,
    command_space: str = "joint.position@1",
) -> dict[str, object]:
    return {
        "resource": {"entity_id": entity, "group": group},
        "command_space": command_space,
        "dtype": "float64",
        "axes": axes,
        "values": values,
        "units": units,
    }
