from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import zarr

from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer.errors import ViewerExportError, ViewerInputError, ViewerLimitError
from fastsim_fsr_viewer.training.model import (
    CameraDescriptor,
    CameraFrameRef,
    TrainingAxis,
    TrainingDataset,
    TrainingEpisode,
    TrainingStep,
)
from fastsim_fsr_viewer.training.registry import TrainingExportRuntime

from ._fixture import write_fixture


@pytest.fixture(autouse=True)
def _isolate_lazy_writer_import() -> object:
    yield
    sys.modules.pop("fastsim_fsr_viewer.training.diffusion_policy", None)


def test_diffusion_policy_zarr_v2_has_replay_buffer_compatibility_layout(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.diffusion_policy import export_diffusion_policy_zarr

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "diffusion"
    with FSRDocument.open(source) as document:
        dataset = _dataset(document.file_sha256)
        result = export_diffusion_policy_zarr(
            document,
            dataset,
            output,
            options={
                "dataset_name": "synthetic",
                "cameras": ("overview",),
                "task": "move the arm",
                "robot_type": "test-arm",
                "action_encoding": "format-default",
            },
        )

    artifact = output / str(result["artifact"])
    assert json.loads((artifact / ".zgroup").read_text())["zarr_format"] == 2
    recording = zarr.open_group(str(artifact), mode="r")
    assert recording.attrs["fastsim_compatibility_profile"] == "diffusion-policy-zarr-v2-compatible/1"
    np.testing.assert_allclose(recording["data/state"][:], [[0.0], [2.0]])
    np.testing.assert_allclose(recording["data/action"][:], [[0.1], [2.1]])
    np.testing.assert_array_equal(recording["data/action_valid"][:], [[True], [True]])
    assert recording["data/overview"].shape == (2, 180, 320, 3)
    assert recording["data/overview"].dtype == np.uint8
    assert tuple(recording["data/overview"][0, 0, 0]) == (20, 60, 110)
    assert tuple(recording["data/overview"][1, 0, 0]) == (90, 130, 180)
    np.testing.assert_array_equal(recording["meta/episode_ends"][:], [1, 2])

    manifest = json.loads((output / "fastsim_export_manifest.json").read_text())
    assert manifest["schema"] == "fastsim-training-export-manifest/1"
    assert manifest["format"]["profile"] == "diffusion-policy-zarr-v2-compatible/1"
    assert manifest["layout"]["episode_ends"] == "meta/episode_ends"
    assert manifest["layout"]["episode_end_semantics"].startswith("exclusive")
    assert manifest["semantic_fields"]["rewards"]["included"] is False
    assert manifest["semantic_fields"]["terminations"]["included"] is False
    assert manifest["action_encoding"]["normalization"] == "none"


def test_diffusion_policy_decodes_images_on_demand_and_fails_closed(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.diffusion_policy import export_diffusion_policy_zarr

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "broken"
    with FSRDocument.open(source) as document:
        dataset = _dataset(document.file_sha256)
        first_episode = dataset.episodes[0]
        broken_step = replace(
            first_episode.steps[0],
            camera_frames=(replace(_frame(5, 0), stream_id="cameras.missing.rgb"),),
        )
        broken = replace(
            dataset,
            episodes=(replace(first_episode, steps=(broken_step, first_episode.steps[1])), dataset.episodes[1]),
        )
        with pytest.raises(ViewerInputError, match="unexpected stream"):
            export_diffusion_policy_zarr(document, broken, output)
    assert output.is_dir() and not tuple(output.iterdir())


def test_diffusion_policy_records_explicit_projected_action_fallback(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.diffusion_policy import export_diffusion_policy_zarr

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "fallback"
    with FSRDocument.open(source) as document:
        dataset = _dataset(document.file_sha256)
        first_episode = dataset.episodes[0]
        fallback = replace(
            dataset,
            episodes=(
                replace(
                    first_episode,
                    steps=(replace(first_episode.steps[0], action_valid=(False,)), first_episode.steps[1]),
                ),
                dataset.episodes[1],
            ),
        )
        export_diffusion_policy_zarr(document, fallback, output)
    manifest = json.loads((output / "fastsim_export_manifest.json").read_text())
    assert manifest["action_provenance"]["projected_values_without_applied_control"] == 1
    assert manifest["action_provenance"]["invalid_action_policy"] == "bootstrap-hold"
    assert manifest["action_provenance"]["normalized"] is False


def test_diffusion_policy_minmax_actions_are_reversible_and_bounded(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.diffusion_policy import export_diffusion_policy_zarr

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "normalized"
    with FSRDocument.open(source) as document:
        export_diffusion_policy_zarr(
            document,
            _dataset(document.file_sha256),
            output,
            options={"action_encoding": "minmax"},
        )
    recording = zarr.open_group(str(output / "dataset.zarr"), mode="r")
    assert float(recording["data/action"][:].min()) == -1.0
    assert float(recording["data/action"][:].max()) == 1.0
    manifest = json.loads((output / "fastsim_export_manifest.json").read_text())
    encoding = manifest["action_encoding"]
    assert encoding["normalization"] == "dataset-axis-minmax"
    assert len(encoding["minimum"]) == 1
    assert len(encoding["maximum"]) == 1


def test_diffusion_policy_quota_rejects_before_decoding_all_camera_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastsim_fsr_viewer.training import diffusion_policy

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "quota"
    decoded: list[CameraFrameRef] = []
    failure_sizes: list[int] = []
    real_projection = diffusion_policy.EpisodeProjection
    real_rmtree = diffusion_policy.shutil.rmtree

    class CountingProjection:
        def __init__(self, document: FSRDocument) -> None:
            self._delegate = real_projection(document)

        def camera_rgb_frame(self, ref: CameraFrameRef) -> object:
            decoded.append(ref)
            return self._delegate.camera_rgb_frame(ref)

    monkeypatch.setattr(diffusion_policy, "EpisodeProjection", CountingProjection)

    def measured_rmtree(path: object, *args: object, **kwargs: object) -> None:
        candidate = Path(path)  # type: ignore[arg-type]
        if candidate.name.endswith(".part") and candidate.exists():
            failure_sizes.append(sum(item.stat().st_size for item in candidate.rglob("*") if item.is_file()))
        real_rmtree(candidate, *args, **kwargs)

    monkeypatch.setattr(diffusion_policy.shutil, "rmtree", measured_rmtree)
    limit = 2 * 1024 * 1024
    with (
        FSRDocument.open(source) as document,
        pytest.raises(
            ViewerLimitError,
            match=f"exceeds the {limit}-byte export limit",
        ),
    ):
        dataset = _with_camera_count(_dataset(document.file_sha256), count=32)
        diffusion_policy.export_diffusion_policy_zarr(
            document,
            dataset,
            output,
            runtime=TrainingExportRuntime(max_bytes=limit),
        )

    # Two transitions across 32 cameras would require 64 frame decodes.  The
    # deterministic write-ahead bound rejects a camera chunk within the first
    # transition rather than waiting for the old 16-transition checkpoint.
    assert 0 < len(decoded) < 32
    assert failure_sizes and max(failure_sizes) <= limit
    assert output.is_dir() and not tuple(output.iterdir())


def test_diffusion_policy_cancellation_stops_after_one_camera_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastsim_fsr_viewer.training import diffusion_policy

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "cancelled"
    decoded: list[CameraFrameRef] = []
    real_projection = diffusion_policy.EpisodeProjection

    class CountingProjection:
        def __init__(self, document: FSRDocument) -> None:
            self._delegate = real_projection(document)

        def camera_rgb_frame(self, ref: CameraFrameRef) -> object:
            decoded.append(ref)
            return self._delegate.camera_rgb_frame(ref)

    monkeypatch.setattr(diffusion_policy, "EpisodeProjection", CountingProjection)
    runtime = TrainingExportRuntime(
        max_bytes=64 * 1024 * 1024,
        cancelled=lambda: bool(decoded),
    )
    with (
        FSRDocument.open(source) as document,
        pytest.raises(
            ViewerExportError,
            match="training export was cancelled",
        ),
    ):
        diffusion_policy.export_diffusion_policy_zarr(
            document,
            _dataset(document.file_sha256),
            output,
            runtime=runtime,
        )

    assert len(decoded) == 1
    assert output.is_dir() and not tuple(output.iterdir())


def _dataset(source_sha256: str) -> TrainingDataset:
    first = TrainingEpisode(
        0,
        "episode-0",
        1,
        (_step(0, 0, 0.0, 5, 0.1), _step(1, 2, 1.0, 10, 1.1, valid=False)),
        True,
        False,
    )
    second = TrainingEpisode(
        1,
        "episode-1",
        1,
        (_step(0, 2, 2.0, 10, 2.1), _step(1, 4, 3.0, 15, 3.1, valid=False)),
        False,
        True,
    )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="source.fsr",
        source_sha256=source_sha256,
        axes=(TrainingAxis("robots.arm/arm/joint", "robots.arm", "arm", "joint", "rad"),),
        cameras=(CameraDescriptor("overview", "cameras.overview.rgb", 320, 180, "srgb"),),
        episodes=(first, second),
        total_steps=4,
        truncated=True,
    )


def _with_camera_count(dataset: TrainingDataset, *, count: int) -> TrainingDataset:
    descriptors = tuple(
        CameraDescriptor(
            f"camera_{index:02d}",
            dataset.cameras[0].stream_id,
            dataset.cameras[0].width,
            dataset.cameras[0].height,
            dataset.cameras[0].color_space,
        )
        for index in range(count)
    )
    episodes = tuple(
        replace(
            episode,
            steps=tuple(
                replace(
                    step,
                    camera_frames=tuple(
                        replace(frame, camera_name=descriptor.camera_name)
                        for descriptor in descriptors
                        for frame in step.camera_frames[:1]
                    ),
                )
                for step in episode.steps
            ),
        )
        for episode in dataset.episodes
    )
    return replace(dataset, cameras=descriptors, episodes=episodes)


def _step(
    index: int,
    tick: int,
    state: float,
    record_sequence: int,
    action: float,
    *,
    valid: bool = True,
) -> TrainingStep:
    return TrainingStep(
        step_index=index,
        generation=1,
        tick=tick,
        sim_time_s=tick / 60,
        anchor_record_sequence=record_sequence,
        state=(state,),
        action=(action,),
        action_valid=(valid,),
        camera_frames=(_frame(record_sequence, tick),),
    )


def _frame(record_sequence: int, tick: int) -> CameraFrameRef:
    return CameraFrameRef(
        camera_name="overview",
        stream_id="cameras.overview.rgb",
        generation=1,
        tick=tick,
        sim_time_s=tick / 60,
        record_sequence=record_sequence,
    )
