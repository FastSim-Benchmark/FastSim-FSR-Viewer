from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from fastsim_fsr_viewer import FSRDocument, ViewerInputError
from fastsim_fsr_viewer.errors import ViewerExportError, ViewerLimitError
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
    sys.modules.pop("fastsim_fsr_viewer.training.robomimic", None)


def test_robomimic_hdf5_has_native_transition_and_provenance_layout(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.robomimic import export_robomimic_hdf5

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "robomimic"
    with FSRDocument.open(source) as document:
        dataset = _dataset(document.file_sha256)
        result = export_robomimic_hdf5(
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
    with h5py.File(artifact, "r") as recording:
        data = recording["data"]
        demo = data["demo_0"]
        assert data.attrs["total"] == 2
        assert json.loads(data.attrs["env_args"])["env_name"] == "FastSim"
        assert demo.attrs["num_samples"] == 2
        assert demo["states"].shape == (2, 1)
        assert demo["actions"].shape == (2, 1)
        assert demo["action_valid"].shape == (2, 1)
        np.testing.assert_allclose(demo["states"][:], [[0.0], [1.0]])
        np.testing.assert_allclose(demo["actions"][:], [[-1.0], [1.0]])
        np.testing.assert_array_equal(demo["action_valid"][:], [[True], [True]])
        np.testing.assert_allclose(demo["obs/state"][:], [[0.0], [1.0]])
        np.testing.assert_allclose(demo["next_obs/state"][:], [[1.0], [2.0]])
        assert demo["obs/overview"].shape == (2, 180, 320, 3)
        assert demo["obs/overview"].dtype == np.uint8
        assert tuple(demo["obs/overview"][0, 0, 0]) == (20, 60, 110)
        assert tuple(demo["next_obs/overview"][0, 0, 0]) == (90, 130, 180)
        assert "rewards" not in demo and "dones" not in demo

    manifest = json.loads((output / "fastsim_export_manifest.json").read_text())
    assert manifest["schema"] == "fastsim-training-export-manifest/1"
    assert manifest["semantic_fields"]["rewards"]["included"] is False
    assert manifest["semantic_fields"]["terminations"]["included"] is False
    assert manifest["action_provenance"]["normalization"] == "dataset-axis-minmax"
    assert manifest["action_encoding"]["stored"] == "normalized-minus-one-to-one"
    assert manifest["format"]["id"] == "robomimic-hdf5"
    assert manifest["format"]["compatibility"] == "compatibility-profile"
    assert manifest["projection"]["strategy"].startswith("adjacent")


def test_robomimic_image_decode_failure_is_closed_and_unpublished(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.robomimic import export_robomimic_hdf5

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "broken"
    with FSRDocument.open(source) as document:
        dataset = _dataset(document.file_sha256)
        bad = replace(
            dataset,
            episodes=(
                replace(
                    dataset.episodes[0],
                    steps=(
                        replace(
                            dataset.episodes[0].steps[0],
                            camera_frames=(replace(_frame(5, 0), record_sequence=999_999),),
                        ),
                        *dataset.episodes[0].steps[1:],
                    ),
                ),
            ),
        )
        with pytest.raises(KeyError):
            export_robomimic_hdf5(document, bad, output)
    assert output.is_dir() and not tuple(output.iterdir())


def test_robomimic_rejects_out_of_range_physical_actions(tmp_path: Path) -> None:
    from fastsim_fsr_viewer.training.robomimic import export_robomimic_hdf5

    source = write_fixture(tmp_path / "source.fsr")
    with FSRDocument.open(source) as document, pytest.raises(ViewerInputError, match="requires actions"):
        export_robomimic_hdf5(
            document,
            _dataset(document.file_sha256),
            tmp_path / "normalized",
            options={"action_encoding": "physical"},
        )


def test_robomimic_quota_rejects_before_decoding_the_full_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastsim_fsr_viewer.training import robomimic

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "quota"
    decoded: list[CameraFrameRef] = []
    measured_sizes: list[int] = []
    real_projection = robomimic.EpisodeProjection
    real_enforce_tree_limit = robomimic.enforce_tree_limit

    class CountingProjection:
        def __init__(self, document: FSRDocument) -> None:
            self._delegate = real_projection(document)

        def camera_rgb_frame(self, ref: CameraFrameRef) -> object:
            decoded.append(ref)
            return self._delegate.camera_rgb_frame(ref)

    def measured_enforce(runtime: TrainingExportRuntime | None, root: Path) -> int:
        measured_sizes.append(sum(path.stat().st_size for path in root.rglob("*") if path.is_file()))
        return real_enforce_tree_limit(runtime, root)

    monkeypatch.setattr(robomimic, "EpisodeProjection", CountingProjection)
    monkeypatch.setattr(robomimic, "enforce_tree_limit", measured_enforce)
    limit = 512 * 1024
    with (
        FSRDocument.open(source) as document,
        pytest.raises(
            ViewerLimitError,
            match=f"exceeds the {limit}-byte export limit",
        ),
    ):
        robomimic.export_robomimic_hdf5(
            document,
            _dataset(document.file_sha256),
            output,
            runtime=TrainingExportRuntime(max_bytes=limit),
        )

    # The episode requires four decoded frame writes.  Conservative admission
    # rejects a later chunk before all four frames are decoded or written.
    assert 0 < len(decoded) < 4
    assert measured_sizes and max(measured_sizes) <= limit
    assert output.is_dir() and not tuple(output.iterdir())


def test_robomimic_cancellation_is_checked_between_camera_decode_and_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastsim_fsr_viewer.training import robomimic

    source = write_fixture(tmp_path / "source.fsr")
    output = tmp_path / "cancelled"
    decoded: list[CameraFrameRef] = []
    real_projection = robomimic.EpisodeProjection

    class CountingProjection:
        def __init__(self, document: FSRDocument) -> None:
            self._delegate = real_projection(document)

        def camera_rgb_frame(self, ref: CameraFrameRef) -> object:
            decoded.append(ref)
            return self._delegate.camera_rgb_frame(ref)

    monkeypatch.setattr(robomimic, "EpisodeProjection", CountingProjection)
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
        robomimic.export_robomimic_hdf5(
            document,
            _dataset(document.file_sha256),
            output,
            runtime=runtime,
        )

    assert len(decoded) == 1
    assert output.is_dir() and not tuple(output.iterdir())


def _dataset(source_sha256: str) -> TrainingDataset:
    steps = (
        _step(0, 0, 0.0, 5, 0.1),
        _step(1, 2, 1.0, 10, 1.1),
        _step(2, 2, 2.0, 10, 2.1),
    )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="source.fsr",
        source_sha256=source_sha256,
        axes=(TrainingAxis("robots.arm/arm/joint", "robots.arm", "arm", "joint", "rad"),),
        cameras=(CameraDescriptor("overview", "cameras.overview.rgb", 320, 180, "srgb"),),
        episodes=(TrainingEpisode(0, "episode-0", 1, steps, True, False),),
        total_steps=3,
        truncated=False,
    )


def _step(index: int, tick: int, state: float, record_sequence: int, action: float) -> TrainingStep:
    return TrainingStep(
        step_index=index,
        generation=1,
        tick=tick,
        sim_time_s=tick / 60,
        anchor_record_sequence=record_sequence,
        state=(state,),
        action=(action,),
        action_valid=(True,),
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
