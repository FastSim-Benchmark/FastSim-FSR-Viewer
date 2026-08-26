from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from fastsim_recording_format import RGBFrame

from fastsim_fsr_viewer.errors import ViewerInputError, ViewerLimitError
from fastsim_fsr_viewer.training.model import (
    CameraDescriptor,
    CameraFrameRef,
    TrainingAxis,
    TrainingDataset,
    TrainingEpisode,
    TrainingStep,
)
from fastsim_fsr_viewer.training.registry import TrainingExportRuntime


@pytest.fixture(autouse=True)
def _unload_serializer_module() -> object:
    yield
    sys.modules.pop("fastsim_fsr_viewer.training.rlds", None)


class _FakeProjection:
    calls: list[CameraFrameRef] = []

    def __init__(self, _document: object) -> None:
        type(self).calls = []

    def camera_rgb_frame(self, ref: CameraFrameRef) -> RGBFrame:
        type(self).calls.append(ref)
        value = (ref.record_sequence * 17) % 255
        return RGBFrame(4, 4, bytes([value, 255 - value, 63]) * 16)


def _dataset(
    *,
    missing_camera: bool = False,
    camera_size: tuple[int, int] = (4, 4),
) -> TrainingDataset:
    axes = (
        TrainingAxis("robot/arm/joint_a", "robot", "arm", "joint_a", "rad"),
        TrainingAxis("robot/arm/joint_b", "robot", "arm", "joint_b", "rad"),
    )
    camera = CameraDescriptor(
        "front",
        "cameras.front.rgb",
        camera_size[0],
        camera_size[1],
        "srgb",
    )
    sequence = 200
    episodes: list[TrainingEpisode] = []
    for episode_index, generation in enumerate((1, 2)):
        steps: list[TrainingStep] = []
        for step_index in range(2):
            ref = CameraFrameRef("front", camera.stream_id, generation, step_index, step_index / 20, sequence)
            camera_frames = () if missing_camera and episode_index == 0 and step_index == 0 else (ref,)
            steps.append(
                TrainingStep(
                    step_index=step_index,
                    generation=generation,
                    tick=10 + step_index,
                    sim_time_s=step_index / 20,
                    anchor_record_sequence=sequence,
                    state=(episode_index + 0.1 * step_index, 0.5 + step_index),
                    action=(1.0 + episode_index, 2.0 + step_index),
                    action_valid=(step_index > 0, True),
                    camera_frames=camera_frames,
                )
            )
            sequence += 1
        episodes.append(
            TrainingEpisode(
                episode_index=episode_index,
                episode_id=f"run:generation-{generation}",
                generation=generation,
                steps=tuple(steps),
                terminal=episode_index == 0,
                truncated=episode_index == 1,
            )
        )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="synthetic.fsr",
        source_sha256="cd" * 32,
        axes=axes,
        cameras=(camera,),
        episodes=tuple(episodes),
        total_steps=4,
        truncated=True,
    )


def _tfrecord_payloads(path: Path) -> list[bytes]:
    import google_crc32c

    def masked(value: bytes) -> int:
        checksum = int(google_crc32c.value(value))
        return (((checksum >> 15) | (checksum << 17)) + 0xA282EAD8) & 0xFFFFFFFF

    payloads: list[bytes] = []
    with path.open("rb") as port:
        while length_bytes := port.read(8):
            assert len(length_bytes) == 8
            length = struct.unpack("<Q", length_bytes)[0]
            assert struct.unpack("<I", port.read(4))[0] == masked(length_bytes)
            payload = port.read(length)
            assert len(payload) == length
            assert struct.unpack("<I", port.read(4))[0] == masked(payload)
            payloads.append(payload)
    return payloads


def test_export_rlds_tfds_writes_nested_episodes_and_declares_missing_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tfds = pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from tensorflow_datasets.proto import tf_example_pb2

    from fastsim_fsr_viewer.training import rlds

    monkeypatch.setattr(rlds, "EpisodeProjection", _FakeProjection)
    output = tmp_path / "rlds"
    result = rlds.export_rlds_tfds(
        object(),
        _dataset(),
        output,
        options={"dataset_name": "Synthetic Dataset", "cameras": ("front",)},
    )

    assert result["dataset_name"] == "synthetic_dataset"
    assert result["episode_count"] == 2
    assert result["sample_count"] == 4
    assert (output / "dataset_info.json").is_file()
    assert (output / "features.json").is_file()
    record_path = output / "synthetic_dataset-train.tfrecord-00000-of-00001"
    assert record_path.stat().st_size > 0
    assert len(_FakeProjection.calls) == 4

    builder = tfds.builder_from_directory(output)
    assert builder.info.name == "synthetic_dataset"
    assert builder.info.version == "1.0.0"
    assert builder.info.splits["train"].num_examples == 2
    feature_text = str(builder.info.features)
    assert "steps" in feature_text
    assert "action_valid" in feature_text
    assert "is_terminal" in feature_text
    assert "images" in feature_text
    assert "reward" not in feature_text
    assert "discount" not in feature_text

    payloads = _tfrecord_payloads(record_path)
    assert len(payloads) == 2
    first = tf_example_pb2.Example()
    first.ParseFromString(payloads[0])
    fields = first.features.feature
    assert fields["steps/is_first"].int64_list.value == [1, 0]
    assert fields["steps/is_last"].int64_list.value == [0, 1]
    assert fields["steps/is_terminal"].int64_list.value == [0, 1]
    assert fields["steps/is_truncated"].int64_list.value == [0, 0]
    assert fields["steps/action_valid"].int64_list.value == [0, 1, 0, 0]
    assert len(fields["steps/action"].float_list.value) == 4
    images = list(fields["steps/observation/images/front"].bytes_list.value)
    assert len(images) == 2
    assert all(image.startswith(b"\xff\xd8") for image in images)
    assert "steps/observation/language_instruction" not in fields

    second = tf_example_pb2.Example()
    second.ParseFromString(payloads[1])
    assert second.features.feature["steps/is_terminal"].int64_list.value == [0, 0]
    assert second.features.feature["steps/is_truncated"].int64_list.value == [0, 1]

    manifest = json.loads((output / "fastsim_export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "fastsim-training-export-manifest/1"
    assert manifest["format"]["id"] == "rlds-tfds"
    assert manifest["semantics"]["reward"] == "unavailable_and_omitted"
    assert manifest["semantics"]["discount"] == "unavailable_and_omitted"
    assert manifest["semantics"]["task"] == "unavailable"
    assert manifest["action_encoding"]["requested"] == "format-default"
    assert manifest["action_encoding"]["stored"] == "physical"
    assert manifest["action_encoding"]["normalization"] == "none"
    assert manifest["action_encoding"]["normalized"] is False
    assert manifest["cameras"][0]["feature"] == "observation.images.front"


def test_export_rlds_tfds_includes_user_supplied_task_and_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from tensorflow_datasets.proto import tf_example_pb2

    from fastsim_fsr_viewer.training import rlds

    monkeypatch.setattr(rlds, "EpisodeProjection", _FakeProjection)
    output = tmp_path / "rlds"
    rlds.export_rlds_tfds(
        object(),
        _dataset(),
        output,
        options={
            "dataset_name": "synthetic",
            "task": "pick the red cube",
            "robot_type": "droid",
            "image_encoding": "png",
            "action_encoding": "minmax",
        },
    )

    record_path = output / "synthetic-train.tfrecord-00000-of-00001"
    example = tf_example_pb2.Example()
    example.ParseFromString(_tfrecord_payloads(record_path)[0])
    fields = example.features.feature
    assert list(fields["steps/observation/language_instruction"].bytes_list.value) == [
        b"pick the red cube",
        b"pick the red cube",
    ]
    assert list(fields["episode_metadata/language_instruction"].bytes_list.value) == [b"pick the red cube"]
    assert all(
        image.startswith(b"\x89PNG\r\n\x1a\n") for image in fields["steps/observation/images/front"].bytes_list.value
    )
    manifest = json.loads((output / "fastsim_export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["semantics"]["task"] == "provided"
    assert manifest["task"] == "pick the red cube"
    assert manifest["robot_type"] == "droid"
    assert manifest["cameras"][0]["encoding"] == "png"
    assert manifest["action_encoding"]["stored"] == "normalized-minus-one-to-one"
    assert manifest["action_encoding"]["normalization"] == "dataset-axis-minmax"
    assert manifest["action_encoding"]["minimum"] == [1.0, 2.0]
    assert manifest["action_encoding"]["maximum"] == [2.0, 2.0]
    actions = list(example.features.feature["steps/action"].float_list.value)
    assert actions == [-1.0, 0.0, -1.0, 0.0]


def test_export_rlds_tfds_rejects_missing_selected_camera_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from fastsim_fsr_viewer.training import rlds

    monkeypatch.setattr(rlds, "EpisodeProjection", _FakeProjection)
    output = tmp_path / "rlds"
    with pytest.raises(ViewerInputError, match="missing cameras"):
        rlds.export_rlds_tfds(object(), _dataset(missing_camera=True), output)
    assert output.is_dir()
    assert list(output.iterdir()) == []


def test_export_rlds_tfds_rejects_unsafe_camera_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from fastsim_fsr_viewer.training import rlds

    monkeypatch.setattr(rlds, "EpisodeProjection", _FakeProjection)
    output = tmp_path / "rlds"
    with pytest.raises(ViewerLimitError, match="estimated RLDS encode peak"):
        rlds.export_rlds_tfds(
            object(),
            _dataset(camera_size=(1024, 1024)),
            output,
            options={
                "dataset_name": "synthetic",
                "max_episode_working_memory_bytes": 1024 * 1024,
            },
        )

    # The descriptor-level transient bound rejects the episode before allocating
    # or decoding even one large camera frame.
    assert _FakeProjection.calls == []


def test_export_rlds_tfds_applies_runtime_quota_during_episode_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from fastsim_fsr_viewer.training import rlds

    monkeypatch.setattr(rlds, "EpisodeProjection", _FakeProjection)
    output = tmp_path / "rlds"
    runtime = TrainingExportRuntime(max_bytes=1)
    with pytest.raises(ViewerLimitError, match="exceeds the 1-byte export limit"):
        rlds.export_rlds_tfds(
            object(),
            _dataset(),
            output,
            options={"dataset_name": "synthetic"},
            runtime=runtime,
        )

    # Quota admission happens while the first step is reserved, before camera
    # decode and before protobuf serialization can create a large payload copy.
    assert _FakeProjection.calls == []


def test_export_rlds_tfds_stops_as_encoded_frames_accumulate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from fastsim_fsr_viewer.training import rlds

    monkeypatch.setattr(rlds, "EpisodeProjection", _FakeProjection)
    monkeypatch.setattr(
        rlds,
        "_encode_image",
        lambda *_args, **_kwargs: b"x" * (600 * 1024),
    )
    output = tmp_path / "rlds"
    with pytest.raises(ViewerLimitError, match="estimated RLDS encode peak"):
        rlds.export_rlds_tfds(
            object(),
            _dataset(),
            output,
            options={
                "dataset_name": "synthetic",
                "max_episode_working_memory_bytes": 4 * 1024 * 1024,
            },
        )

    # One encoded frame is admitted, then the second crosses the conservative
    # peak bound while TFDS is consuming the iterator.  No TFRecord payload was
    # serialized or written.
    assert len(_FakeProjection.calls) == 2
    record = output / "synthetic-train.tfrecord-00000-of-00001"
    assert record.stat().st_size == 0


def test_rlds_minmax_scans_large_dataset_without_numpy_materialization() -> None:
    from fastsim_fsr_viewer.training import rlds

    class StatsOnlyNumpy:
        float32 = np.float32

        @staticmethod
        def finfo(dtype: object) -> object:
            return np.finfo(dtype)

        @staticmethod
        def asarray(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("minmax statistics must not materialize a dataset-wide ndarray")

    dataset = _many_episode_numeric_dataset(episode_count=2_048)
    transform = rlds._action_transform(
        StatsOnlyNumpy(),
        dataset,
        {"action_encoding": "minmax"},
    )

    assert transform.minimum == (0.0, -2047.0)
    assert transform.maximum == (2047.0, 0.0)
    assert transform.metadata()["minimum"] == [0.0, -2047.0]
    assert transform.metadata()["maximum"] == [2047.0, 0.0]


def test_rlds_rejects_wide_action_statistics_before_building_tfds_features(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from fastsim_fsr_viewer.training import rlds

    output = tmp_path / "wide"
    with pytest.raises(ViewerLimitError, match="action-transform metadata"):
        rlds.export_rlds_tfds(
            object(),
            _wide_numeric_dataset(width=8_000),
            output,
            options={
                "dataset_name": "wide",
                "include_cameras": False,
                "action_encoding": "minmax",
                "max_episode_working_memory_bytes": 1024 * 1024,
            },
        )

    assert output.is_dir() and not tuple(output.iterdir())


def test_rlds_counts_streamed_step_actions_in_episode_memory_limit(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("google_crc32c")
    from fastsim_fsr_viewer.training import rlds

    output = tmp_path / "long"
    with pytest.raises(ViewerLimitError, match="estimated RLDS encode peak"):
        rlds.export_rlds_tfds(
            object(),
            _long_numeric_dataset(step_count=100),
            output,
            options={
                "dataset_name": "long",
                "include_cameras": False,
                "max_episode_working_memory_bytes": 1024 * 1024,
            },
        )

    record = output / "long-train.tfrecord-00000-of-00001"
    assert record.stat().st_size == 0


def _many_episode_numeric_dataset(*, episode_count: int) -> TrainingDataset:
    axes = (
        TrainingAxis("robot/arm/joint_a", "robot", "arm", "joint_a", "rad"),
        TrainingAxis("robot/arm/joint_b", "robot", "arm", "joint_b", "rad"),
    )
    episodes = tuple(
        TrainingEpisode(
            episode_index=index,
            episode_id=f"episode-{index}",
            generation=index,
            steps=(
                _numeric_step(index * 2, (float(index), float(-index))),
                # Episode-final actions are structural, not causal fit values.
                _numeric_step(index * 2 + 1, (1_000_000.0, -1_000_000.0)),
            ),
            terminal=False,
            truncated=True,
        )
        for index in range(episode_count)
    )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="large.fsr",
        source_sha256="ab" * 32,
        axes=axes,
        cameras=(),
        episodes=episodes,
        total_steps=episode_count * 2,
        truncated=True,
    )


def _wide_numeric_dataset(*, width: int) -> TrainingDataset:
    axes = tuple(
        TrainingAxis(f"robot/arm/joint_{index}", "robot", "arm", f"joint_{index}", "rad") for index in range(width)
    )
    zeroes = (0.0,) * width
    ones = (1.0,) * width
    steps = (
        _numeric_step(0, zeroes),
        _numeric_step(1, ones),
    )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="wide.fsr",
        source_sha256="ef" * 32,
        axes=axes,
        cameras=(),
        episodes=(TrainingEpisode(0, "wide", 1, steps, False, True),),
        total_steps=2,
        truncated=True,
    )


def _long_numeric_dataset(*, step_count: int) -> TrainingDataset:
    axis = TrainingAxis("robot/arm/joint", "robot", "arm", "joint", "rad")
    steps = tuple(_numeric_step(index, (float(index),)) for index in range(step_count))
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="long.fsr",
        source_sha256="12" * 32,
        axes=(axis,),
        cameras=(),
        episodes=(TrainingEpisode(0, "long", 1, steps, False, True),),
        total_steps=step_count,
        truncated=True,
    )


def _numeric_step(index: int, values: tuple[float, ...]) -> TrainingStep:
    return TrainingStep(
        step_index=index,
        generation=1,
        tick=index,
        sim_time_s=index / 60,
        anchor_record_sequence=index,
        state=values,
        action=values,
        action_valid=(True,) * len(values),
        camera_frames=(),
    )
