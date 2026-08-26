"""RLDS episode-step serializer backed by a native TFDS directory."""

from __future__ import annotations

import io
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image  # type: ignore[import-not-found]

from ..errors import ViewerInputError, ViewerLimitError
from .model import CameraDescriptor, CameraFrameRef, TrainingDataset, TrainingEpisode, TrainingStep
from .projection import EpisodeProjection
from .provenance import exporter_identity, selection_metadata
from .registry import TrainingExportRuntime
from .writer_runtime import checkpoint, enforce_tree_limit, report

if TYPE_CHECKING:
    from ..document import FSRDocument

_FORMAT_ID = "rlds-tfds"
_SAFE_FEATURE = re.compile(r"[^A-Za-z0-9_]+")
_SAFE_DATASET = re.compile(r"[^a-z0-9_]+")
_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_TFRECORD_MAX_EPISODE_BYTES = 1_000_000_000
_MIB = 1024 * 1024
_DEFAULT_MAX_EPISODE_WORKING_MEMORY_BYTES = 256 * _MIB
_MAX_EPISODE_WORKING_MEMORY_BYTES = 8 * 1024 * _MIB

# A TFDS Dataset feature must materialize an episode before it can become one
# tf.train.Example.  At serialization time the encoded feature tree, protobuf and
# returned payload can coexist.  Four times the conservative record-size upper
# bound leaves one additional copy of headroom over those three representations.
_TFDS_ENCODE_PEAK_MULTIPLIER = 4
_EPISODE_BASE_BYTES = 64 * 1024
_STEP_BASE_BYTES = 4 * 1024
_STEP_AXIS_BYTES = 64
_IMAGE_FEATURE_OVERHEAD_BYTES = 2 * 1024
_CAMERA_ENCODE_SCRATCH_BYTES = 1 * _MIB
_ACTION_TRANSFORM_BASE_BYTES = 64 * 1024
_ACTION_TRANSFORM_AXIS_BYTES = 128


@dataclass(frozen=True, slots=True)
class _ActionTransform:
    requested: str
    units: tuple[str, ...]
    minimum: tuple[float, ...] = ()
    maximum: tuple[float, ...] = ()
    variable: tuple[bool, ...] = ()

    @property
    def normalized(self) -> bool:
        return self.requested == "minmax"

    def metadata(self) -> dict[str, object]:
        if not self.normalized:
            return {
                "requested": self.requested,
                "stored": "physical",
                "normalization": "none",
                "normalized": False,
                "units": list(self.units),
            }
        return {
            "requested": "minmax",
            "stored": "normalized-minus-one-to-one",
            "normalization": "dataset-axis-minmax",
            "normalized": True,
            "range": [-1.0, 1.0],
            "forward": "stored = 0 when max == min, otherwise 2 * (physical - min) / (max - min) - 1",
            "inverse": "physical = min when max == min, otherwise (stored + 1) * (max - min) / 2 + min",
            "minimum": list(self.minimum),
            "maximum": list(self.maximum),
            "constant_axes": [index for index, is_variable in enumerate(self.variable) if not is_variable],
            "physical_units": list(self.units),
        }


@dataclass(slots=True)
class _EpisodeEncodeBudget:
    """Conservative admission accounting for one materialized RLDS episode.

    This is deliberately an upper-bound model rather than process-RSS sampling:
    it is deterministic, catches an unsafe episode before TFDS asks protobuf to
    duplicate it, and remains effective in containers where RSS limits are not
    observable.  Exact serialized bytes are checked again after serialization.
    """

    episode_id: str
    axis_count: int
    task_bytes: int
    max_record_bytes: int
    max_working_memory_bytes: int
    output_bytes_before_record: int
    runtime: TrainingExportRuntime | None
    resident_bytes: int = 0
    record_upper_bytes: int = _EPISODE_BASE_BYTES

    def reserve_step(self) -> None:
        self.record_upper_bytes += _STEP_BASE_BYTES + self.axis_count * _STEP_AXIS_BYTES + self.task_bytes
        self._enforce()

    def before_camera_encode(self, raw_rgb_bytes: int) -> None:
        # During Pillow encoding the source bytes, decoded RGB image, encoder
        # workspace and output buffer can coexist.  This transient is checked
        # before the frame is decoded or encoded.
        transient_upper = 4 * raw_rgb_bytes + _CAMERA_ENCODE_SCRATCH_BYTES
        self._enforce(transient_bytes=transient_upper)

    def reserve_encoded_image(self, encoded_bytes: int, feature_key_bytes: int) -> None:
        self.record_upper_bytes += encoded_bytes + feature_key_bytes + _IMAGE_FEATURE_OVERHEAD_BYTES
        self._enforce()

    def before_protobuf_serialization(self) -> None:
        self._enforce()

    def validate_serialized_record(self, encoded_bytes: int) -> None:
        if encoded_bytes > self.max_record_bytes:
            self._raise_record_limit(encoded_bytes)
        if self.runtime is not None:
            self.runtime.enforce_bytes(self.output_bytes_before_record + encoded_bytes + 16)

    def _enforce(self, *, transient_bytes: int = 0) -> None:
        if self.record_upper_bytes > self.max_record_bytes:
            self._raise_record_limit(self.record_upper_bytes)
        if self.runtime is not None:
            # Include TFRecord's length and CRC fields.  This aligns the early
            # admission decision with the orchestrator's exact output quota.
            self.runtime.enforce_bytes(self.output_bytes_before_record + self.record_upper_bytes + 16)
        peak_upper = self.resident_bytes + self.record_upper_bytes * _TFDS_ENCODE_PEAK_MULTIPLIER + transient_bytes
        if peak_upper > self.max_working_memory_bytes:
            raise ViewerLimitError(
                f"episode {self.episode_id!r} has an estimated RLDS encode peak of "
                f"{peak_upper} bytes, exceeding the {self.max_working_memory_bytes}-byte "
                "working-memory limit; split the episode/range or explicitly raise "
                "max_episode_working_memory_bytes"
            )

    def _raise_record_limit(self, value: int) -> None:
        raise ViewerLimitError(
            f"episode {self.episode_id!r} has a conservative encoded-record bound of "
            f"{value} bytes, exceeding the {self.max_record_bytes}-byte limit; split "
            "the episode/range or explicitly raise max_episode_encoded_bytes"
        )


def export_rlds_tfds(
    document: FSRDocument,
    dataset: TrainingDataset,
    output_dir: Path,
    *,
    options: Mapping[str, object] | None = None,
    runtime: TrainingExportRuntime | None = None,
) -> Mapping[str, object]:
    """Write an RLDS logical dataset using TFDS' portable folder format.

    Reward and discount are optional in the RLDS specification.  They are omitted
    when the FSR does not contain those semantics instead of being fabricated as
    zeroes or ones.  The provenance manifest records that absence explicitly.
    """

    np, tfds, google_crc32c, ExampleSerializer, epath = _dependencies()
    destination = Path(output_dir)
    _require_empty_directory(destination)
    settings = _options(options)
    cameras = _selected_cameras(dataset, settings)
    camera_keys = _camera_keys(cameras)
    task = _task_value(settings)
    task_bytes = len(task.encode("utf-8")) if task is not None else 0
    _validate_dataset(dataset, cameras)
    invalid_action_values = _count_invalid_transition_actions(dataset)
    if invalid_action_values and settings["invalid_action_policy"] == "reject":
        raise ViewerInputError(
            "RLDS export found transition actions without applied-control provenance; "
            "select bootstrap-hold or choose a range with complete applied controls"
        )
    checkpoint(runtime)

    image_encoding = str(settings.get("image_encoding", "jpeg")).lower()
    if image_encoding not in {"jpeg", "png"}:
        raise ViewerInputError("image_encoding must be 'jpeg' or 'png'")
    jpeg_quality = _integer_option(settings, "jpeg_quality", default=95, minimum=1, maximum=100)
    max_episode_encoded_bytes = _integer_option(
        settings,
        "max_episode_encoded_bytes",
        default=_TFRECORD_MAX_EPISODE_BYTES,
        minimum=1,
        maximum=1_500_000_000,
    )
    max_episode_working_memory_bytes = _integer_option(
        settings,
        "max_episode_working_memory_bytes",
        default=_DEFAULT_MAX_EPISODE_WORKING_MEMORY_BYTES,
        minimum=_MIB,
        maximum=_MAX_EPISODE_WORKING_MEMORY_BYTES,
    )
    action_resident_bytes = _ACTION_TRANSFORM_BASE_BYTES + len(dataset.axes) * _ACTION_TRANSFORM_AXIS_BYTES
    if action_resident_bytes > max_episode_working_memory_bytes:
        raise ViewerLimitError(
            f"RLDS action-transform metadata requires an estimated {action_resident_bytes} bytes, "
            f"exceeding the {max_episode_working_memory_bytes}-byte working-memory limit"
        )
    action_transform = _action_transform(np, dataset, settings, runtime=runtime)
    features = _features(tfds, np, dataset, cameras, camera_keys, task, image_encoding)
    serializer = ExampleSerializer(features.get_serialized_info())
    decoder = EpisodeProjection(document) if cameras else None

    dataset_name = _dataset_name(str(settings["dataset_name"]))
    version = str(settings.get("version", "1.0.0"))
    if not _VERSION.fullmatch(version):
        raise ViewerInputError("RLDS TFDS version must use semantic X.Y.Z syntax")
    template = tfds.core.naming.ShardedFileTemplate(
        data_dir=epath.Path(destination),
        dataset_name=dataset_name,
        split="train",
        filetype_suffix="tfrecord",
    )
    record_path = Path(template.sharded_filepaths(1)[0])
    with record_path.open("wb") as port:
        for episode_index, episode in enumerate(dataset.episodes):
            checkpoint(runtime)
            budget = _EpisodeEncodeBudget(
                episode_id=episode.episode_id,
                axis_count=len(dataset.axes),
                task_bytes=task_bytes,
                max_record_bytes=max_episode_encoded_bytes,
                max_working_memory_bytes=max_episode_working_memory_bytes,
                output_bytes_before_record=port.tell(),
                runtime=runtime,
                resident_bytes=action_resident_bytes,
                record_upper_bytes=(
                    _EPISODE_BASE_BYTES
                    + len(episode.episode_id.encode("utf-8"))
                    + len(dataset.source_sha256.encode("utf-8"))
                    + task_bytes
                ),
            )
            example = _episode_example(
                np,
                decoder,
                episode,
                dataset,
                cameras,
                camera_keys,
                task,
                action_transform,
                image_encoding=image_encoding,
                jpeg_quality=jpeg_quality,
                runtime=runtime,
                budget=budget,
            )
            encoded_features = features.encode_example(example)
            del example
            budget.before_protobuf_serialization()
            checkpoint(runtime)
            encoded = serializer.serialize_example(encoded_features)
            del encoded_features
            budget.validate_serialized_record(len(encoded))
            _write_tfrecord_record(port, encoded, google_crc32c)
            report(
                runtime,
                0.10 + 0.75 * (episode_index + 1) / len(dataset.episodes),
                f"writing RLDS episode {episode_index + 1}/{len(dataset.episodes)}",
            )

    split = tfds.core.SplitInfo(
        name="train",
        shard_lengths=[len(dataset.episodes)],
        num_bytes=record_path.stat().st_size,
        filename_template=template,
    )
    tfds.folder_dataset.write_metadata(
        data_dir=destination,
        features=features,
        split_infos=[split],
        version=version,
        filename_template=template,
        check_data=False,
        description="FastSim FSR episodes exported with the RLDS step contract.",
        homepage="https://github.com/google-research/rlds",
    )
    manifest = _manifest(
        dataset,
        settings,
        cameras,
        camera_keys,
        task,
        dataset_name=dataset_name,
        version=version,
        image_encoding=image_encoding,
        action_encoding=action_transform.metadata(),
        invalid_action_values=invalid_action_values,
    )
    _write_json(destination / "fastsim_export_manifest.json", manifest)
    enforce_tree_limit(runtime, destination)
    report(runtime, 1.0, "RLDS / TFDS dataset ready")
    return {
        "native_format": "RLDS episode-step schema in a TFDS directory",
        "dataset_name": dataset_name,
        "version": version,
        "cameras": [camera.camera_name for camera in cameras],
        "manifest": "fastsim_export_manifest.json",
        "episode_count": len(dataset.episodes),
        "sample_count": dataset.total_steps,
    }


def _dependencies() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import google_crc32c  # type: ignore[import-not-found]
        import numpy as np
        import tensorflow_datasets as tfds  # type: ignore[import-not-found]
        from etils import epath  # type: ignore[import-not-found]
        from tensorflow_datasets.core.example_serializer import (  # type: ignore[import-not-found]
            ExampleSerializer,
        )
    except ImportError as error:  # pragma: no cover - exercised without the optional extra
        raise ViewerInputError(
            'RLDS export requires optional dependencies; install "fastsim-fsr-viewer[training]"'
        ) from error
    return np, tfds, google_crc32c, ExampleSerializer, epath


def _require_empty_directory(path: Path) -> None:
    if path.exists():
        if not path.is_dir():
            raise ViewerInputError(f"training export target is not a directory: {path}")
        if next(path.iterdir(), None) is not None:
            raise ViewerInputError(f"training export target is not empty: {path}")
        return
    path.mkdir(parents=True, exist_ok=False)


def _options(options: Mapping[str, object] | None) -> dict[str, object]:
    result = dict(options or {})
    name = result.get("dataset_name", "fastsim_dataset")
    if not isinstance(name, str) or not name.strip():
        raise ViewerInputError("dataset_name must be a non-empty string")
    result["dataset_name"] = name.strip()
    if result.get("action_encoding", "format-default") not in {"format-default", "physical", "minmax"}:
        raise ViewerInputError("action_encoding must be format-default, physical, or minmax")
    policy = result.get("invalid_action_policy", "bootstrap-hold")
    if policy not in {"bootstrap-hold", "reject"}:
        raise ViewerInputError("invalid_action_policy must be bootstrap-hold or reject")
    result["invalid_action_policy"] = policy
    include_cameras = result.get("include_cameras", True)
    if type(include_cameras) is not bool:
        raise ViewerInputError("include_cameras must be a boolean")
    result["include_cameras"] = include_cameras
    robot_type = result.get("robot_type")
    if robot_type is not None:
        if not isinstance(robot_type, str) or not robot_type.strip():
            raise ViewerInputError("robot_type must be a non-empty string when supplied")
        result["robot_type"] = robot_type.strip()
    return result


def _selected_cameras(
    dataset: TrainingDataset,
    options: Mapping[str, object],
) -> tuple[CameraDescriptor, ...]:
    if options.get("include_cameras", True) is False:
        if options.get("cameras") not in (None, (), []):
            raise ViewerInputError("cameras must be empty when include_cameras is false")
        return ()
    raw = options.get("cameras")
    if raw in (None, (), []):
        return dataset.cameras
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ViewerInputError("cameras must be a sequence of camera names")
    names = tuple(raw)
    if any(not isinstance(name, str) or not name for name in names):
        raise ViewerInputError("each selected camera name must be a non-empty string")
    if len(set(names)) != len(names):
        raise ViewerInputError("selected camera names must be unique")
    by_name = {camera.camera_name: camera for camera in dataset.cameras}
    unknown = tuple(name for name in names if name not in by_name)
    if unknown:
        raise ViewerInputError(f"unknown training cameras: {', '.join(unknown)}")
    return tuple(by_name[name] for name in names)


def _camera_keys(cameras: Sequence[CameraDescriptor]) -> dict[str, str]:
    result: dict[str, str] = {}
    used: set[str] = set()
    for camera in cameras:
        key = _SAFE_FEATURE.sub("_", camera.camera_name).strip("_")
        if not key:
            raise ViewerInputError(f"camera name cannot be represented in RLDS: {camera.camera_name!r}")
        if key in used:
            raise ViewerInputError("selected camera names collide after RLDS feature normalization")
        used.add(key)
        result[camera.camera_name] = key
    return result


def _task_value(options: Mapping[str, object]) -> str | None:
    task = options.get("task")
    if task is None:
        return None
    if not isinstance(task, str) or not task.strip():
        raise ViewerInputError("task must be a non-empty string when supplied")
    return task.strip()


def _dataset_name(value: str) -> str:
    name = _SAFE_DATASET.sub("_", value.strip().lower()).strip("_")
    if not name or not name[0].isalpha():
        raise ViewerInputError("RLDS TFDS dataset_name must begin with a letter")
    return name


def _validate_dataset(dataset: TrainingDataset, cameras: Sequence[CameraDescriptor]) -> None:
    if dataset.total_steps < 1 or not dataset.episodes:
        raise ViewerInputError("training projection contains no steps")
    if not dataset.axes:
        raise ViewerInputError("RLDS export requires at least one state/action axis")
    if dataset.total_steps != sum(len(episode.steps) for episode in dataset.episodes):
        raise ViewerInputError("training projection total_steps does not match its episodes")
    selected = {camera.camera_name for camera in cameras}
    for camera in cameras:
        if camera.width < 1 or camera.height < 1:
            raise ViewerInputError(f"camera {camera.camera_name!r} has invalid dimensions")
    for episode in dataset.episodes:
        if not episode.steps:
            raise ViewerInputError(f"episode {episode.episode_id!r} contains no steps")
        for step in episode.steps:
            _finite_vector(step.state, len(dataset.axes), "state", episode, step)
            _finite_vector(step.action, len(dataset.axes), "action", episode, step)
            if len(step.action_valid) != len(dataset.axes):
                raise ViewerInputError("action_valid is not aligned with the declared axes")
            if step.sim_time_s is None or not math.isfinite(step.sim_time_s):
                raise ViewerInputError("RLDS export requires finite simulation timestamps")
            references = {ref.camera_name: ref for ref in step.camera_frames}
            if len(references) != len(step.camera_frames):
                raise ViewerInputError("a training step contains duplicate camera references")
            missing = tuple(name for name in selected if name not in references)
            if missing:
                raise ViewerInputError(
                    f"episode {episode.episode_id!r} step {step.step_index} is missing cameras: {', '.join(missing)}"
                )


def _count_invalid_transition_actions(dataset: TrainingDataset) -> int:
    return sum(
        sum(not valid for valid in step.action_valid) for episode in dataset.episodes for step in episode.steps[:-1]
    )


def _finite_vector(
    values: Sequence[float | None],
    expected: int,
    name: str,
    episode: TrainingEpisode,
    step: TrainingStep,
) -> None:
    if len(values) != expected:
        raise ViewerInputError(f"{name} is not aligned with the declared axes")
    if any(value is None or not math.isfinite(value) for value in values):
        raise ViewerInputError(f"episode {episode.episode_id!r} step {step.step_index} has incomplete {name} values")


def _features(
    tfds: Any,
    np: Any,
    dataset: TrainingDataset,
    cameras: Sequence[CameraDescriptor],
    camera_keys: Mapping[str, str],
    task: str | None,
    image_encoding: str,
) -> Any:
    observation: dict[str, object] = {
        "state": tfds.features.Tensor(shape=(len(dataset.axes),), dtype=np.float32),
    }
    if cameras:
        observation["images"] = tfds.features.FeaturesDict(
            {
                camera_keys[camera.camera_name]: tfds.features.Image(
                    shape=(camera.height, camera.width, 3),
                    dtype=np.uint8,
                    encoding_format=image_encoding,
                )
                for camera in cameras
            }
        )
    if task is not None:
        observation["language_instruction"] = tfds.features.Text()
    step_features = tfds.features.FeaturesDict(
        {
            "observation": tfds.features.FeaturesDict(observation),
            "action": tfds.features.Tensor(shape=(len(dataset.axes),), dtype=np.float32),
            "action_valid": tfds.features.Tensor(shape=(len(dataset.axes),), dtype=np.bool_),
            "sim_time_s": tfds.features.Scalar(dtype=np.float64),
            "tick": tfds.features.Scalar(dtype=np.int64),
            "is_first": tfds.features.Scalar(dtype=np.bool_),
            "is_last": tfds.features.Scalar(dtype=np.bool_),
            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
            "is_truncated": tfds.features.Scalar(dtype=np.bool_),
        }
    )
    episode_metadata: dict[str, object] = {
        "episode_id": tfds.features.Text(),
        "episode_index": tfds.features.Scalar(dtype=np.int64),
        "generation": tfds.features.Scalar(dtype=np.int64),
        "source_sha256": tfds.features.Text(),
        "terminal": tfds.features.Scalar(dtype=np.bool_),
        "truncated": tfds.features.Scalar(dtype=np.bool_),
    }
    if task is not None:
        episode_metadata["language_instruction"] = tfds.features.Text()
    return tfds.features.FeaturesDict(
        {
            "steps": tfds.features.Dataset(step_features),
            "episode_metadata": tfds.features.FeaturesDict(episode_metadata),
        }
    )


def _action_transform(
    np: Any,
    dataset: TrainingDataset,
    options: Mapping[str, object],
    *,
    runtime: TrainingExportRuntime | None = None,
) -> _ActionTransform:
    requested = options.get("action_encoding", "format-default")
    if requested not in {"format-default", "physical", "minmax"}:
        raise ViewerInputError("action_encoding must be format-default, physical, or minmax")
    units = tuple(axis.unit for axis in dataset.axes)
    if requested != "minmax":
        return _ActionTransform(requested=str(requested), units=units)
    width = len(dataset.axes)
    minimum = [math.inf] * width
    maximum = [-math.inf] * width
    transition_count = 0
    for episode in dataset.episodes:
        checkpoint(runtime)
        for step in episode.steps[:-1]:
            transition_count += 1
            if transition_count % 1_024 == 0:
                checkpoint(runtime)
            for index, value in enumerate(step.action):
                assert value is not None
                minimum[index] = min(minimum[index], value)
                maximum[index] = max(maximum[index], value)
    if transition_count == 0:
        raise ViewerInputError("minmax action encoding requires at least one causal transition")
    epsilon = float(np.finfo(np.float32).eps)
    variable = tuple(high - low > epsilon for low, high in zip(minimum, maximum, strict=True))
    return _ActionTransform(
        requested="minmax",
        units=units,
        minimum=tuple(minimum),
        maximum=tuple(maximum),
        variable=variable,
    )


def _encode_step_action(
    np: Any,
    values: Sequence[float | None],
    transform: _ActionTransform,
) -> Any:
    if not transform.normalized:
        return np.asarray(values, dtype=np.float32)
    encoded = np.empty(len(values), dtype=np.float32)
    for index, value in enumerate(values):
        assert value is not None
        # Preserve the former writer's float32 physical-value rounding before
        # normalization without retaining a dataset-wide raw matrix.
        physical = float(np.float32(value))
        low = transform.minimum[index]
        high = transform.maximum[index]
        if not transform.variable[index]:
            normalized = 0.0
        elif physical == low:
            normalized = -1.0
        elif physical == high:
            normalized = 1.0
        else:
            normalized = 2.0 * (physical - low) / (high - low) - 1.0
            normalized = min(1.0, max(-1.0, normalized))
        encoded[index] = normalized
    return encoded


def _episode_example(
    np: Any,
    decoder: EpisodeProjection | None,
    episode: TrainingEpisode,
    dataset: TrainingDataset,
    cameras: Sequence[CameraDescriptor],
    camera_keys: Mapping[str, str],
    task: str | None,
    action_transform: _ActionTransform,
    *,
    image_encoding: str,
    jpeg_quality: int,
    runtime: TrainingExportRuntime | None,
    budget: _EpisodeEncodeBudget,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "episode_id": episode.episode_id,
        "episode_index": np.int64(episode.episode_index),
        "generation": np.int64(episode.generation),
        "source_sha256": dataset.source_sha256,
        "terminal": np.bool_(episode.terminal),
        "truncated": np.bool_(episode.truncated),
    }
    if task is not None:
        metadata["language_instruction"] = task
    return {
        # tfds.features.Dataset accepts an iterator.  Supplying one avoids a
        # second Python list of raw steps before TFDS performs its unavoidable
        # episode-level materialization.
        "steps": _episode_steps(
            np,
            decoder,
            episode,
            dataset,
            cameras,
            camera_keys,
            task,
            action_transform,
            image_encoding=image_encoding,
            jpeg_quality=jpeg_quality,
            runtime=runtime,
            budget=budget,
        ),
        "episode_metadata": metadata,
    }


def _episode_steps(
    np: Any,
    decoder: EpisodeProjection | None,
    episode: TrainingEpisode,
    dataset: TrainingDataset,
    cameras: Sequence[CameraDescriptor],
    camera_keys: Mapping[str, str],
    task: str | None,
    action_transform: _ActionTransform,
    *,
    image_encoding: str,
    jpeg_quality: int,
    runtime: TrainingExportRuntime | None,
    budget: _EpisodeEncodeBudget,
) -> Any:
    last_index = len(episode.steps) - 1
    for index, step in enumerate(episode.steps):
        checkpoint(runtime)
        budget.reserve_step()
        observation: dict[str, object] = {
            "state": np.asarray(step.state, dtype=np.float32),
        }
        if cameras:
            assert decoder is not None
            images: dict[str, bytes] = {}
            for camera in cameras:
                ref = _camera_ref(step, camera.camera_name)
                expected = camera.width * camera.height * 3
                budget.before_camera_encode(expected)
                frame = decoder.camera_rgb_frame(ref)
                if (
                    frame.width != camera.width
                    or frame.height != camera.height
                    or frame.layout != "HWC"
                    or len(frame.pixels_rgb24) != expected
                ):
                    raise ViewerInputError(
                        f"camera {camera.camera_name!r} changed RGB dimensions or layout during export"
                    )
                encoded = _encode_image(
                    frame.pixels_rgb24,
                    camera.width,
                    camera.height,
                    image_encoding=image_encoding,
                    jpeg_quality=jpeg_quality,
                )
                feature_key = camera_keys[camera.camera_name]
                budget.reserve_encoded_image(
                    len(encoded),
                    len(feature_key.encode("utf-8")),
                )
                images[feature_key] = encoded
            observation["images"] = images
        if task is not None:
            observation["language_instruction"] = task
        is_last = index == last_index
        yield {
            "observation": observation,
            "action": _encode_step_action(np, step.action, action_transform),
            # RLDS defines action as a transition to the next step.  No such
            # transition exists at an is_last boundary, so invalidate every
            # axis there even if FastSim recorded an applied command.
            "action_valid": np.asarray(
                (False,) * len(dataset.axes) if is_last else step.action_valid,
                dtype=np.bool_,
            ),
            "sim_time_s": np.float64(step.sim_time_s),
            "tick": np.int64(step.tick),
            "is_first": np.bool_(index == 0),
            "is_last": np.bool_(is_last),
            "is_terminal": np.bool_(is_last and episode.terminal),
            "is_truncated": np.bool_(is_last and episode.truncated),
        }


def _camera_ref(step: TrainingStep, camera_name: str) -> CameraFrameRef:
    for ref in step.camera_frames:
        if ref.camera_name == camera_name:
            return ref
    raise ViewerInputError(f"training step {step.step_index} is missing camera {camera_name!r}")


def _encode_image(
    pixels_rgb24: bytes,
    width: int,
    height: int,
    *,
    image_encoding: str,
    jpeg_quality: int,
) -> bytes:
    image = Image.frombytes("RGB", (width, height), pixels_rgb24)
    output = io.BytesIO()
    if image_encoding == "jpeg":
        image.save(output, format="JPEG", quality=jpeg_quality, subsampling="4:2:0")
    else:
        image.save(output, format="PNG", compress_level=3)
    return output.getvalue()


def _write_tfrecord_record(port: Any, payload: bytes, google_crc32c: Any) -> None:
    length = struct.pack("<Q", len(payload))
    port.write(length)
    port.write(struct.pack("<I", _masked_crc32c(length, google_crc32c)))
    port.write(payload)
    port.write(struct.pack("<I", _masked_crc32c(payload, google_crc32c)))


def _masked_crc32c(value: bytes, google_crc32c: Any) -> int:
    checksum = int(google_crc32c.value(value))
    return (((checksum >> 15) | (checksum << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _integer_option(
    options: Mapping[str, object],
    key: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = options.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ViewerInputError(f"{key} must be an integer in [{minimum},{maximum}]")
    return value


def _manifest(
    dataset: TrainingDataset,
    options: Mapping[str, object],
    cameras: Sequence[CameraDescriptor],
    camera_keys: Mapping[str, str],
    task: str | None,
    *,
    dataset_name: str,
    version: str,
    image_encoding: str,
    action_encoding: Mapping[str, object],
    invalid_action_values: int,
) -> dict[str, object]:
    return {
        "schema": "fastsim-training-export-manifest/1",
        "format": {
            "id": _FORMAT_ID,
            "specification": "RLDS episode-step schema in a TFDS directory",
            "compatibility": "standard",
            "tfds_version": version,
        },
        "exporter": exporter_identity(),
        "source": {"name": dataset.source_name, "sha256": dataset.source_sha256},
        "selection": selection_metadata(dataset),
        "projection": {
            "schema_version": dataset.schema_version,
            "source_episodes": len(dataset.episodes),
            "episodes": len(dataset.episodes),
            "source_observations": dataset.total_steps,
            "steps": dataset.total_steps,
            "transition_samples": sum(max(0, len(episode.steps) - 1) for episode in dataset.episodes),
            "truncated": dataset.truncated,
        },
        "alignment": {
            "clock": "measured joint-position observation clock",
            "camera": "latest frame at or before the observation tick",
            "state": "measured joint position at the step tick",
            "action": "outgoing position command leading from observation i to observation i+1",
        },
        "semantics": {
            "state": "available",
            "action": "available_with_validity",
            "action_valid": (
                "identifies actually applied values; false values use measured-state bootstrap; "
                "all axes are false on is_last because no next transition exists"
            ),
            "task": "provided" if task is not None else "unavailable",
            "reward": "unavailable_and_omitted",
            "discount": "unavailable_and_omitted",
            "success": "unavailable_and_omitted",
            "terminal": "explicit task terminal only; run completion and reset are not terminal labels",
            "truncation": "source/range boundary preserved separately",
        },
        "action_encoding": dict(action_encoding),
        "action_provenance": {
            "invalid_action_policy": options["invalid_action_policy"],
            "projected_values_without_applied_control": invalid_action_values,
            "final_observation_policy": "retained as is_last with action_valid false",
        },
        "axes": [
            {
                "index": index,
                "name": axis.full_name,
                "entity_id": axis.entity_id,
                "resource_group": axis.resource_group,
                "axis_name": axis.axis_name,
                "unit": axis.unit,
            }
            for index, axis in enumerate(dataset.axes)
        ],
        "cameras": [
            {
                "name": camera.camera_name,
                "stream_id": camera.stream_id,
                "feature": f"observation.images.{camera_keys[camera.camera_name]}",
                "width": camera.width,
                "height": camera.height,
                "color_space": camera.color_space,
                "encoding": image_encoding,
            }
            for camera in cameras
        ],
        "episodes": len(dataset.episodes),
        "steps": dataset.total_steps,
        "dataset_name": dataset_name,
        "requested_dataset_name": options["dataset_name"],
        "task": task,
        "robot_type": options.get("robot_type"),
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


__all__ = ("export_rlds_tfds",)
