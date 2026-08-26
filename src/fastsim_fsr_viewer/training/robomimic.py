"""Robomimic-compatible HDF5 serialization for projected FSR episodes.

The serializer deliberately omits rewards and dones when the source recording does
not contain those semantics.  It never turns a FastSim completion status into a
training reward or termination label.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastsim_recording_format import RGBFrame

from ..document import FSRDocument
from ..errors import ViewerInputError
from .model import CameraDescriptor, CameraFrameRef, TrainingDataset, TrainingEpisode, TrainingStep
from .projection import EpisodeProjection
from .provenance import exporter_identity, selection_metadata
from .registry import TrainingExportRuntime
from .writer_runtime import checkpoint, enforce_tree_limit, report

_FORMAT = "robomimic-hdf5"
_PROFILE = "fastsim-robomimic-hdf5-compatible/1"
_MANIFEST = "fastsim_export_manifest.json"
_NUMERIC_BATCH_TRANSITIONS = 64
_HDF5_CHECKPOINT_WRITES = 16
_HDF5_CHECKPOINT_PENDING_BYTES = 32 * 1024 * 1024
_HDF5_WRITE_OVERHEAD_BYTES = 64 * 1024


@dataclass(slots=True)
class _IncrementalHDF5Gate:
    """Bound unflushed HDF5 writes against the shared export quota.

    HDF5 may retain compressed chunks and metadata in userspace until ``flush``.
    The gate therefore admits each write using the last measured tree size plus
    a conservative upper bound for all writes still pending in that window.
    """

    output: Any
    root: Path
    runtime: TrainingExportRuntime | None
    committed_bytes: int = 0
    pending_upper_bytes: int = 0
    pending_writes: int = 0

    def flush(self) -> None:
        checkpoint(self.runtime)
        self.output.flush()
        if self.runtime is not None:
            self.committed_bytes = enforce_tree_limit(self.runtime, self.root)
        self.pending_upper_bytes = 0
        self.pending_writes = 0
        checkpoint(self.runtime)

    def reserve(self, payload_bytes: int) -> None:
        checkpoint(self.runtime)
        if payload_bytes < 0:
            raise ValueError("HDF5 payload size must not be negative")
        if self.runtime is None:
            return
        # zlib's worst-case growth is below 0.1%; LZF/HDF5 can store an
        # incompressible chunk unfiltered.  The proportional margin plus fixed
        # metadata allowance therefore remains conservative for either path.
        addition = payload_bytes + payload_bytes // 1000 + _HDF5_WRITE_OVERHEAD_BYTES
        self.runtime.enforce_bytes(self.committed_bytes + self.pending_upper_bytes + addition)
        self.pending_upper_bytes += addition

    def written(self) -> None:
        checkpoint(self.runtime)
        if self.runtime is None:
            return
        self.pending_writes += 1
        if self.pending_writes >= _HDF5_CHECKPOINT_WRITES or self.pending_upper_bytes >= _HDF5_CHECKPOINT_PENDING_BYTES:
            self.flush()


def export_robomimic_hdf5(
    document: FSRDocument,
    dataset: TrainingDataset,
    output_dir: Path,
    *,
    options: Mapping[str, object] | None = None,
    runtime: TrainingExportRuntime | None = None,
) -> Mapping[str, object]:
    """Write a Robomimic-compatible HDF5 dataset below an empty output directory.

    Each episode is converted to adjacent state transitions.  Consequently an
    episode with ``N`` projected steps contains ``N - 1`` samples: step ``i`` is
    ``obs`` and step ``i + 1`` is ``next_obs``.  This avoids fabricating a terminal
    next observation.
    """

    _require_inputs(document, dataset)
    settings = _options(options)
    root = _prepare_output_dir(Path(output_dir))
    target = root / settings["file_name"]
    staging = root / f".{settings['file_name']}.part"
    manifest_path = root / _MANIFEST
    projection = EpisodeProjection(document)
    transition_counts = tuple(max(0, len(episode.steps) - 1) for episode in dataset.episodes)
    total = sum(transition_counts)
    if total == 0:
        raise ViewerInputError("Robomimic export requires at least one adjacent-step transition")

    selected_cameras = _selected_cameras(
        dataset,
        settings["cameras"],
        include_cameras=settings["include_cameras"],
    )
    invalid_action_values = _count_invalid_actions(dataset, drop_episode_last=True)
    action_policy = settings["invalid_action_policy"]
    if invalid_action_values and action_policy == "reject":
        raise ViewerInputError(
            "Robomimic export found projected actions without applied-control provenance; "
            "select bootstrap-hold or choose a range with complete applied controls"
        )
    action_transform = _action_transform(dataset, settings["action_encoding"])

    manifest = _manifest(
        dataset,
        artifact=target.name,
        sample_count=total,
        transition_counts=transition_counts,
        invalid_action_policy=action_policy,
        invalid_action_values=invalid_action_values,
        numeric_dtype=settings["numeric_dtype"],
        selected_cameras=selected_cameras,
        settings=settings,
        action_transform=action_transform,
    )
    try:
        np, h5py = _dependencies()
        dtype = np.dtype(settings["numeric_dtype"])
        with h5py.File(staging, "w") as output:
            data = output.create_group("data", track_order=True)
            data.attrs["env_args"] = json.dumps(settings["env_args"], sort_keys=True, separators=(",", ":"))
            data.attrs["total"] = total
            data.attrs["fastsim_compatibility_profile"] = _PROFILE
            data.attrs["fastsim_missing_semantics"] = json.dumps(
                {"rewards": "absent", "terminations": "absent"}, sort_keys=True, separators=(",", ":")
            )
            data.attrs["fastsim_action_normalization"] = json.dumps(
                manifest["action_provenance"], sort_keys=True, separators=(",", ":")
            )
            data.attrs["fastsim_axis_names"] = json.dumps(
                [axis.full_name for axis in dataset.axes], separators=(",", ":")
            )
            gate = _IncrementalHDF5Gate(output=output, root=root, runtime=runtime)
            gate.flush()
            completed = 0
            for episode, count in zip(dataset.episodes, transition_counts, strict=True):
                checkpoint(runtime)
                if count == 0:
                    continue
                _write_episode(
                    data,
                    episode,
                    dataset,
                    projection,
                    selected_cameras,
                    np=np,
                    dtype=dtype,
                    compression=settings["compression"],
                    action_transform=action_transform,
                    runtime=runtime,
                    gate=gate,
                )
                completed += count
                gate.flush()
                report(runtime, 0.90 * completed / total, f"writing robomimic transitions ({completed}/{total})")
        os.replace(staging, target)
        _write_manifest(manifest_path, manifest)
        enforce_tree_limit(runtime, root)
        report(runtime, 1.0, "robomimic HDF5 dataset ready")
    except BaseException:
        staging.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        raise
    return {
        "native_format": "robomimic HDF5 dataset structure",
        "compatibility": "compatibility-profile",
        "compatibility_profile": _PROFILE,
        "artifact": target.name,
        "manifest": manifest_path.name,
        "episode_count": sum(count > 0 for count in transition_counts),
        "sample_count": total,
    }


def _write_episode(
    data: Any,
    episode: TrainingEpisode,
    dataset: TrainingDataset,
    projection: EpisodeProjection,
    selected_cameras: tuple[CameraDescriptor, ...],
    *,
    np: Any,
    dtype: Any,
    compression: str | None,
    action_transform: Mapping[str, object],
    runtime: TrainingExportRuntime | None,
    gate: _IncrementalHDF5Gate,
) -> None:
    count = len(episode.steps) - 1
    group = data.create_group(f"demo_{episode.episode_index}", track_order=True)
    group.attrs["num_samples"] = count
    group.attrs["fastsim_episode_id"] = episode.episode_id
    group.attrs["fastsim_generation"] = episode.generation
    group.attrs["fastsim_terminal_metadata"] = bool(episode.terminal)
    group.attrs["fastsim_truncated_metadata"] = bool(episode.truncated)
    observations = group.create_group("obs", track_order=True)
    next_observations = group.create_group("next_obs", track_order=True)
    width = len(dataset.axes)
    numeric_chunks = (min(count, _NUMERIC_BATCH_TRANSITIONS), width)
    states = group.create_dataset(
        "states",
        shape=(count, width),
        dtype=dtype,
        chunks=numeric_chunks,
        compression=compression,
    )
    actions = group.create_dataset(
        "actions",
        shape=(count, width),
        dtype=dtype,
        chunks=numeric_chunks,
        compression=compression,
    )
    action_valid = group.create_dataset(
        "action_valid",
        shape=(count, width),
        dtype=np.bool_,
        chunks=numeric_chunks,
        compression=compression,
    )
    observation_states = observations.create_dataset(
        "state",
        shape=(count, width),
        dtype=dtype,
        chunks=numeric_chunks,
        compression=compression,
    )
    next_observation_states = next_observations.create_dataset(
        "state",
        shape=(count, width),
        dtype=dtype,
        chunks=numeric_chunks,
        compression=compression,
    )
    gate.flush()
    _write_numeric_batches(
        states,
        actions,
        action_valid,
        observation_states,
        next_observation_states,
        episode,
        width=width,
        np=np,
        dtype=dtype,
        action_transform=action_transform,
        runtime=runtime,
        gate=gate,
    )

    for camera in selected_cameras:
        obs_images = observations.create_dataset(
            camera.camera_name,
            shape=(count, camera.height, camera.width, 3),
            dtype="u1",
            chunks=(1, camera.height, camera.width, 3),
            compression=compression,
        )
        next_images = next_observations.create_dataset(
            camera.camera_name,
            shape=(count, camera.height, camera.width, 3),
            dtype="u1",
            chunks=(1, camera.height, camera.width, 3),
            compression=compression,
        )
        gate.flush()
        image_bytes = camera.height * camera.width * 3
        for index in range(count):
            checkpoint(runtime)
            gate.reserve(image_bytes)
            observation = _camera_array(projection, _camera_ref(episode.steps[index], camera), camera, np)
            checkpoint(runtime)
            obs_images[index] = observation
            gate.written()

            gate.reserve(image_bytes)
            next_observation = _camera_array(projection, _camera_ref(episode.steps[index + 1], camera), camera, np)
            checkpoint(runtime)
            next_images[index] = next_observation
            gate.written()


def _write_numeric_batches(
    states: Any,
    actions: Any,
    action_valid: Any,
    observation_states: Any,
    next_observation_states: Any,
    episode: TrainingEpisode,
    *,
    width: int,
    np: Any,
    dtype: Any,
    action_transform: Mapping[str, object],
    runtime: TrainingExportRuntime | None,
    gate: _IncrementalHDF5Gate,
) -> None:
    count = len(episode.steps) - 1
    for start in range(0, count, _NUMERIC_BATCH_TRANSITIONS):
        checkpoint(runtime)
        stop = min(count, start + _NUMERIC_BATCH_TRANSITIONS)
        batch_count = stop - start
        state_values = np.empty((batch_count, width), dtype=dtype)
        action_values = np.empty_like(state_values)
        valid_values = np.empty((batch_count, width), dtype=np.bool_)
        next_state_values = np.empty_like(state_values)
        for offset, index in enumerate(range(start, stop)):
            checkpoint(runtime)
            state_values[offset] = _numeric_vector(episode.steps[index].state, width, "state", np, dtype)
            action = _numeric_vector(episode.steps[index].action, width, "action", np, dtype)
            action_values[offset] = _encode_action(
                action,
                action_transform,
                np=np,
                dtype=dtype,
            )
            valid_values[offset] = np.asarray(
                episode.steps[index].action_valid,
                dtype=np.bool_,
            )
            next_state_values[offset] = _numeric_vector(
                episode.steps[index + 1].state,
                width,
                "next state",
                np,
                dtype,
            )
        selected = slice(start, stop)
        _write_hdf5_slice(states, selected, state_values, gate)
        _write_hdf5_slice(actions, selected, action_values, gate)
        _write_hdf5_slice(action_valid, selected, valid_values, gate)
        _write_hdf5_slice(observation_states, selected, state_values, gate)
        _write_hdf5_slice(next_observation_states, selected, next_state_values, gate)


def _write_hdf5_slice(target: Any, selected: slice | int, values: Any, gate: _IncrementalHDF5Gate) -> None:
    gate.reserve(int(values.nbytes))
    target[selected] = values
    gate.written()


def _camera_ref(step: TrainingStep, camera: CameraDescriptor) -> CameraFrameRef:
    matches = tuple(frame for frame in step.camera_frames if frame.camera_name == camera.camera_name)
    if len(matches) != 1:
        raise ViewerInputError(
            f"training step {step.step_index} requires exactly one frame for camera {camera.camera_name!r}"
        )
    frame = matches[0]
    if frame.stream_id != camera.stream_id:
        raise ViewerInputError(f"camera {camera.camera_name!r} frame references an unexpected stream")
    return frame


def _camera_array(
    projection: EpisodeProjection,
    ref: CameraFrameRef,
    descriptor: CameraDescriptor,
    np: Any,
) -> Any:
    frame = projection.camera_rgb_frame(ref)
    if not isinstance(frame, RGBFrame):
        raise ViewerInputError(f"camera {descriptor.camera_name!r} did not decode to RGBFrame")
    if frame.width != descriptor.width or frame.height != descriptor.height:
        raise ViewerInputError(f"camera {descriptor.camera_name!r} dimensions changed during export")
    if frame.layout != "HWC" or frame.color_space.lower() != descriptor.color_space.lower():
        raise ViewerInputError(f"camera {descriptor.camera_name!r} RGB contract differs from its descriptor")
    expected = descriptor.width * descriptor.height * 3
    if len(frame.pixels_rgb24) != expected:
        raise ViewerInputError(f"camera {descriptor.camera_name!r} RGB payload length is invalid")
    return np.frombuffer(frame.pixels_rgb24, dtype=np.uint8).reshape(descriptor.height, descriptor.width, 3)


def _numeric_vector(values: Sequence[float | None], width: int, label: str, np: Any, dtype: Any) -> Any:
    if len(values) != width or any(value is None or not math.isfinite(value) for value in values):
        raise ViewerInputError(f"{label} must contain {width} finite values")
    return np.asarray(values, dtype=dtype)


def _count_invalid_actions(dataset: TrainingDataset, *, drop_episode_last: bool) -> int:
    return sum(
        sum(not valid for valid in step.action_valid)
        for episode in dataset.episodes
        for step in (episode.steps[:-1] if drop_episode_last else episode.steps)
    )


def _action_transform(dataset: TrainingDataset, requested: str) -> dict[str, object]:
    width = len(dataset.axes)
    minimum = [math.inf] * width
    maximum = [-math.inf] * width
    for episode in dataset.episodes:
        for step in episode.steps[:-1]:
            if len(step.action) != width:
                raise ViewerInputError(f"action must contain {width} values")
            for index, value in enumerate(step.action):
                if value is None or not math.isfinite(value):
                    raise ViewerInputError(f"action must contain {width} finite values")
                minimum[index] = min(minimum[index], value)
                maximum[index] = max(maximum[index], value)
    if requested == "physical":
        if any(low < -1.0 or high > 1.0 for low, high in zip(minimum, maximum, strict=True)):
            raise ViewerInputError("Robomimic requires actions in [-1,1]; use format-default or minmax normalization")
        return {
            "requested": requested,
            "stored": "physical",
            "normalization": "none",
            "normalized": False,
            "range_constraint": [-1.0, 1.0],
            "minimum": minimum,
            "maximum": maximum,
            "physical_units": [axis.unit for axis in dataset.axes],
        }
    spans = [high - low for low, high in zip(minimum, maximum, strict=True)]
    return {
        "requested": requested,
        "stored": "normalized-minus-one-to-one",
        "normalization": "dataset-axis-minmax",
        "normalized": True,
        "range": [-1.0, 1.0],
        "forward": "stored = 0 when max == min, otherwise 2 * (physical - min) / (max - min) - 1",
        "inverse": "physical = min when max == min, otherwise (stored + 1) * (max - min) / 2 + min",
        "minimum": minimum,
        "maximum": maximum,
        "constant_axes": [index for index, span in enumerate(spans) if span == 0.0],
        "physical_units": [axis.unit for axis in dataset.axes],
    }


def _encode_action(values: Any, transform: Mapping[str, object], *, np: Any, dtype: Any) -> Any:
    if not transform["normalized"]:
        return values
    minimum = np.asarray(transform["minimum"], dtype=np.float64)
    maximum = np.asarray(transform["maximum"], dtype=np.float64)
    span = maximum - minimum
    physical = np.asarray(values, dtype=np.float64)
    encoded = np.zeros_like(physical, dtype=np.float64)
    np.divide(2.0 * (physical - minimum), span, out=encoded, where=span != 0)
    encoded[span != 0] -= 1.0
    encoded = np.clip(encoded, -1.0, 1.0)
    tolerance = 4.0 * np.finfo(dtype).eps
    encoded = np.where(np.isclose(physical, minimum, rtol=tolerance, atol=tolerance), -1.0, encoded)
    encoded = np.where(np.isclose(physical, maximum, rtol=tolerance, atol=tolerance), 1.0, encoded)
    encoded = np.where(span == 0, 0.0, encoded)
    return encoded.astype(dtype, copy=False)


def _manifest(
    dataset: TrainingDataset,
    *,
    artifact: str,
    sample_count: int,
    transition_counts: Sequence[int],
    invalid_action_policy: str,
    invalid_action_values: int,
    numeric_dtype: str,
    selected_cameras: Sequence[CameraDescriptor],
    settings: Mapping[str, Any],
    action_transform: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema": "fastsim-training-export-manifest/1",
        "format": {
            "id": _FORMAT,
            "specification": "robomimic HDF5 dataset structure",
            "compatibility": "compatibility-profile",
            "profile": _PROFILE,
        },
        "exporter": exporter_identity(),
        "artifact": artifact,
        "source": {
            "name": dataset.source_name,
            "sha256": dataset.source_sha256,
            "training_schema": dataset.schema_version,
            "truncated": dataset.truncated,
        },
        "selection": selection_metadata(dataset),
        "layout": {
            "episode_count": sum(count > 0 for count in transition_counts),
            "sample_count": sample_count,
            "transition_projection": "adjacent_steps; final projected step is not emitted as a transition",
            "state_dtype": numeric_dtype,
            "image_dtype": "uint8",
            "image_layout": "HWC",
            "action_valid": "data/demo_N/action_valid",
        },
        "projection": {
            "schema_version": dataset.schema_version,
            "strategy": "adjacent projected steps",
            "source_episodes": len(dataset.episodes),
            "source_observations": dataset.total_steps,
            "episodes": sum(count > 0 for count in transition_counts),
            "transition_samples": sample_count,
            "truncated": dataset.truncated,
        },
        "alignment": {
            "clock": "measured joint-position observation clock",
            "camera": "latest frame at or before the observation tick",
            "state": "measured joint position at the step tick",
            "action": "outgoing position command leading from observation i to next_obs",
        },
        "steps": sample_count,
        "cameras": [camera.camera_name for camera in selected_cameras],
        "axes": [
            {
                "name": axis.full_name,
                "entity_id": axis.entity_id,
                "resource_group": axis.resource_group,
                "axis_name": axis.axis_name,
                "unit": axis.unit,
            }
            for axis in dataset.axes
        ],
        "episodes": [
            {
                "episode_index": episode.episode_index,
                "episode_id": episode.episode_id,
                "generation": episode.generation,
                "projected_steps": len(episode.steps),
                "samples": count,
                "terminal_metadata": episode.terminal,
                "truncated_metadata": episode.truncated,
            }
            for episode, count in zip(dataset.episodes, transition_counts, strict=True)
            if count > 0
        ],
        "semantic_fields": {
            "rewards": {"included": False, "reason": "FSR projection has no reward semantics"},
            "terminations": {
                "included": False,
                "reason": "episode terminal metadata is not serialized as per-step dones",
            },
        },
        "semantics": {
            "state": "available",
            "action": "available_with_validity",
            "action_valid": "data/demo_N/action_valid",
            "reward": "unavailable",
            "discount": "unavailable",
            "success": "unavailable",
            "terminal": "explicit task terminal only; per-step dones omitted",
            "truncation": "source/range boundary retained in episode attributes",
            "task": "provided" if settings["task"] is not None else "unavailable",
        },
        "task": settings["task"],
        "robot_type": settings["robot_type"],
        "action_provenance": {
            "source": "FastSim projected applied joint-position control",
            **action_transform,
            "invalid_action_policy": invalid_action_policy,
            "projected_values_without_applied_control": invalid_action_values,
        },
        "action_encoding": dict(action_transform),
    }


def _options(options: Mapping[str, object] | None) -> dict[str, Any]:
    values = dict(options or {})
    allowed = {
        "file_name",
        "numeric_dtype",
        "compression",
        "invalid_action_policy",
        "include_cameras",
        "env_args",
        "dataset_name",
        "cameras",
        "task",
        "robot_type",
        "action_encoding",
    }
    unknown = set(values).difference(allowed)
    if unknown:
        raise ValueError(f"unsupported Robomimic export options: {', '.join(sorted(unknown))}")
    file_name = values.get("file_name", "dataset.hdf5")
    if not isinstance(file_name, str) or Path(file_name).name != file_name or not file_name.endswith((".hdf5", ".h5")):
        raise ValueError("file_name must be a basename ending in .hdf5 or .h5")
    numeric_dtype = values.get("numeric_dtype", "float32")
    if numeric_dtype not in {"float32", "float64"}:
        raise ValueError("numeric_dtype must be float32 or float64")
    compression = values.get("compression", "gzip")
    if compression not in {None, "gzip", "lzf"}:
        raise ValueError("compression must be gzip, lzf or None")
    action_policy = values.get("invalid_action_policy", "bootstrap-hold")
    if action_policy not in {"reject", "bootstrap-hold"}:
        raise ValueError("invalid_action_policy must be bootstrap-hold or reject")
    include_cameras = values.get("include_cameras", True)
    if type(include_cameras) is not bool:
        raise ValueError("include_cameras must be a boolean")
    env_args = values.get(
        "env_args",
        {"env_name": "FastSim", "env_type": "fastsim_offline_recording", "env_kwargs": {}},
    )
    if not isinstance(env_args, Mapping):
        raise ValueError("env_args must be a JSON-compatible mapping")
    try:
        detached_env_args = json.loads(json.dumps(dict(env_args), allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("env_args must be JSON-compatible and finite") from error
    cameras = values.get("cameras", ())
    if not isinstance(cameras, (tuple, list)) or not all(isinstance(camera, str) for camera in cameras):
        raise ValueError("cameras must be a string sequence")
    task = values.get("task")
    robot_type = values.get("robot_type")
    if task is not None and not isinstance(task, str):
        raise ValueError("task must be a string or None")
    if robot_type is not None and not isinstance(robot_type, str):
        raise ValueError("robot_type must be a string or None")
    action_encoding = values.get("action_encoding", "format-default")
    if action_encoding not in {"format-default", "physical", "minmax"}:
        raise ViewerInputError("Robomimic action_encoding must be format-default, physical or minmax")
    return {
        "file_name": file_name,
        "numeric_dtype": numeric_dtype,
        "compression": compression,
        "invalid_action_policy": action_policy,
        "include_cameras": include_cameras,
        "env_args": detached_env_args,
        "dataset_name": values.get("dataset_name", "fastsim_dataset"),
        "cameras": tuple(cameras),
        "task": task,
        "robot_type": robot_type,
        "action_encoding": action_encoding,
    }


def _selected_cameras(
    dataset: TrainingDataset,
    selected: Sequence[str],
    *,
    include_cameras: bool,
) -> tuple[CameraDescriptor, ...]:
    if not include_cameras:
        if selected:
            raise ViewerInputError("cameras must be empty when include_cameras is false")
        return ()
    if not selected:
        return dataset.cameras
    by_name = {camera.camera_name: camera for camera in dataset.cameras}
    unknown = tuple(name for name in selected if name not in by_name)
    if unknown:
        raise ViewerInputError(f"unknown Robomimic cameras: {', '.join(unknown)}")
    return tuple(by_name[name] for name in dict.fromkeys(selected))


def _require_inputs(document: FSRDocument, dataset: TrainingDataset) -> None:
    if not isinstance(document, FSRDocument):
        raise TypeError("document must be an FSRDocument")
    if not isinstance(dataset, TrainingDataset):
        raise TypeError("dataset must be a TrainingDataset")
    if not dataset.axes:
        raise ViewerInputError("training dataset contains no state/action axes")
    if dataset.total_steps != sum(len(episode.steps) for episode in dataset.episodes):
        raise ViewerInputError("training dataset total_steps is inconsistent with its episodes")


def _prepare_output_dir(output_dir: Path) -> Path:
    if output_dir.exists():
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError("output_dir must be a directory and not a symlink")
        if any(output_dir.iterdir()):
            raise ValueError("output_dir must not exist or must be empty")
    else:
        output_dir.mkdir(parents=True)
    return output_dir


def _write_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    staging = path.with_name(f".{path.name}.part")
    try:
        staging.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _dependencies() -> tuple[Any, Any]:
    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np
    except ImportError as error:
        raise ViewerInputError("Robomimic export requires optional dependencies numpy and h5py") from error
    return np, h5py


__all__ = ("export_robomimic_hdf5",)
