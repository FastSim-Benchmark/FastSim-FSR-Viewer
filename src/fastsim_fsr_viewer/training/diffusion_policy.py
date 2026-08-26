"""Diffusion Policy Zarr v2 compatibility serialization."""

from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from fastsim_recording_format import RGBFrame

from ..document import FSRDocument
from ..errors import ViewerInputError
from .model import CameraDescriptor, CameraFrameRef, TrainingDataset, TrainingStep
from .projection import EpisodeProjection
from .provenance import exporter_identity, selection_metadata
from .registry import TrainingExportRuntime
from .writer_runtime import checkpoint, enforce_tree_limit, report

_FORMAT = "diffusion-policy-zarr"
_PROFILE = "diffusion-policy-zarr-v2-compatible/1"
_MANIFEST = "fastsim_export_manifest.json"
_ZARR_CHECKPOINT_WRITES = 16
_ZARR_CHECKPOINT_PENDING_BYTES = 32 * 1024 * 1024
_ZARR_WRITE_OVERHEAD_BYTES = 64 * 1024


@dataclass(slots=True)
class _IncrementalZarrGate:
    """Admit unique Zarr chunk writes before they reach the directory store."""

    root: Path
    runtime: TrainingExportRuntime | None
    committed_bytes: int = 0
    pending_upper_bytes: int = 0
    pending_writes: int = 0

    def refresh(self) -> None:
        checkpoint(self.runtime)
        if self.runtime is not None:
            self.committed_bytes = enforce_tree_limit(self.runtime, self.root)
        self.pending_upper_bytes = 0
        self.pending_writes = 0
        checkpoint(self.runtime)

    def reserve(self, payload_bytes: int) -> None:
        checkpoint(self.runtime)
        if payload_bytes < 0:
            raise ValueError("Zarr payload size must not be negative")
        if self.runtime is None:
            return
        # Blosc stores incompressible chunks close to their uncompressed size.
        # The proportional and fixed margins cover codec framing, chunk files,
        # and bounded directory metadata growth before the next tree scan.
        addition = payload_bytes + payload_bytes // 1000 + _ZARR_WRITE_OVERHEAD_BYTES
        self.runtime.enforce_bytes(self.committed_bytes + self.pending_upper_bytes + addition)
        self.pending_upper_bytes += addition

    def written(self) -> None:
        checkpoint(self.runtime)
        if self.runtime is None:
            return
        self.pending_writes += 1
        if self.pending_writes >= _ZARR_CHECKPOINT_WRITES or self.pending_upper_bytes >= _ZARR_CHECKPOINT_PENDING_BYTES:
            self.refresh()


def export_diffusion_policy_zarr(
    document: FSRDocument,
    dataset: TrainingDataset,
    output_dir: Path,
    *,
    options: Mapping[str, object] | None = None,
    runtime: TrainingExportRuntime | None = None,
) -> Mapping[str, object]:
    """Write ``data/*`` and ``meta/episode_ends`` using a Zarr v2 store.

    Images are decoded from ``CameraFrameRef`` values only while their destination
    chunk is being written. No decoded camera sequence is accumulated in memory.
    """

    _require_inputs(document, dataset)
    settings = _options(options)
    root = _prepare_output_dir(Path(output_dir))
    target = root / settings["directory_name"]
    staging = root / f".{settings['directory_name']}.part"
    manifest_path = root / _MANIFEST
    sample_count = sum(max(0, len(episode.steps) - 1) for episode in dataset.episodes)
    if sample_count == 0:
        raise ViewerInputError("Diffusion Policy export requires at least one causal transition")
    invalid_action_values = _count_invalid_actions(dataset)
    if invalid_action_values and settings["invalid_action_policy"] == "reject":
        raise ViewerInputError(
            "Diffusion Policy export found projected actions without applied-control provenance; "
            "select bootstrap-hold or choose a range with complete applied controls"
        )
    selected_cameras = _selected_cameras(
        dataset,
        settings["cameras"],
        include_cameras=settings["include_cameras"],
    )
    _validate_camera_keys(selected_cameras)
    action_transform = _action_transform(dataset, settings["action_encoding"])
    manifest = _manifest(
        dataset,
        artifact=target.name,
        invalid_action_values=invalid_action_values,
        invalid_action_policy=settings["invalid_action_policy"],
        numeric_dtype=settings["numeric_dtype"],
        selected_cameras=selected_cameras,
        settings=settings,
        action_transform=action_transform,
        sample_count=sample_count,
    )
    try:
        np, zarr, compressor = _dependencies(settings["compression"])
        dtype = np.dtype(settings["numeric_dtype"])
        store = zarr.DirectoryStore(str(staging))
        output = zarr.group(store=store, overwrite=True)
        output.attrs["fastsim_compatibility_profile"] = _PROFILE
        output.attrs["fastsim_export_manifest"] = _MANIFEST
        output.attrs["fastsim_source_sha256"] = dataset.source_sha256
        output.attrs["fastsim_action_normalization"] = json.dumps(
            action_transform, sort_keys=True, separators=(",", ":")
        )
        data = output.create_group("data", overwrite=True)
        meta = output.create_group("meta", overwrite=True)
        width = len(dataset.axes)
        numeric_chunks = (min(sample_count, settings["numeric_chunk_steps"]), width)
        states = data.create_dataset(
            "state",
            shape=(sample_count, width),
            chunks=numeric_chunks,
            dtype=dtype,
            compressor=compressor,
            overwrite=True,
        )
        actions = data.create_dataset(
            "action",
            shape=(sample_count, width),
            chunks=numeric_chunks,
            dtype=dtype,
            compressor=compressor,
            overwrite=True,
        )
        action_valid = data.create_dataset(
            "action_valid",
            shape=(sample_count, width),
            chunks=numeric_chunks,
            dtype="bool",
            compressor=compressor,
            overwrite=True,
        )
        cameras = {
            descriptor.camera_name: data.create_dataset(
                descriptor.camera_name,
                shape=(sample_count, descriptor.height, descriptor.width, 3),
                chunks=(1, descriptor.height, descriptor.width, 3),
                dtype="u1",
                compressor=compressor,
                overwrite=True,
            )
            for descriptor in selected_cameras
        }
        gate = _IncrementalZarrGate(root=staging, runtime=runtime)
        gate.refresh()
        projection = EpisodeProjection(document)
        _write_numeric_chunks(
            states,
            actions,
            action_valid,
            dataset,
            sample_count=sample_count,
            chunk_steps=numeric_chunks[0],
            width=width,
            np=np,
            dtype=dtype,
            action_transform=action_transform,
            runtime=runtime,
            gate=gate,
        )
        _write_camera_chunks(
            cameras,
            selected_cameras,
            dataset,
            projection,
            sample_count=sample_count,
            np=np,
            runtime=runtime,
            gate=gate,
        )
        episode_ends = _episode_ends(dataset)
        episode_end_values = np.asarray(episode_ends, dtype=np.int64)
        episode_ends_array = meta.create_dataset(
            "episode_ends",
            shape=episode_end_values.shape,
            dtype=episode_end_values.dtype,
            chunks=(max(1, min(len(episode_ends), 1_024)),),
            compressor=compressor,
            overwrite=True,
        )
        gate.refresh()
        _write_zarr_chunk(episode_ends_array, slice(None), episode_end_values, gate)
        gate.refresh()
        store.close()
        os.replace(staging, target)
        manifest_text = _manifest_text(manifest)
        if runtime is not None:
            current_bytes = enforce_tree_limit(runtime, root)
            runtime.enforce_bytes(current_bytes + len(manifest_text.encode("utf-8")))
        _write_manifest(manifest_path, manifest_text)
        enforce_tree_limit(runtime, root)
        report(runtime, 1.0, "Diffusion Policy Zarr dataset ready")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(target, ignore_errors=True)
        manifest_path.unlink(missing_ok=True)
        raise
    return {
        "native_format": "Diffusion Policy ReplayBuffer Zarr v2 layout",
        "compatibility": "compatibility-profile",
        "compatibility_profile": _PROFILE,
        "artifact": target.name,
        "manifest": manifest_path.name,
        "episode_count": sum(len(episode.steps) > 1 for episode in dataset.episodes),
        "sample_count": sample_count,
    }


def _transition_steps(dataset: TrainingDataset) -> Iterator[TrainingStep]:
    for episode in dataset.episodes:
        yield from episode.steps[:-1]


def _episode_ends(dataset: TrainingDataset) -> list[int]:
    cursor = 0
    result: list[int] = []
    for episode in dataset.episodes:
        count = max(0, len(episode.steps) - 1)
        if count == 0:
            continue
        cursor += count
        result.append(cursor)
    return result


def _write_numeric_chunks(
    states: Any,
    actions: Any,
    action_valid: Any,
    dataset: TrainingDataset,
    *,
    sample_count: int,
    chunk_steps: int,
    width: int,
    np: Any,
    dtype: Any,
    action_transform: Mapping[str, object],
    runtime: TrainingExportRuntime | None,
    gate: _IncrementalZarrGate,
) -> None:
    transitions = _transition_steps(dataset)
    cursor = 0
    while cursor < sample_count:
        checkpoint(runtime)
        batch = tuple(islice(transitions, chunk_steps))
        if not batch:
            break
        count = len(batch)
        state_values = np.empty((count, width), dtype=dtype)
        action_values = np.empty_like(state_values)
        valid_values = np.empty((count, width), dtype=np.bool_)
        for index, step in enumerate(batch):
            checkpoint(runtime)
            state_values[index] = _numeric_vector(step.state, width, "state", np, dtype)
            action = _numeric_vector(step.action, width, "action", np, dtype)
            action_values[index] = _encode_action(
                action,
                action_transform,
                np=np,
                dtype=dtype,
            )
            valid_values[index] = np.asarray(step.action_valid, dtype=np.bool_)
        stop = cursor + count
        selected = slice(cursor, stop)
        _write_zarr_chunk(states, selected, state_values, gate)
        _write_zarr_chunk(actions, selected, action_values, gate)
        _write_zarr_chunk(action_valid, selected, valid_values, gate)
        cursor = stop
        report(
            runtime,
            0.15 * cursor / sample_count,
            f"writing Diffusion Policy numeric samples ({cursor}/{sample_count})",
        )
    if cursor != sample_count or next(transitions, None) is not None:
        raise ViewerInputError("training dataset transition count changed during Diffusion Policy export")


def _write_camera_chunks(
    cameras: Mapping[str, Any],
    descriptors: Sequence[CameraDescriptor],
    dataset: TrainingDataset,
    projection: EpisodeProjection,
    *,
    sample_count: int,
    np: Any,
    runtime: TrainingExportRuntime | None,
    gate: _IncrementalZarrGate,
) -> None:
    for cursor, step in enumerate(_transition_steps(dataset)):
        checkpoint(runtime)
        for descriptor in descriptors:
            target = cameras[descriptor.camera_name]
            gate.reserve(_zarr_chunk_bytes(target))
            image = _camera_array(
                projection,
                _camera_ref(step, descriptor),
                descriptor,
                np,
            )
            checkpoint(runtime)
            target[cursor] = image
            gate.written()
        if cursor % 16 == 15 or cursor + 1 == sample_count:
            report(
                runtime,
                0.15 + 0.75 * (cursor + 1) / sample_count,
                f"writing Diffusion Policy camera samples ({cursor + 1}/{sample_count})",
            )


def _write_zarr_chunk(target: Any, selected: slice | int, values: Any, gate: _IncrementalZarrGate) -> None:
    gate.reserve(_zarr_chunk_bytes(target))
    target[selected] = values
    gate.written()


def _zarr_chunk_bytes(target: Any) -> int:
    size = int(target.dtype.itemsize)
    for extent in target.chunks:
        size *= int(extent)
    return size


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


def _validate_camera_keys(cameras: Sequence[CameraDescriptor]) -> None:
    names: set[str] = set()
    for camera in cameras:
        name = camera.camera_name
        if not name or name in {"state", "action"} or "/" in name or "\\" in name:
            raise ViewerInputError(f"camera name {name!r} is not a safe Diffusion Policy data key")
        if name in names:
            raise ViewerInputError(f"duplicate Diffusion Policy camera key: {name!r}")
        names.add(name)


def _count_invalid_actions(dataset: TrainingDataset) -> int:
    return sum(
        sum(not valid for valid in step.action_valid) for episode in dataset.episodes for step in episode.steps[:-1]
    )


def _action_transform(dataset: TrainingDataset, requested: str) -> dict[str, object]:
    width = len(dataset.axes)
    if requested != "minmax":
        return {
            "requested": requested,
            "stored": "physical",
            "normalization": "none",
            "normalized": False,
            "physical_units": [axis.unit for axis in dataset.axes],
        }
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
    invalid_action_values: int,
    invalid_action_policy: str,
    numeric_dtype: str,
    selected_cameras: Sequence[CameraDescriptor],
    settings: Mapping[str, Any],
    action_transform: Mapping[str, object],
    sample_count: int,
) -> dict[str, object]:
    return {
        "schema": "fastsim-training-export-manifest/1",
        "format": {
            "id": _FORMAT,
            "specification": "Diffusion Policy ReplayBuffer Zarr v2 layout",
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
            "state": "data/state",
            "action": "data/action",
            "action_valid": "data/action_valid",
            "cameras": {camera.camera_name: f"data/{camera.camera_name}" for camera in selected_cameras},
            "episode_ends": "meta/episode_ends",
            "episode_end_semantics": "exclusive cumulative step count",
            "state_dtype": numeric_dtype,
            "image_dtype": "uint8",
            "image_layout": "HWC",
        },
        "projection": {
            "schema_version": dataset.schema_version,
            "strategy": "causal transition rows concatenated in episode order",
            "source_episodes": len(dataset.episodes),
            "episodes": sum(len(episode.steps) > 1 for episode in dataset.episodes),
            "source_observations": dataset.total_steps,
            "transition_samples": sample_count,
            "truncated": dataset.truncated,
        },
        "alignment": {
            "clock": "measured joint-position observation clock",
            "camera": "latest frame at or before the observation tick",
            "state": "measured joint position at the step tick",
            "action": "outgoing position command leading from observation i to observation i+1",
        },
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
                "source_observations": len(episode.steps),
                "samples": max(0, len(episode.steps) - 1),
                "terminal_metadata": episode.terminal,
                "truncated_metadata": episode.truncated,
            }
            for episode in dataset.episodes
            if len(episode.steps) > 1
        ],
        "steps": sample_count,
        "source_observations": dataset.total_steps,
        "semantic_fields": {
            "rewards": {"included": False, "reason": "FSR projection has no reward semantics"},
            "terminations": {
                "included": False,
                "reason": "episode terminal metadata is not serialized as per-step termination labels",
            },
        },
        "semantics": {
            "state": "available",
            "action": "available_with_validity",
            "action_valid": "data/action_valid",
            "reward": "unavailable",
            "discount": "unavailable",
            "success": "unavailable",
            "terminal": "explicit task terminal only; per-step labels omitted",
            "truncation": "source/range boundary preserved in provenance",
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
        "directory_name",
        "numeric_dtype",
        "compression",
        "numeric_chunk_steps",
        "invalid_action_policy",
        "include_cameras",
        "dataset_name",
        "cameras",
        "task",
        "robot_type",
        "action_encoding",
    }
    unknown = set(values).difference(allowed)
    if unknown:
        raise ValueError(f"unsupported Diffusion Policy export options: {', '.join(sorted(unknown))}")
    directory_name = values.get("directory_name", "dataset.zarr")
    if (
        not isinstance(directory_name, str)
        or Path(directory_name).name != directory_name
        or not directory_name.endswith(".zarr")
    ):
        raise ValueError("directory_name must be a basename ending in .zarr")
    numeric_dtype = values.get("numeric_dtype", "float32")
    if numeric_dtype not in {"float32", "float64"}:
        raise ValueError("numeric_dtype must be float32 or float64")
    compression = values.get("compression", "zstd")
    if compression not in {None, "zstd", "lz4"}:
        raise ValueError("compression must be zstd, lz4 or None")
    chunk_steps = values.get("numeric_chunk_steps", 1_024)
    if type(chunk_steps) is not int or not 1 <= chunk_steps <= 1_000_000:
        raise ValueError("numeric_chunk_steps must be an integer in [1,1000000]")
    action_policy = values.get("invalid_action_policy", "bootstrap-hold")
    if action_policy not in {"reject", "bootstrap-hold"}:
        raise ValueError("invalid_action_policy must be bootstrap-hold or reject")
    include_cameras = values.get("include_cameras", True)
    if type(include_cameras) is not bool:
        raise ValueError("include_cameras must be a boolean")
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
        raise ViewerInputError("Diffusion Policy action_encoding must be format-default, physical or minmax")
    return {
        "directory_name": directory_name,
        "numeric_dtype": numeric_dtype,
        "compression": compression,
        "numeric_chunk_steps": chunk_steps,
        "invalid_action_policy": action_policy,
        "include_cameras": include_cameras,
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
        raise ViewerInputError(f"unknown Diffusion Policy cameras: {', '.join(unknown)}")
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


def _manifest_text(manifest: Mapping[str, object]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def _write_manifest(path: Path, value: str) -> None:
    staging = path.with_name(f".{path.name}.part")
    try:
        staging.write_text(value, encoding="utf-8")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _dependencies(compression: str | None) -> tuple[Any, Any, Any]:
    try:
        import numcodecs  # type: ignore[import-not-found]
        import numpy as np
        import zarr  # type: ignore[import-not-found]
    except ImportError as error:
        raise ViewerInputError(
            "Diffusion Policy export requires optional dependencies numpy, zarr<3 and numcodecs"
        ) from error
    version = getattr(zarr, "__version__", "")
    if not isinstance(version, str) or version.split(".", 1)[0] != "2":
        raise ViewerInputError("Diffusion Policy compatibility export requires Zarr major version 2")
    compressor = None
    if compression is not None:
        compressor = numcodecs.Blosc(
            cname=compression,
            clevel=3,
            shuffle=numcodecs.Blosc.BITSHUFFLE,
        )
    return np, zarr, compressor


__all__ = ("export_diffusion_policy_zarr",)
