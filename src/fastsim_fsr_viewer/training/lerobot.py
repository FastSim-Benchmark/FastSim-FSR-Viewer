"""LeRobotDataset v3 serializer for the shared FastSim training projection."""

from __future__ import annotations

import json
import math
import os
import re
import selectors
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import ViewerInputError, ViewerLimitError
from .model import CameraDescriptor, CameraFrameRef, TrainingDataset, TrainingEpisode, TrainingStep
from .projection import EpisodeProjection
from .provenance import exporter_identity, selection_metadata
from .registry import TrainingExportRuntime
from .writer_runtime import checkpoint, enforce_tree_limit, report

if TYPE_CHECKING:
    from ..document import FSRDocument

_FORMAT_ID = "lerobot-v3"
_VIDEO_KEY_PREFIX = "observation.images."
_DEFAULT_TASK = ""
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9_-]+")
_TRANSITION_BATCH_ROWS = 512
_EPISODE_BATCH_ROWS = 512
_STATS_SAMPLE_ROWS = 4096
_FPS_INTERVAL_SAMPLE_ROWS = 4096
_PARQUET_BATCH_OVERHEAD_BYTES = 256 << 10
_VIDEO_FRAME_OVERHEAD_BYTES = 64 << 10
_MIB = 1024 * 1024
_DEFAULT_MAX_ENCODER_WORKING_MEMORY_BYTES = 256 * _MIB
_MAX_ENCODER_WORKING_MEMORY_BYTES = 8 * 1024 * _MIB
_ENCODER_FIXED_WORKING_MEMORY_BYTES = 4 * _MIB
_ENCODER_BATCH_AXIS_BYTES = 64
_STATS_MOMENT_AXIS_BYTES = 64
_STATS_SAMPLE_AXIS_BYTES = 24
_STATS_FINALIZE_AXIS_BYTES = 768
_MINMAX_ENCODING_AXIS_BYTES = 256


@dataclass(frozen=True, slots=True)
class _TransitionRow:
    step: TrainingStep
    episode_index: int
    frame_index: int
    global_index: int


class _StreamingFeatureStats:
    """Exact moments plus deterministic bounded quantile samples."""

    def __init__(
        self,
        np: Any,
        *,
        width: int,
        total_rows: int,
        maximum_sample_rows: int,
    ) -> None:
        self._np = np
        self._width = width
        self._total_rows = total_rows
        self._count = 0
        self._minimum = np.full(width, np.inf, dtype=np.float64)
        self._maximum = np.full(width, -np.inf, dtype=np.float64)
        self._mean = np.zeros(width, dtype=np.float64)
        self._m2 = np.zeros(width, dtype=np.float64)
        self._sample_indices = _even_sample_indices(total_rows, maximum_sample_rows)
        self._samples = np.empty((len(self._sample_indices), width), dtype=np.float64)
        self._sample_cursor = 0

    def update(self, values: Any, *, start_index: int) -> None:
        np = self._np
        batch = np.asarray(values, dtype=np.float64)
        if batch.ndim != 2 or batch.shape[1] != self._width or start_index != self._count:
            raise ViewerInputError("LeRobot streaming statistics received a misaligned transition batch")
        rows = int(batch.shape[0])
        if rows < 1:
            return
        self._minimum = np.minimum(self._minimum, batch.min(axis=0))
        self._maximum = np.maximum(self._maximum, batch.max(axis=0))
        batch_mean = batch.mean(axis=0, dtype=np.float64)
        centered = batch - batch_mean
        batch_m2 = np.sum(centered * centered, axis=0, dtype=np.float64)
        combined = self._count + rows
        delta = batch_mean - self._mean
        self._mean += delta * rows / combined
        self._m2 += batch_m2 + delta * delta * self._count * rows / combined
        end_index = start_index + rows
        while self._sample_cursor < len(self._sample_indices) and self._sample_indices[self._sample_cursor] < end_index:
            sample_index = self._sample_indices[self._sample_cursor]
            self._samples[self._sample_cursor] = batch[sample_index - start_index]
            self._sample_cursor += 1
        self._count = combined

    def finalize(self) -> dict[str, list[float] | list[int]]:
        if self._count != self._total_rows or self._count < 1 or self._sample_cursor != len(self._sample_indices):
            raise ViewerInputError("LeRobot streaming statistics did not cover every transition")
        np = self._np
        quantiles = np.quantile(self._samples, (0.01, 0.10, 0.50, 0.90, 0.99), axis=0)
        return {
            "min": self._minimum.tolist(),
            "max": self._maximum.tolist(),
            "mean": self._mean.tolist(),
            "std": np.sqrt(self._m2 / self._count).tolist(),
            "count": [self._count],
            "q01": quantiles[0].tolist(),
            "q10": quantiles[1].tolist(),
            "q50": quantiles[2].tolist(),
            "q90": quantiles[3].tolist(),
            "q99": quantiles[4].tolist(),
        }


def export_lerobot_v3(
    document: FSRDocument,
    dataset: TrainingDataset,
    output_dir: Path,
    *,
    options: Mapping[str, object] | None = None,
    runtime: TrainingExportRuntime | None = None,
) -> Mapping[str, object]:
    """Write one native LeRobotDataset v3 directory.

    The serializer deliberately writes the public v3 files directly instead of
    importing ``lerobot``.  This keeps LeRobot's PyTorch dependency graph out of
    Isaac-based viewer environments while producing files that the official reader
    can consume.
    """

    np, pa, pq = _dependencies()
    destination = Path(output_dir)
    _require_empty_directory(destination)
    settings = _options(options)
    cameras = _selected_cameras(dataset, settings)
    camera_keys = _camera_keys(cameras)
    task = _task_value(settings)
    fps = _resolve_fps(dataset, settings)
    _validate_dataset(dataset, cameras)
    sample_count = _transition_count(dataset)
    max_encoder_working_memory_bytes = _integer_option(
        settings,
        "max_encoder_working_memory_bytes",
        default=_DEFAULT_MAX_ENCODER_WORKING_MEMORY_BYTES,
        minimum=_MIB,
        maximum=_MAX_ENCODER_WORKING_MEMORY_BYTES,
    )
    stats_sample_rows = _encoder_stats_sample_rows(
        axis_count=len(dataset.axes),
        transition_count=sample_count,
        max_working_memory_bytes=max_encoder_working_memory_bytes,
        minmax_encoding=settings.get("action_encoding", "format-default") == "minmax",
    )
    invalid_action_values = _count_invalid_transition_actions(dataset)
    if invalid_action_values and settings["invalid_action_policy"] == "reject":
        raise ViewerInputError(
            "LeRobotDataset export found transition actions without applied-control provenance; "
            "select bootstrap-hold or choose a range with complete applied controls"
        )
    checkpoint(runtime)

    state_names = [axis.full_name for axis in dataset.axes]
    features: dict[str, dict[str, object]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [len(dataset.axes)],
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": [len(dataset.axes)],
            "names": state_names,
        },
        "fastsim.action_valid": {
            "dtype": "bool",
            "shape": [len(dataset.axes)],
            "names": state_names,
        },
        "fastsim.sim_time_s": {"dtype": "float64", "shape": [1], "names": None},
        "fastsim.tick": {"dtype": "int64", "shape": [1], "names": None},
        "fastsim.generation": {"dtype": "int64", "shape": [1], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for camera in cameras:
        features[camera_keys[camera.camera_name]] = {
            "dtype": "video",
            "shape": [camera.height, camera.width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": camera.height,
                "video.width": camera.width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
                "is_depth_map": False,
            },
        }

    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "features": features,
        "total_episodes": len(dataset.episodes),
        "total_frames": sample_count,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": ("videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if cameras else None),
        "robot_type": settings.get("robot_type"),
        "splits": {"train": f"0:{len(dataset.episodes)}"},
    }
    meta_dir = destination / "meta"
    meta_dir.mkdir(parents=True)
    _write_json(meta_dir / "info.json", info)
    _write_tasks_parquet(pa, pq, meta_dir / "tasks.parquet", task)
    enforce_tree_limit(runtime, destination)
    report(runtime, 0.05, "LeRobot metadata written")

    action_encoding, action_minimum, action_maximum = _prepare_action_encoding(
        np,
        dataset,
        settings,
        runtime=runtime,
    )
    stats = _write_data_parquet(
        np,
        pa,
        pq,
        destination,
        dataset,
        fps,
        action_minimum=action_minimum,
        action_maximum=action_maximum,
        stats_sample_rows=stats_sample_rows,
        max_working_memory_bytes=max_encoder_working_memory_bytes,
        runtime=runtime,
    )
    _write_json(meta_dir / "stats.json", stats)
    enforce_tree_limit(runtime, destination)
    _write_episodes_parquet(
        pa,
        pq,
        destination,
        dataset,
        cameras,
        camera_keys,
        fps,
        task,
        runtime=runtime,
    )
    enforce_tree_limit(runtime, destination)
    report(runtime, 0.25, "LeRobot tabular data written")

    if cameras:
        _write_camera_videos(document, dataset, cameras, camera_keys, destination,
                             fps=fps, crf=_integer_option(settings, "video_crf", default=18, minimum=0, maximum=51),
                             runtime=runtime)

    manifest = _manifest(
        dataset,
        settings,
        cameras,
        camera_keys,
        fps,
        task,
        action_encoding,
        sample_count=sample_count,
        invalid_action_values=invalid_action_values,
    )
    _write_json(destination / "fastsim_export_manifest.json", manifest)
    enforce_tree_limit(runtime, destination)
    report(runtime, 1.0, "LeRobotDataset ready")
    return {
        "native_format": "LeRobotDataset v3.0",
        "dataset_name": str(settings["dataset_name"]),
        "fps": fps,
        "cameras": [camera.camera_name for camera in cameras],
        "episode_count": len(dataset.episodes),
        "sample_count": sample_count,
        "manifest": "fastsim_export_manifest.json",
    }


def _dependencies() -> tuple[Any, Any, Any]:
    try:
        import numpy as np
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as error:  # pragma: no cover - exercised without the optional extra
        raise ViewerInputError(
            'LeRobotDataset export requires optional dependencies; install "fastsim-fsr-viewer[training]"'
        ) from error
    return np, pa, pq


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
    robot_type = result.get("robot_type")
    if robot_type is not None and (not isinstance(robot_type, str) or not robot_type.strip()):
        raise ViewerInputError("robot_type must be a non-empty string when supplied")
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
        suffix = _SAFE_COMPONENT.sub("_", camera.camera_name).strip("_")
        if not suffix:
            raise ViewerInputError(f"camera name cannot be represented in LeRobotDataset: {camera.camera_name!r}")
        key = f"{_VIDEO_KEY_PREFIX}{suffix}"
        if key in used:
            raise ViewerInputError("selected camera names collide after LeRobotDataset normalization")
        used.add(key)
        result[camera.camera_name] = key
    return result


def _task_value(options: Mapping[str, object]) -> str:
    task = options.get("task")
    if task is None:
        return _DEFAULT_TASK
    if not isinstance(task, str) or not task.strip():
        raise ViewerInputError("task must be a non-empty string when supplied")
    return task.strip()


def _resolve_fps(dataset: TrainingDataset, options: Mapping[str, object]) -> int:
    explicit = options.get("fps")
    if explicit is not None:
        if type(explicit) is not int or not 1 <= explicit <= 1000:
            raise ViewerInputError("fps must be an integer in [1,1000]")
        return explicit
    sample_indices = _even_sample_indices(_transition_count(dataset), _FPS_INTERVAL_SAMPLE_ROWS)
    sample_cursor = 0
    transition_index = 0
    intervals: list[float] = []
    for episode in dataset.episodes:
        for frame_index in range(len(episode.steps) - 1):
            current = episode.steps[frame_index].sim_time_s
            following = episode.steps[frame_index + 1].sim_time_s
            if current is None or following is None or not math.isfinite(current) or not math.isfinite(following):
                raise ViewerInputError("LeRobotDataset export requires finite simulation timestamps")
            interval = following - current
            if interval <= 0:
                raise ViewerInputError("LeRobotDataset export requires strictly increasing episode timestamps")
            if sample_cursor < len(sample_indices) and transition_index == sample_indices[sample_cursor]:
                intervals.append(interval)
                sample_cursor += 1
            transition_index += 1
    if not intervals:
        return 1
    intervals.sort()
    median = intervals[len(intervals) // 2]
    fps = round(1.0 / median)
    if not 1 <= fps <= 1000:
        raise ViewerInputError(f"derived LeRobotDataset fps is outside [1,1000]: {fps}")
    return fps


def _validate_dataset(dataset: TrainingDataset, cameras: Sequence[CameraDescriptor]) -> None:
    if dataset.total_steps < 1 or not dataset.episodes:
        raise ViewerInputError("training projection contains no steps")
    if not dataset.axes:
        raise ViewerInputError("LeRobotDataset export requires at least one state/action axis")
    if dataset.total_steps != sum(len(episode.steps) for episode in dataset.episodes):
        raise ViewerInputError("training projection total_steps does not match its episodes")
    selected = {camera.camera_name: camera for camera in cameras}
    for camera in cameras:
        if camera.width < 1 or camera.height < 1:
            raise ViewerInputError(f"camera {camera.camera_name!r} has invalid dimensions")
        if camera.width % 2 or camera.height % 2:
            raise ViewerInputError(
                f"camera {camera.camera_name!r} must have even dimensions for portable H.264 yuv420p"
            )
    for episode in dataset.episodes:
        if len(episode.steps) < 2:
            raise ViewerInputError(
                f"episode {episode.episode_id!r} requires at least two observations for one causal transition"
            )
        for step in episode.steps:
            _finite_vector(step.state, len(dataset.axes), "state", episode, step)
            _finite_vector(step.action, len(dataset.axes), "action", episode, step)
            if len(step.action_valid) != len(dataset.axes):
                raise ViewerInputError("action_valid is not aligned with the declared axes")
            if step.sim_time_s is None or not math.isfinite(step.sim_time_s):
                raise ViewerInputError("LeRobotDataset export requires finite simulation timestamps")
            references = {ref.camera_name: ref for ref in step.camera_frames}
            if len(references) != len(step.camera_frames):
                raise ViewerInputError("a training step contains duplicate camera references")
            missing = tuple(name for name in selected if name not in references)
            if missing:
                raise ViewerInputError(
                    f"episode {episode.episode_id!r} step {step.step_index} is missing cameras: {', '.join(missing)}"
                )


def _transition_count(dataset: TrainingDataset) -> int:
    return sum(len(episode.steps) - 1 for episode in dataset.episodes)


def _count_invalid_transition_actions(dataset: TrainingDataset) -> int:
    return sum(
        sum(not valid for valid in episode.steps[frame_index].action_valid)
        for episode in dataset.episodes
        for frame_index in range(len(episode.steps) - 1)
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


def _iter_transition_batches(
    dataset: TrainingDataset,
    *,
    runtime: TrainingExportRuntime | None,
) -> Iterator[tuple[_TransitionRow, ...]]:
    batch: list[_TransitionRow] = []
    global_index = 0
    for episode in dataset.episodes:
        for frame_index in range(len(episode.steps) - 1):
            checkpoint(runtime)
            batch.append(
                _TransitionRow(
                    step=episode.steps[frame_index],
                    episode_index=episode.episode_index,
                    frame_index=frame_index,
                    global_index=global_index,
                )
            )
            global_index += 1
            if len(batch) == _TRANSITION_BATCH_ROWS:
                yield tuple(batch)
                batch.clear()
    if batch:
        yield tuple(batch)


def _transition_matrix(np: Any, batch: Sequence[_TransitionRow], *, field: str) -> Any:
    return np.asarray([getattr(row.step, field) for row in batch], dtype=np.float32)


def _prepare_action_encoding(
    np: Any,
    dataset: TrainingDataset,
    options: Mapping[str, object],
    *,
    runtime: TrainingExportRuntime | None,
) -> tuple[dict[str, object], Any | None, Any | None]:
    requested = options.get("action_encoding", "format-default")
    if requested not in {"format-default", "physical", "minmax"}:
        raise ViewerInputError("action_encoding must be format-default, physical, or minmax")
    if requested != "minmax":
        return (
            {
                "requested": requested,
                "stored": "physical",
                "normalization": "none",
                "normalized": False,
                "units": [axis.unit for axis in dataset.axes],
            },
            None,
            None,
        )

    minimum = None
    maximum = None
    for batch in _iter_transition_batches(dataset, runtime=runtime):
        checkpoint(runtime)
        physical = _transition_matrix(np, batch, field="action").astype(np.float64)
        batch_minimum = physical.min(axis=0)
        batch_maximum = physical.max(axis=0)
        minimum = batch_minimum if minimum is None else np.minimum(minimum, batch_minimum)
        maximum = batch_maximum if maximum is None else np.maximum(maximum, batch_maximum)
    if minimum is None or maximum is None:
        raise ViewerInputError("LeRobotDataset export contains no causal transitions")
    span = maximum - minimum
    variable = span > np.finfo(np.float32).eps
    return (
        {
            "requested": "minmax",
            "stored": "normalized-minus-one-to-one",
            "normalization": "dataset-axis-minmax",
            "normalized": True,
            "range": [-1.0, 1.0],
            "forward": "stored = 0 when max == min, otherwise 2 * (physical - min) / (max - min) - 1",
            "inverse": "physical = min when max == min, otherwise (stored + 1) * (max - min) / 2 + min",
            "minimum": minimum.tolist(),
            "maximum": maximum.tolist(),
            "constant_axes": [index for index, is_variable in enumerate(variable.tolist()) if not is_variable],
            "physical_units": [axis.unit for axis in dataset.axes],
        },
        minimum,
        maximum,
    )


def _encode_action_batch(np: Any, raw: Any, minimum: Any | None, maximum: Any | None) -> Any:
    if minimum is None or maximum is None:
        return raw
    physical = raw.astype(np.float64)
    span = maximum - minimum
    variable = span > np.finfo(np.float32).eps
    encoded = np.zeros_like(raw, dtype=np.float32)
    encoded[:, variable] = np.clip(
        2.0 * (physical[:, variable] - minimum[variable]) / span[variable] - 1.0,
        -1.0,
        1.0,
    ).astype(np.float32)
    for axis_index in np.flatnonzero(variable):
        encoded[physical[:, axis_index] == minimum[axis_index], axis_index] = -1.0
        encoded[physical[:, axis_index] == maximum[axis_index], axis_index] = 1.0
    return encoded


def _even_sample_indices(total: int, maximum: int) -> tuple[int, ...]:
    if total < 1 or maximum < 1:
        return ()
    if total <= maximum:
        return tuple(range(total))
    if maximum == 1:
        return (total // 2,)
    return tuple(index * (total - 1) // (maximum - 1) for index in range(maximum))


def _encoder_stats_sample_rows(
    *,
    axis_count: int,
    transition_count: int,
    max_working_memory_bytes: int,
    minmax_encoding: bool = False,
) -> int:
    """Plan a bounded quantile reservoir before allocating encoder arrays.

    The two statistics accumulators retain exact moments and one deterministic
    quantile sample matrix each.  NumPy/Arrow batch conversion can temporarily
    coexist with those arrays, so reserve a conservative per-scalar batch bound
    before assigning the remaining memory to quantile samples.  This prevents an
    extremely wide state/action vector from allocating gigabytes before the output
    quota gets its first chance to run.
    """

    if axis_count < 1 or transition_count < 1:
        raise ViewerInputError("LeRobotDataset export contains no causal transitions")
    batch_rows = min(transition_count, _TRANSITION_BATCH_ROWS)
    resident_and_batch = (
        _ENCODER_FIXED_WORKING_MEMORY_BYTES
        + axis_count * _STATS_MOMENT_AXIS_BYTES
        + axis_count * _STATS_FINALIZE_AXIS_BYTES
        + axis_count * batch_rows * _ENCODER_BATCH_AXIS_BYTES
        + (axis_count * _MINMAX_ENCODING_AXIS_BYTES if minmax_encoding else 0)
    )
    one_sample_row = axis_count * _STATS_SAMPLE_AXIS_BYTES
    minimum_peak = resident_and_batch + one_sample_row
    if minimum_peak > max_working_memory_bytes:
        raise ViewerLimitError(
            "LeRobot encoder requires an estimated minimum peak of "
            f"{minimum_peak} bytes for {axis_count} axes and a {batch_rows}-row batch, "
            f"exceeding the {max_working_memory_bytes}-byte working-memory limit; "
            "reduce the selected axes or explicitly raise max_encoder_working_memory_bytes"
        )
    available_for_samples = max_working_memory_bytes - resident_and_batch
    sample_rows = min(
        transition_count,
        _STATS_SAMPLE_ROWS,
        available_for_samples // one_sample_row,
    )
    return max(1, sample_rows)


def _write_tasks_parquet(pa: Any, pq: Any, path: Path, task: str) -> None:
    # LeRobot loads this file through pandas and expects ``task`` to be the
    # DataFrame index.  Embed the standard pandas index metadata directly so
    # the exporter does not need to import pandas at runtime.
    table = pa.Table.from_arrays(
        [pa.array([0], type=pa.int64()), pa.array([task], type=pa.large_string())],
        names=["task_index", "task"],
    )
    pandas_metadata = {
        "index_columns": ["task"],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "str",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": "task",
                "field_name": "task",
                "pandas_type": "object",
                "numpy_type": "str",
                "metadata": None,
            },
        ],
        "attributes": {},
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.0.0",
    }
    table = table.replace_schema_metadata({b"pandas": json.dumps(pandas_metadata).encode("utf-8")})
    pq.write_table(table, path, compression="snappy")


def _fixed_size_list_array(pa: Any, matrix: Any, *, width: int, value_type: Any) -> Any:
    flattened = matrix.reshape(-1)
    return pa.FixedSizeListArray.from_arrays(pa.array(flattened, type=value_type), width)


def _admit_growth(
    runtime: TrainingExportRuntime | None,
    root: Path,
    *,
    maximum_growth_bytes: int,
) -> int:
    checkpoint(runtime)
    if runtime is None:
        return 0
    current = enforce_tree_limit(runtime, root)
    runtime.enforce_bytes(current + maximum_growth_bytes)
    return current


def _admit_parquet_batch(
    runtime: TrainingExportRuntime | None,
    root: Path,
    *,
    rows: int,
    axis_count: int,
) -> None:
    # Four times the uncompressed logical row payload plus a fixed page/header
    # allowance is deliberately conservative. It is checked before Arrow arrays
    # are built, then the real tree size is checked immediately after the row group.
    logical_row_bytes = axis_count * (4 + 4 + 1) + 8 * 8
    maximum_growth = _PARQUET_BATCH_OVERHEAD_BYTES + rows * logical_row_bytes * 4
    _admit_growth(runtime, root, maximum_growth_bytes=maximum_growth)


def _write_data_parquet(
    np: Any,
    pa: Any,
    pq: Any,
    root: Path,
    dataset: TrainingDataset,
    fps: int,
    *,
    action_minimum: Any | None,
    action_maximum: Any | None,
    stats_sample_rows: int | None = None,
    max_working_memory_bytes: int = _DEFAULT_MAX_ENCODER_WORKING_MEMORY_BYTES,
    runtime: TrainingExportRuntime | None,
) -> dict[str, dict[str, list[float] | list[int]]]:
    axis_count = len(dataset.axes)
    planned_sample_rows = _encoder_stats_sample_rows(
        axis_count=axis_count,
        transition_count=_transition_count(dataset),
        max_working_memory_bytes=max_working_memory_bytes,
        minmax_encoding=action_minimum is not None or action_maximum is not None,
    )
    if stats_sample_rows is not None:
        if stats_sample_rows < 1 or stats_sample_rows > planned_sample_rows:
            raise ViewerInputError("LeRobot statistics sample rows exceed the encoder working-memory plan")
        planned_sample_rows = stats_sample_rows
    schema = pa.schema(
        [
            pa.field("observation.state", pa.list_(pa.float32(), axis_count)),
            pa.field("action", pa.list_(pa.float32(), axis_count)),
            pa.field("fastsim.action_valid", pa.list_(pa.bool_(), axis_count)),
            pa.field("fastsim.sim_time_s", pa.float64()),
            pa.field("fastsim.tick", pa.int64()),
            pa.field("fastsim.generation", pa.int64()),
            pa.field("timestamp", pa.float32()),
            pa.field("frame_index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("index", pa.int64()),
            pa.field("task_index", pa.int64()),
        ]
    )
    path = root / "data" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    writer = pq.ParquetWriter(path, schema, compression="snappy", use_dictionary=True)
    total = _transition_count(dataset)
    state_stats = _StreamingFeatureStats(
        np,
        width=axis_count,
        total_rows=total,
        maximum_sample_rows=planned_sample_rows,
    )
    action_stats = _StreamingFeatureStats(
        np,
        width=axis_count,
        total_rows=total,
        maximum_sample_rows=planned_sample_rows,
    )
    try:
        enforce_tree_limit(runtime, root)
        for batch in _iter_transition_batches(dataset, runtime=runtime):
            checkpoint(runtime)
            rows = len(batch)
            _admit_parquet_batch(runtime, root, rows=rows, axis_count=axis_count)
            state_matrix = _transition_matrix(np, batch, field="state")
            raw_action_matrix = _transition_matrix(np, batch, field="action")
            action_matrix = _encode_action_batch(
                np,
                raw_action_matrix,
                action_minimum,
                action_maximum,
            )
            valid_matrix = np.asarray([row.step.action_valid for row in batch], dtype=np.bool_)
            start_index = batch[0].global_index
            state_stats.update(state_matrix, start_index=start_index)
            action_stats.update(action_matrix, start_index=start_index)
            table = pa.Table.from_arrays(
                [
                    _fixed_size_list_array(pa, state_matrix, width=axis_count, value_type=pa.float32()),
                    _fixed_size_list_array(pa, action_matrix, width=axis_count, value_type=pa.float32()),
                    _fixed_size_list_array(pa, valid_matrix, width=axis_count, value_type=pa.bool_()),
                    pa.array([row.step.sim_time_s for row in batch], type=pa.float64()),
                    pa.array([row.step.tick for row in batch], type=pa.int64()),
                    pa.array([row.step.generation for row in batch], type=pa.int64()),
                    pa.array([row.frame_index / fps for row in batch], type=pa.float32()),
                    pa.array([row.frame_index for row in batch], type=pa.int64()),
                    pa.array([row.episode_index for row in batch], type=pa.int64()),
                    pa.array([row.global_index for row in batch], type=pa.int64()),
                    pa.array([0] * rows, type=pa.int64()),
                ],
                schema=schema,
            )
            writer.write_table(table, row_group_size=rows)
            checkpoint(runtime)
            enforce_tree_limit(runtime, root)
            completed = batch[-1].global_index + 1
            report(runtime, 0.05 + 0.15 * completed / total, "writing LeRobot Parquet")
    finally:
        writer.close()
    enforce_tree_limit(runtime, root)
    return {
        "observation.state": state_stats.finalize(),
        "action": action_stats.finalize(),
    }


def _write_episodes_parquet(
    pa: Any,
    pq: Any,
    root: Path,
    dataset: TrainingDataset,
    cameras: Sequence[CameraDescriptor],
    camera_keys: Mapping[str, str],
    fps: int,
    task: str,
    *,
    runtime: TrainingExportRuntime | None,
) -> None:
    fields = [
        pa.field("episode_index", pa.int64()),
        pa.field("tasks", pa.list_(pa.string())),
        pa.field("length", pa.int64()),
        pa.field("data/chunk_index", pa.int64()),
        pa.field("data/file_index", pa.int64()),
        pa.field("dataset_from_index", pa.int64()),
        pa.field("dataset_to_index", pa.int64()),
    ]
    for camera in cameras:
        key = camera_keys[camera.camera_name]
        fields.extend(
            [
                pa.field(f"videos/{key}/chunk_index", pa.int64()),
                pa.field(f"videos/{key}/file_index", pa.int64()),
                pa.field(f"videos/{key}/from_timestamp", pa.float64()),
                pa.field(f"videos/{key}/to_timestamp", pa.float64()),
            ]
        )
    schema = pa.schema(fields)
    path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    writer = pq.ParquetWriter(path, schema, compression="snappy", use_dictionary=True)
    global_index = 0
    video_time = 0.0
    try:
        enforce_tree_limit(runtime, root)
        for offset in range(0, len(dataset.episodes), _EPISODE_BATCH_ROWS):
            checkpoint(runtime)
            episodes = dataset.episodes[offset : offset + _EPISODE_BATCH_ROWS]
            _admit_growth(
                runtime,
                root,
                maximum_growth_bytes=(_PARQUET_BATCH_OVERHEAD_BYTES + len(episodes) * (256 + len(cameras) * 64)),
            )
            columns: dict[str, list[object]] = {
                "episode_index": [],
                "tasks": [],
                "length": [],
                "data/chunk_index": [],
                "data/file_index": [],
                "dataset_from_index": [],
                "dataset_to_index": [],
            }
            for camera in cameras:
                key = camera_keys[camera.camera_name]
                columns[f"videos/{key}/chunk_index"] = []
                columns[f"videos/{key}/file_index"] = []
                columns[f"videos/{key}/from_timestamp"] = []
                columns[f"videos/{key}/to_timestamp"] = []
            for episode in episodes:
                checkpoint(runtime)
                length = len(episode.steps) - 1
                columns["episode_index"].append(episode.episode_index)
                columns["tasks"].append([task])
                columns["length"].append(length)
                columns["data/chunk_index"].append(0)
                columns["data/file_index"].append(0)
                columns["dataset_from_index"].append(global_index)
                columns["dataset_to_index"].append(global_index + length)
                for camera in cameras:
                    key = camera_keys[camera.camera_name]
                    columns[f"videos/{key}/chunk_index"].append(0)
                    columns[f"videos/{key}/file_index"].append(0)
                    columns[f"videos/{key}/from_timestamp"].append(video_time)
                    columns[f"videos/{key}/to_timestamp"].append(video_time + length / fps)
                global_index += length
                video_time += length / fps
            table = pa.Table.from_pydict(columns, schema=schema)
            writer.write_table(table, row_group_size=len(episodes))
            enforce_tree_limit(runtime, root)
    finally:
        writer.close()
    enforce_tree_limit(runtime, root)


def _write_camera_videos(
    document: FSRDocument, dataset: TrainingDataset, cameras: Sequence[CameraDescriptor],
    camera_keys: Mapping[str, str], destination: Path, *, fps: int, crf: int,
    runtime: TrainingExportRuntime | None,
) -> None:
    """Encode at most three independent views with bounded threads and one budget."""
    workers = min(3, len(cameras))
    decoder = EpisodeProjection(document)
    paths = [destination / "videos" / camera_keys[c.camera_name] / "chunk-000" / "file-000.mp4" for c in cameras]
    base_bytes = enforce_tree_limit(runtime, destination) if runtime is not None else 0
    stopped = threading.Event()
    lock = threading.RLock()
    fractions = [0.0] * len(cameras)

    def budget(reserve: int) -> int:
        with lock:
            checkpoint(runtime)
            total = base_bytes
            for path in paths:
                with suppress(FileNotFoundError):
                    total += path.stat().st_size
            if runtime is not None:
                # Reserve headroom for every active encoder, not only this one.
                runtime.enforce_bytes(total + reserve * workers)
            return total

    def encode(index: int) -> None:
        def cancelled() -> bool:
            return stopped.is_set() or (runtime is not None and runtime.cancelled is not None and runtime.cancelled())

        def progress(value: float, detail: str) -> None:
            with lock:
                fractions[index] = max(fractions[index], value)
                report(runtime, .25 + .70 * sum(fractions) / len(cameras), detail)

        child = TrainingExportRuntime(max_bytes=runtime.max_bytes if runtime is not None else (1 << 63) - 1,
                                      cancelled=cancelled, progress=progress)
        try:
            _write_camera_video(decoder, dataset.episodes, cameras[index], paths[index],
                                fps=fps, crf=crf, runtime=child, output_root=destination,
                                progress_start=0.0, progress_span=1.0,
                                shared_budget=budget if workers > 1 else None, encoder_threads=4)
        except BaseException:
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fsr-video") as executor:
        futures = [executor.submit(encode, index) for index in range(len(cameras))]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            stopped.set()
            for future in futures:
                future.cancel()
            raise
    enforce_tree_limit(runtime, destination)


def _write_camera_video(
    decoder: EpisodeProjection,
    episodes: Sequence[TrainingEpisode],
    camera: CameraDescriptor,
    path: Path,
    *,
    fps: int,
    crf: int,
    runtime: TrainingExportRuntime | None,
    output_root: Path,
    progress_start: float,
    progress_span: float,
    shared_budget: Callable[[int], int] | None = None,
    encoder_threads: int = 4,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ViewerInputError("LeRobotDataset video export requires ffmpeg on PATH")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise ViewerInputError("LeRobotDataset video validation requires ffprobe on PATH")
    path.parent.mkdir(parents=True)
    total = sum(len(episode.steps) - 1 for episode in episodes)
    if total < 1:
        raise ViewerInputError("LeRobotDataset video export contains no transition frames")
    frame_bytes = camera.width * camera.height * 3
    frame_growth_bound = frame_bytes * 2 + _VIDEO_FRAME_OVERHEAD_BYTES
    current_size = (shared_budget(frame_growth_bound) if shared_budget is not None else _admit_growth(
        runtime, output_root, maximum_growth_bytes=frame_growth_bound,
    ))
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{camera.width}x{camera.height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        str(encoder_threads),
        "-tune",
        "zerolatency",
        "-crf",
        str(crf),
        "-g",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if runtime is not None:
        command.extend(["-fs", str(runtime.max_bytes - current_size)])
    command.extend(["-frames:v", str(total), str(path)])
    completed = 0
    previous_ref = None
    previous_frame = None
    # Other files are immutable while this one encoder runs. Account for this
    # video incrementally instead of walking/stat-ing the whole tree per frame.
    def check_video_growth(reserve: int = 0) -> None:
        checkpoint(runtime)
        if shared_budget is not None:
            shared_budget(reserve)
        elif runtime is not None:
            size = path.stat().st_size if path.exists() else 0
            runtime.enforce_bytes(current_size + size + reserve)

    with tempfile.TemporaryFile() as error_file:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=error_file)
        assert process.stdin is not None
        try:
            os.set_blocking(process.stdin.fileno(), False)
            for episode in episodes:
                for frame_index in range(len(episode.steps) - 1):
                    step = episode.steps[frame_index]
                    checkpoint(runtime)
                    check_video_growth(frame_growth_bound)
                    ref = _camera_ref(step, camera.camera_name)
                    if ref == previous_ref and previous_frame is not None:
                        frame = previous_frame
                    else:
                        frame = decoder.camera_rgb_frame(ref)
                        previous_ref, previous_frame = ref, frame
                    if (
                        frame.width != camera.width
                        or frame.height != camera.height
                        or frame.layout != "HWC"
                        or len(frame.pixels_rgb24) != frame_bytes
                    ):
                        raise ViewerInputError(
                            f"camera {camera.camera_name!r} changed RGB dimensions or layout during export"
                        )
                    _write_cancellable(process, frame.pixels_rgb24, runtime)
                    checkpoint(runtime)
                    completed += 1
                    check_video_growth()
                    if completed % 8 == 0 or completed == total:
                        report(
                            runtime,
                            progress_start + progress_span * completed / total,
                            f"encoding {camera.camera_name} ({completed}/{total})",
                        )
            process.stdin.close()
            return_code = _wait_cancellable(
                process,
                runtime,
                timeout_s=max(60.0, total / max(1, fps) * 5.0 + 60.0),
            )
        except BaseException:
            with suppress(OSError):
                process.stdin.close()
            _stop_process(process)
            raise
        error_file.seek(0)
        stderr = error_file.read()
    if return_code != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise ViewerInputError(f"ffmpeg could not encode camera {camera.camera_name!r}: {detail}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ViewerInputError(f"ffmpeg produced no video for camera {camera.camera_name!r}")
    enforce_tree_limit(runtime, output_root)
    _validate_camera_video(
        ffprobe,
        path,
        camera,
        expected_frames=total,
        fps=fps,
        runtime=runtime,
    )
    enforce_tree_limit(runtime, output_root)


def _write_cancellable(
    process: subprocess.Popen[bytes],
    payload: bytes,
    runtime: TrainingExportRuntime | None,
) -> None:
    assert process.stdin is not None
    descriptor = process.stdin.fileno()
    view = memoryview(payload)
    offset = 0
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_WRITE)
        while offset < len(view):
            checkpoint(runtime)
            if process.poll() is not None:
                raise ViewerInputError("ffmpeg stopped while receiving an RGB frame")
            if not selector.select(timeout=0.05):
                continue
            try:
                written = os.write(descriptor, view[offset : offset + 1_048_576])
            except BlockingIOError:
                continue
            if written < 1:
                raise ViewerInputError("ffmpeg stopped accepting RGB frame data")
            offset += written


def _wait_cancellable(
    process: subprocess.Popen[bytes],
    runtime: TrainingExportRuntime | None,
    *,
    timeout_s: float,
) -> int:
    deadline = time.monotonic() + timeout_s
    while True:
        checkpoint(runtime)
        value = process.poll()
        if value is not None:
            return value
        if time.monotonic() >= deadline:
            raise ViewerInputError(f"ffmpeg did not finish within {timeout_s:.1f} seconds")
        time.sleep(0.02)


def _validate_camera_video(
    ffprobe: str,
    path: Path,
    camera: CameraDescriptor,
    *,
    expected_frames: int,
    fps: int,
    runtime: TrainingExportRuntime | None,
) -> None:
    command = [
        ffprobe,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_frames,width,height,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        return_code = _wait_cancellable(process, runtime, timeout_s=60.0)
    except BaseException:
        _stop_process(process)
        raise
    stdout, stderr = process.communicate()
    checkpoint(runtime)
    if return_code != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()[:4096]
        raise ViewerInputError(f"ffprobe could not validate camera {camera.camera_name!r}: {detail}")
    try:
        payload = json.loads(stdout)
        streams = payload.get("streams") if isinstance(payload, Mapping) else None
        stream = streams[0] if isinstance(streams, list) and len(streams) == 1 else None
        if not isinstance(stream, Mapping):
            raise ValueError("one video stream was not reported")
        raw_frames = stream.get("nb_read_frames")
        raw_width = stream.get("width")
        raw_height = stream.get("height")
        raw_rate = stream.get("r_frame_rate")
        if (
            not isinstance(raw_frames, (str, int))
            or not isinstance(raw_width, (str, int))
            or not isinstance(raw_height, (str, int))
            or not isinstance(raw_rate, str)
        ):
            raise ValueError("video stream fields have invalid types")
        frames = int(raw_frames)
        width = int(raw_width)
        height = int(raw_height)
        rate = raw_rate
        numerator_text, denominator_text = rate.split("/", 1)
        rate_value = int(numerator_text) / int(denominator_text)
    except (AttributeError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ViewerInputError(f"ffprobe returned invalid metadata for camera {camera.camera_name!r}") from error
    if (
        frames != expected_frames
        or width != camera.width
        or height != camera.height
        or not math.isclose(rate_value, fps, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ViewerInputError(
            f"camera {camera.camera_name!r} video verification failed: "
            f"frames={frames}/{expected_frames}, size={width}x{height}/"
            f"{camera.width}x{camera.height}, fps={rate_value}/{fps}"
        )


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    with suppress(OSError):
        process.terminate()
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            process.kill()
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2.0)


def _camera_ref(step: TrainingStep, camera_name: str) -> CameraFrameRef:
    for ref in step.camera_frames:
        if ref.camera_name == camera_name:
            return ref
    raise ViewerInputError(f"training step {step.step_index} is missing camera {camera_name!r}")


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
    fps: int,
    task: str,
    action_encoding: Mapping[str, object],
    *,
    sample_count: int,
    invalid_action_values: int,
) -> dict[str, object]:
    supplied_task = options.get("task") is not None
    return {
        "schema": "fastsim-training-export-manifest/1",
        "format": {
            "id": _FORMAT_ID,
            "specification": "LeRobotDataset v3.0",
            "compatibility": "standard",
        },
        "exporter": exporter_identity(),
        "source": {"name": dataset.source_name, "sha256": dataset.source_sha256},
        "selection": selection_metadata(dataset),
        "projection": {
            "schema_version": dataset.schema_version,
            "source_episodes": len(dataset.episodes),
            "episodes": len(dataset.episodes),
            "source_observations": dataset.total_steps,
            "transition_samples": sample_count,
            "truncated": dataset.truncated,
        },
        "alignment": {
            "clock": "measured joint-position observation clock",
            "camera": "latest frame at or before the observation tick",
            "action": "outgoing position command leading from observation i to observation i+1",
            "lerobot_timestamp": "episode-relative frame_index / fps",
            "source_sim_time_field": "fastsim.sim_time_s",
            "fps": fps,
        },
        "semantics": {
            "state": "measured joint position",
            "action": "causal outgoing applied joint-position command",
            "action_valid": "fastsim.action_valid identifies actually applied values",
            "task": "provided" if supplied_task else "unavailable",
            "task_storage": task,
            "reward": "unavailable",
            "discount": "unavailable",
            "success": "unavailable",
            "terminal": "preserved in FastSim episode metadata only",
        },
        "action_encoding": dict(action_encoding),
        "action_provenance": {
            "invalid_action_policy": options["invalid_action_policy"],
            "projected_values_without_applied_control": invalid_action_values,
            "final_observation_policy": "not emitted as a LeRobot transition row",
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
                "feature": camera_keys[camera.camera_name],
                "width": camera.width,
                "height": camera.height,
                "color_space": camera.color_space,
            }
            for camera in cameras
        ],
        "episodes": len(dataset.episodes),
        "steps": sample_count,
        "source_observations": dataset.total_steps,
        "dataset_name": options["dataset_name"],
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


__all__ = ("export_lerobot_v3",)
