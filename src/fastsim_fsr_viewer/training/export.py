"""Public orchestration for native and ZIP-packaged training exports."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, TypeGuard

from ..document import FSRDocument
from ..errors import ViewerExportError, ViewerLimitError
from ..model import RangeQuery
from .model import TrainingDataset
from .projection import project_training_episodes
from .registry import (
    BUILTIN_TRAINING_FORMATS,
    TrainingExportOptions,
    TrainingExportRuntime,
    invoke_training_writer,
    resolve_training_writer,
)

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class PreparedTrainingExport:
    """One projected range and its format-aware preflight result.

    Preparing once lets CLI and asynchronous HTTP jobs report preflight details
    without decoding the same FSR range a second time during serialization.
    """

    format_id: str
    options: TrainingExportOptions
    query: RangeQuery
    limit: int | None
    dataset: TrainingDataset
    preflight: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _OutputGuard:
    kind: str
    entries: tuple[tuple[str, int, int, int, int, int, int], ...]
    content_sha256: str
    max_file_bytes: int


class _RetainPublicationEvidence(ViewerExportError):
    """A rollback could not be proven; private staging must not be deleted."""


def prepare_training_export(
    document: FSRDocument,
    format_id: str,
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    options: TrainingExportOptions | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
) -> PreparedTrainingExport:
    """Project once and compute a reusable, format-aware preflight report."""

    options = options or TrainingExportOptions()
    _check_cancelled(cancelled)
    _notify(progress, 0.01, "projecting episodes")
    resolved_query = query or RangeQuery()
    dataset = project_training_episodes(
        document,
        query=resolved_query,
        limit=limit,
        include_cameras=options.include_cameras,
        camera_names=options.cameras or None,
        cancelled=cancelled,
    )
    _check_cancelled(cancelled)
    _validate_dataset(dataset, options)
    preflight = _preflight_projected_dataset(dataset, format_id=format_id, options=options)
    _notify(progress, 1.0, "preflight complete")
    return PreparedTrainingExport(format_id, options, resolved_query, limit, dataset, preflight)


def preflight_training_export(
    document: FSRDocument,
    format_id: str,
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    options: TrainingExportOptions | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
) -> dict[str, object]:
    """Project a bounded range and report exactly which semantics are available."""

    prepared = prepare_training_export(
        document,
        format_id,
        query=query,
        limit=limit,
        options=options,
        progress=progress,
        cancelled=cancelled,
    )
    return dict(prepared.preflight)


def write_training_dataset(
    document: FSRDocument,
    format_id: str,
    output_dir: Path,
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    options: TrainingExportOptions | None = None,
    force: bool = False,
    max_bytes: int | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
    prepared: PreparedTrainingExport | None = None,
) -> Mapping[str, object]:
    """Write one native dataset directory and publish it atomically."""

    options = options or TrainingExportOptions()
    byte_limit = _effective_max_bytes(document, max_bytes)
    output_dir = Path(output_dir)
    _validate_output_target(output_dir)
    output_guard = _ensure_native_replaceable(
        output_dir,
        force=force,
        format_id=format_id,
        max_bytes=byte_limit,
    )
    parent = output_dir.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.training-", dir=parent))
    staging = staging_root / output_dir.name
    staging.mkdir()
    retain_staging = False
    try:
        prepared = _resolve_prepared(
            prepared,
            document,
            format_id,
            query=query,
            limit=limit,
            options=options,
            progress=lambda value, detail: _notify(progress, 0.05 + value * 0.15, detail),
            cancelled=cancelled,
        )
        dataset = prepared.dataset
        preflight = prepared.preflight
        _require_ready(preflight)
        _check_cancelled(cancelled)
        _notify(progress, 0.20, "writing native dataset")
        writer = resolve_training_writer(format_id, include_cameras=bool(preflight["cameras"]))
        runtime = TrainingExportRuntime(
            max_bytes=byte_limit,
            progress=lambda value, detail: _notify(progress, 0.20 + value * 0.70, detail),
            cancelled=cancelled,
        )
        result = dict(
            invoke_training_writer(
                writer,
                document,
                dataset,
                staging,
                options=options.as_mapping(),
                runtime=runtime,
            )
        )
        _check_cancelled(cancelled)
        _require_manifest(staging, format_id=format_id, dataset=dataset)
        size_bytes = _bounded_tree_size(staging, max_bytes=byte_limit)
        _notify(progress, 0.95, "publishing dataset")
        _atomic_guarded_publish(staging, output_dir, output_guard)
        _notify(progress, 1.0, "completed")
        return _canonical_result(
            result,
            dataset=dataset,
            preflight=preflight,
            format_id=format_id,
            output=output_dir,
            size_bytes=size_bytes,
        )
    except _RetainPublicationEvidence:
        retain_staging = True
        raise
    except (ViewerExportError, ViewerLimitError, ValueError, RuntimeError):
        raise
    except BaseException as error:
        raise ViewerExportError(f"{format_id} export failed: {error}") from error
    finally:
        if not retain_staging:
            shutil.rmtree(staging_root, ignore_errors=True)


def export_training_archive(
    document: FSRDocument,
    format_id: str,
    output: Path,
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    options: TrainingExportOptions | None = None,
    force: bool = False,
    max_bytes: int | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
    prepared: PreparedTrainingExport | None = None,
) -> Mapping[str, object]:
    """Write a native dataset into an atomic, non-recompressed ZIP artifact."""

    options = options or TrainingExportOptions()
    byte_limit = _effective_max_bytes(document, max_bytes)
    output = Path(output)
    _validate_output_target(output)
    if output.suffix.lower() != ".zip":
        raise ValueError("training archive output must end in .zip")
    output_guard = _ensure_archive_replaceable(
        output,
        force=force,
        format_id=format_id,
        max_bytes=byte_limit,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix=f".{output.stem}.archive-", dir=output.parent.resolve()))
    native = temporary_root / _safe_dataset_name(options.dataset_name)
    part = temporary_root / f"{output.name}.part"
    retain_temporary_root = False
    try:
        prepared = _resolve_prepared(
            prepared,
            document,
            format_id,
            query=query,
            limit=limit,
            options=options,
            progress=lambda value, detail: _notify(progress, value * 0.15, detail),
            cancelled=cancelled,
        )
        native_result = write_training_dataset(
            document,
            format_id,
            native,
            query=query,
            limit=limit,
            options=options,
            max_bytes=byte_limit,
            progress=lambda value, detail: _notify(progress, value * 0.85, detail),
            cancelled=cancelled,
            prepared=prepared,
        )
        _check_cancelled(cancelled)
        files = tuple(path for path in sorted(native.rglob("*")) if path.is_file())
        native_size = sum(path.stat().st_size for path in files)
        if native_size > byte_limit:
            raise ViewerLimitError(
                f"native training dataset is {native_size} bytes and exceeds the {byte_limit}-byte export limit"
            )
        with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            total = max(1, len(files))
            for index, path in enumerate(files, 1):
                _check_cancelled(cancelled)
                archive.write(path, Path(native.name) / path.relative_to(native))
                if part.stat().st_size > byte_limit:
                    raise ViewerLimitError("training archive exceeds the configured export byte limit")
                _notify(progress, 0.85 + 0.14 * index / total, f"packaging {path.name}")
        if part.stat().st_size > byte_limit:
            raise ViewerLimitError("training archive exceeds the configured export byte limit")
        _atomic_guarded_publish(part, output, output_guard)
        _notify(progress, 1.0, "completed")
        return {
            **native_result,
            "output": str(output),
            "archive": "zip-store",
            "size_bytes": output.stat().st_size,
        }
    except _RetainPublicationEvidence:
        retain_temporary_root = True
        raise
    finally:
        if not retain_temporary_root:
            shutil.rmtree(temporary_root, ignore_errors=True)


def _resolve_prepared(
    prepared: PreparedTrainingExport | None,
    document: FSRDocument,
    format_id: str,
    *,
    query: RangeQuery | None,
    limit: int | None,
    options: TrainingExportOptions,
    progress: ProgressCallback | None,
    cancelled: CancelCallback | None,
) -> PreparedTrainingExport:
    if prepared is None:
        return prepare_training_export(
            document,
            format_id,
            query=query,
            limit=limit,
            options=options,
            progress=progress,
            cancelled=cancelled,
        )
    if prepared.format_id != format_id:
        raise ValueError("prepared training export format does not match the requested format")
    if prepared.options != options:
        raise ValueError("prepared training export options do not match the requested options")
    if prepared.query != (query or RangeQuery()) or prepared.limit != limit:
        raise ValueError("prepared training export range does not match the requested range")
    if prepared.dataset.source_sha256 != document.file_sha256:
        raise ValueError("prepared training export belongs to a different FSR document")
    _check_cancelled(cancelled)
    return prepared


def _canonical_result(
    writer_result: Mapping[str, object],
    *,
    dataset: TrainingDataset,
    preflight: Mapping[str, object],
    format_id: str,
    output: Path,
    size_bytes: int,
) -> dict[str, object]:
    transition_samples = sum(max(0, len(episode.steps) - 1) for episode in dataset.episodes)
    if format_id == "rlds-tfds":
        sample_count = dataset.total_steps
        episode_count = len(dataset.episodes)
    elif format_id == "lerobot-v3":
        sample_count = transition_samples
        episode_count = len(dataset.episodes)
    elif format_id in {"robomimic-hdf5", "diffusion-policy-zarr"}:
        sample_count = transition_samples
        episode_count = sum(len(episode.steps) > 1 for episode in dataset.episodes)
    else:
        # Third-party writers predating the standard format set retain the source
        # observation cardinality until they declare their own sample count.
        sample_count = dataset.total_steps
        episode_count = len(dataset.episodes)
    _require_writer_count(writer_result, "sample_count", sample_count)
    _require_writer_count(writer_result, "episode_count", episode_count)
    return {
        **writer_result,
        "schema": "fastsim-fsr-training-export-result/1",
        "format": format_id,
        "output": str(output),
        "source_episodes": len(dataset.episodes),
        "source_observations": dataset.total_steps,
        "transition_samples": transition_samples,
        "episode_count": episode_count,
        "sample_count": sample_count,
        # ``episodes`` and ``steps`` are retained as concise aliases, but now
        # always describe the physical output rather than the source projection.
        "episodes": episode_count,
        "steps": sample_count,
        "size_bytes": size_bytes,
        "preflight": dict(preflight),
    }


def _require_writer_count(result: Mapping[str, object], key: str, expected: int) -> None:
    value = result.get(key)
    if value is not None and value != expected:
        raise ViewerExportError(
            f"training writer reported {key}={value!r}, expected {expected} from the projected dataset"
        )


def _validate_dataset(dataset: TrainingDataset, options: TrainingExportOptions) -> None:
    if not dataset.episodes or dataset.total_steps < 1:
        raise ViewerExportError("the selected range contains no complete training steps")
    if not dataset.axes:
        raise ViewerExportError("the recording contains no robot joint state/action axes")
    _selected_camera_names(dataset, options)


def _selected_camera_names(dataset: TrainingDataset, options: TrainingExportOptions) -> tuple[str, ...]:
    if not options.include_cameras:
        return ()
    available = tuple(camera.camera_name for camera in dataset.cameras)
    if not options.cameras:
        return available
    unknown = tuple(camera for camera in options.cameras if camera not in available)
    if unknown:
        raise ViewerExportError(f"unknown training cameras: {', '.join(unknown)}")
    return tuple(dict.fromkeys(options.cameras))


def _preflight_projected_dataset(
    dataset: TrainingDataset,
    *,
    format_id: str,
    options: TrainingExportOptions,
) -> dict[str, object]:
    descriptor = BUILTIN_TRAINING_FORMATS.descriptor(format_id)
    issues: list[dict[str, str]] = []
    warnings: list[str] = []
    selected, selection_issues = _preflight_camera_selection(dataset, options)
    issues.extend(selection_issues)
    dependency = descriptor.dependency_status(include_cameras=bool(selected))
    if not dependency["ready"]:
        missing: list[str] = []
        for key in ("missing_modules", "missing_executables", "missing_camera_executables"):
            values = dependency.get(key)
            if isinstance(values, list):
                missing.extend(str(value) for value in values)
        issues.append(
            {
                "code": "FORMAT_DEPENDENCY_UNAVAILABLE",
                "message": f"{descriptor.label} dependencies are unavailable: {', '.join(missing)}",
            }
        )

    episode_lengths = [len(episode.steps) for episode in dataset.episodes]
    if descriptor.minimum_step_policy == "every-episode":
        step_constraint_ok = bool(episode_lengths) and all(
            length >= descriptor.minimum_episode_steps for length in episode_lengths
        )
    else:
        step_constraint_ok = any(length >= descriptor.minimum_episode_steps for length in episode_lengths)
    if not step_constraint_ok:
        issues.append(
            {
                "code": "FORMAT_MINIMUM_STEPS_UNSATISFIED",
                "message": (
                    f"{descriptor.label} requires {descriptor.minimum_episode_steps} step(s) with scope "
                    f"{descriptor.minimum_step_policy}"
                ),
            }
        )

    expected_values = dataset.total_steps * len(dataset.axes)
    state_finite, state_aligned = _finite_values(dataset, field="state")
    action_finite, action_aligned = _finite_values(dataset, field="action")
    action_valid_aligned = all(
        len(step.action_valid) == len(dataset.axes) for episode in dataset.episodes for step in episode.steps
    )
    transition_action_values = sum(max(0, len(episode.steps) - 1) * len(dataset.axes) for episode in dataset.episodes)
    measured_actions = sum(
        sum(bool(value) for value in step.action_valid[: len(dataset.axes)])
        for episode in dataset.episodes
        for step in episode.steps[:-1]
    )
    reconstructed_actions = max(0, transition_action_values - measured_actions)
    final_structural_action_values = sum(bool(episode.steps) for episode in dataset.episodes) * len(dataset.axes)
    if not state_aligned or state_finite != expected_values:
        issues.append(
            {
                "code": "STATE_VALUES_INCOMPLETE",
                "message": f"finite state coverage is {state_finite}/{expected_values}",
            }
        )
    if not action_aligned or action_finite != expected_values:
        issues.append(
            {
                "code": "ACTION_VALUES_INCOMPLETE",
                "message": f"finite action coverage is {action_finite}/{expected_values}",
            }
        )
    if not action_valid_aligned:
        issues.append(
            {
                "code": "ACTION_VALIDITY_MISALIGNED",
                "message": "one or more action_valid vectors do not match the declared axes",
            }
        )
    if reconstructed_actions:
        if options.invalid_action_policy == "reject":
            issues.append(
                {
                    "code": "RECONSTRUCTED_ACTION_REJECTED",
                    "message": (
                        f"{reconstructed_actions} action value(s) lack applied-control provenance and "
                        "invalid_action_policy is reject"
                    ),
                }
            )
        else:
            warnings.append(
                f"{reconstructed_actions} action value(s) use the measured-state bootstrap/hold value; "
                "consult action_valid before training"
            )

    camera_coverage = _camera_coverage(dataset, selected)
    for coverage in camera_coverage:
        if not coverage["complete"]:
            issues.append(
                {
                    "code": "CAMERA_STEP_COVERAGE_INCOMPLETE",
                    "message": (
                        f"camera {coverage['camera']!r} covers {coverage['covered_steps']}/"
                        f"{coverage['required_steps']} selected steps"
                    ),
                }
            )

    issues.extend(_format_specific_issues(dataset, format_id, selected, options))
    if options.task is None:
        warnings.append("task language is unavailable unless supplied explicitly")
    if dataset.truncated:
        warnings.append(
            "one or more episodes end without explicit task-terminal semantics; "
            "their boundary is preserved as truncated"
        )
    return {
        "schema": "fastsim-fsr-training-preflight/1",
        "ready": not issues,
        "format": {
            "id": descriptor.id,
            "label": descriptor.label,
            "compatibility": descriptor.compatibility,
            "dependencies": dependency,
            "minimum_steps": {
                "count": descriptor.minimum_episode_steps,
                "scope": descriptor.minimum_step_policy,
                "episode_lengths": episode_lengths,
                "satisfied": step_constraint_ok,
            },
        },
        "source": {"name": dataset.source_name, "sha256": dataset.source_sha256},
        "episodes": len(dataset.episodes),
        "steps": dataset.total_steps,
        "axes": len(dataset.axes),
        "cameras": list(selected),
        "camera_coverage": camera_coverage,
        "state_values": expected_values,
        "finite_state_values": state_finite,
        "state_coverage": 1.0 if expected_values == 0 else state_finite / expected_values,
        "action_values": expected_values,
        "transition_action_values": transition_action_values,
        "final_structural_action_values": final_structural_action_values,
        "finite_action_values": action_finite,
        "measured_action_values": measured_actions,
        "reconstructed_action_values": reconstructed_actions,
        "action_coverage": (1.0 if transition_action_values == 0 else measured_actions / transition_action_values),
        "invalid_action_policy": options.invalid_action_policy,
        "semantics": {
            "state": "available" if state_finite == expected_values else "incomplete",
            "action": "available_with_validity" if action_finite == expected_values else "incomplete",
            "rgb": "available" if selected else "not_selected",
            "task": "provided" if options.task is not None else "unavailable",
            "reward": "unavailable",
            "discount": "unavailable",
            "success": "unavailable",
            "terminal": "explicit_task_terminal_only",
        },
        "issues": issues,
        "warnings": warnings,
    }


def _preflight_camera_selection(
    dataset: TrainingDataset,
    options: TrainingExportOptions,
) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    if not options.include_cameras:
        if options.cameras:
            return (), [
                {
                    "code": "CAMERA_SELECTION_CONFLICT",
                    "message": "camera names cannot be selected when include_cameras is false",
                }
            ]
        return (), []
    available = tuple(camera.camera_name for camera in dataset.cameras)
    selected = available if not options.cameras else tuple(dict.fromkeys(options.cameras))
    issues: list[dict[str, str]] = []
    if len(set(options.cameras)) != len(options.cameras):
        issues.append({"code": "DUPLICATE_CAMERA", "message": "selected camera names must be unique"})
    unknown = tuple(camera for camera in selected if camera not in available)
    if unknown:
        issues.append(
            {
                "code": "UNKNOWN_CAMERA",
                "message": f"unknown training cameras: {', '.join(unknown)}",
            }
        )
    return selected, issues


def _finite_values(dataset: TrainingDataset, *, field: str) -> tuple[int, bool]:
    width = len(dataset.axes)
    finite = 0
    aligned = True
    for episode in dataset.episodes:
        for step in episode.steps:
            values = getattr(step, field)
            aligned = aligned and len(values) == width
            finite += sum(_finite_number(value) for value in values[:width])
    return finite, aligned


def _finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _camera_coverage(dataset: TrainingDataset, selected: tuple[str, ...]) -> list[dict[str, object]]:
    descriptors = {camera.camera_name: camera for camera in dataset.cameras}
    result: list[dict[str, object]] = []
    for camera_name in selected:
        descriptor = descriptors.get(camera_name)
        covered = 0
        missing: list[dict[str, object]] = []
        for episode in dataset.episodes:
            for step in episode.steps:
                refs = tuple(ref for ref in step.camera_frames if ref.camera_name == camera_name)
                exact = descriptor is not None and len(refs) == 1 and refs[0].stream_id == descriptor.stream_id
                if exact:
                    covered += 1
                elif len(missing) < 32:
                    missing.append(
                        {
                            "episode": episode.episode_index,
                            "generation": step.generation,
                            "step": step.step_index,
                            "tick": step.tick,
                            "references": len(refs),
                        }
                    )
        result.append(
            {
                "camera": camera_name,
                "required_steps": dataset.total_steps,
                "covered_steps": covered,
                "coverage": 1.0 if dataset.total_steps == 0 else covered / dataset.total_steps,
                "complete": covered == dataset.total_steps,
                "missing_examples": missing,
            }
        )
    return result


def _format_specific_issues(
    dataset: TrainingDataset,
    format_id: str,
    selected: tuple[str, ...],
    options: TrainingExportOptions,
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []

    def add(code: str, message: str) -> None:
        issues.append({"code": code, "message": message})

    if not options.dataset_name.strip():
        add("INVALID_DATASET_NAME", "dataset_name must be non-empty")
    elif len(options.dataset_name) > 128:
        add("INVALID_DATASET_NAME", "dataset_name must contain at most 128 characters")
    if options.task is not None and not options.task.strip():
        add("INVALID_TASK", "task must be non-empty when supplied")
    elif options.task is not None and len(options.task) > 4_096:
        add("INVALID_TASK", "task must contain at most 4096 characters")
    if options.robot_type is not None and not options.robot_type.strip():
        add("INVALID_ROBOT_TYPE", "robot_type must be non-empty when supplied")
    elif options.robot_type is not None and len(options.robot_type) > 256:
        add("INVALID_ROBOT_TYPE", "robot_type must contain at most 256 characters")
    if len(selected) > 32:
        add("TOO_MANY_CAMERAS", "training export may select at most 32 cameras")

    descriptors = {camera.camera_name: camera for camera in dataset.cameras}
    selected_descriptors = tuple(descriptors[name] for name in selected if name in descriptors)
    timestamps = [step.sim_time_s for episode in dataset.episodes for step in episode.steps]
    if format_id in {"lerobot-v3", "rlds-tfds"} and any(
        value is None or not math.isfinite(value) for value in timestamps
    ):
        add("NONFINITE_TIMESTAMP", f"{format_id} requires finite simulation timestamps")
    if format_id == "lerobot-v3":
        odd = [camera.camera_name for camera in selected_descriptors if camera.width % 2 or camera.height % 2]
        if odd:
            add("NONPORTABLE_VIDEO_DIMENSIONS", f"H.264 yuv420p requires even camera dimensions: {', '.join(odd)}")
        normalized = [re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") for name in selected]
        if any(not value for value in normalized) or len(set(normalized)) != len(normalized):
            add("CAMERA_KEY_COLLISION", "selected cameras cannot be mapped to unique LeRobot feature keys")
        intervals: list[float] = []
        for episode in dataset.episodes:
            previous: float | None = None
            for step in episode.steps:
                value = step.sim_time_s
                if value is not None and math.isfinite(value):
                    if previous is not None and value > previous:
                        intervals.append(value - previous)
                    previous = value
        if intervals:
            intervals.sort()
            fps = round(1.0 / intervals[len(intervals) // 2])
            if not 1 <= fps <= 1_000:
                add("DERIVED_FPS_OUT_OF_RANGE", f"derived LeRobotDataset fps is outside [1,1000]: {fps}")
    elif format_id == "rlds-tfds":
        normalized_name = re.sub(r"[^a-z0-9_]+", "_", options.dataset_name.strip().lower()).strip("_")
        if not normalized_name or not normalized_name[0].isalpha():
            add("INVALID_DATASET_NAME", "RLDS TFDS dataset_name must begin with a letter")
        normalized = [re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") for name in selected]
        if any(not value for value in normalized) or len(set(normalized)) != len(normalized):
            add("CAMERA_KEY_COLLISION", "selected cameras cannot be mapped to unique RLDS feature keys")
    elif format_id == "robomimic-hdf5" and options.action_encoding == "physical":
        values = [
            float(value)
            for episode in dataset.episodes
            for step in episode.steps[:-1]
            for value in step.action
            if _finite_number(value)
        ]
        if any(value < -1.0 or value > 1.0 for value in values):
            add("ROBOMIMIC_ACTION_RANGE", "physical robomimic actions must remain within [-1,1]")
    elif format_id == "diffusion-policy-zarr":
        unsafe = [name for name in selected if not name or name in {"state", "action"} or "/" in name or "\\" in name]
        if unsafe:
            add("UNSAFE_CAMERA_KEY", f"unsafe Diffusion Policy camera keys: {', '.join(unsafe)}")
        try:
            zarr_version = metadata.version("zarr")
        except metadata.PackageNotFoundError:
            zarr_version = None
        if zarr_version is not None and zarr_version.split(".", 1)[0] != "2":
            add("UNSUPPORTED_ZARR_VERSION", f"Diffusion Policy export requires Zarr v2, found {zarr_version}")
    return issues


def _require_ready(preflight: Mapping[str, object]) -> None:
    if preflight.get("ready") is True:
        return
    raw = preflight.get("issues")
    issues = raw if isinstance(raw, list) else []
    messages = [str(item.get("message")) for item in issues if isinstance(item, Mapping) and item.get("message")]
    raise ViewerExportError("training export preflight failed: " + "; ".join(messages or ["unknown issue"]))


def _safe_dataset_name(value: str) -> str:
    candidate = re_sub_nonportable(value.strip())
    if not candidate:
        raise ValueError("dataset_name must contain at least one letter or digit")
    return candidate[:96]


def re_sub_nonportable(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")


def _require_manifest(
    output_dir: Path,
    *,
    format_id: str,
    dataset: TrainingDataset,
) -> None:
    manifest = output_dir / "fastsim_export_manifest.json"
    if not manifest.is_file():
        raise ViewerExportError("training writer did not produce fastsim_export_manifest.json")
    try:
        payload: Any = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ViewerExportError("training writer produced an invalid provenance manifest") from error
    if not isinstance(payload, dict) or payload.get("schema") != "fastsim-training-export-manifest/1":
        raise ViewerExportError("training provenance manifest has an unsupported schema")
    format_value = payload.get("format")
    source = payload.get("source")
    projection = payload.get("projection")
    alignment = payload.get("alignment")
    semantics = payload.get("semantics")
    action_encoding = payload.get("action_encoding")
    exporter = payload.get("exporter")
    selection = payload.get("selection")
    if not isinstance(format_value, dict) or format_value.get("id") != format_id:
        raise ViewerExportError("training provenance manifest format does not match the requested writer")
    if not isinstance(source, dict) or source.get("sha256") != dataset.source_sha256:
        raise ViewerExportError("training provenance manifest does not identify the projected FSR source")
    if not isinstance(projection, dict) or projection.get("schema_version") != dataset.schema_version:
        raise ViewerExportError("training provenance manifest does not describe the projected episodes")
    if projection.get("source_observations") != dataset.total_steps:
        raise ViewerExportError("training provenance manifest source observation count is inconsistent")
    if projection.get("source_episodes") != len(dataset.episodes):
        raise ViewerExportError("training provenance manifest source episode count is inconsistent")
    expected_samples = sum(max(0, len(episode.steps) - 1) for episode in dataset.episodes)
    if projection.get("transition_samples") != expected_samples:
        raise ViewerExportError("training provenance manifest transition sample count is inconsistent")
    transition_formats = {"lerobot-v3", "robomimic-hdf5", "diffusion-policy-zarr"}
    if format_id in transition_formats:
        expected_output_episodes = (
            len(dataset.episodes)
            if format_id == "lerobot-v3"
            else sum(len(episode.steps) > 1 for episode in dataset.episodes)
        )
    else:
        expected_output_episodes = len(dataset.episodes)
    if projection.get("episodes") != expected_output_episodes:
        raise ViewerExportError("training provenance manifest output episode count is inconsistent")
    if not isinstance(alignment, dict) or not isinstance(semantics, dict):
        raise ViewerExportError("training provenance manifest is missing alignment or semantic contracts")
    if (
        not isinstance(exporter, dict)
        or exporter.get("name") != "fastsim-fsr-viewer"
        or not isinstance(exporter.get("version"), str)
    ):
        raise ViewerExportError("training provenance manifest is missing the exporter identity")
    if not isinstance(selection, dict) or not isinstance(selection.get("episodes"), list):
        raise ViewerExportError("training provenance manifest is missing its projected selection bounds")
    if not isinstance(action_encoding, dict) or action_encoding.get("requested") not in {
        "format-default",
        "physical",
        "minmax",
    }:
        raise ViewerExportError("training provenance manifest is missing its action encoding contract")


def _validate_output_target(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or resolved == Path.home().resolve():
        raise ValueError("refusing to use a broad directory as a training export target")


def _effective_max_bytes(document: object, value: int | None) -> int:
    if value is None:
        limits = getattr(document, "limits", None)
        value = getattr(limits, "max_export_bytes", None)
    if type(value) is not int or value < 1:
        raise ValueError("max_bytes is required and must be a positive integer")
    return value


def _bounded_tree_size(root: Path, *, max_bytes: int) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ViewerExportError("training writer produced a symbolic link")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ViewerExportError("training writer produced a non-regular filesystem entry")
        total += path.stat().st_size
        if total > max_bytes:
            raise ViewerLimitError(
                f"native training dataset is {total} bytes and exceeds the {max_bytes}-byte export limit"
            )
    return total


def _ensure_native_replaceable(
    path: Path,
    *,
    force: bool,
    format_id: str,
    max_bytes: int,
) -> _OutputGuard | None:
    if path.is_symlink():
        raise ValueError("refusing to replace a symbolic-link training export target")
    if not path.exists():
        return None
    if not force:
        raise FileExistsError(f"output already exists: {path}")
    if not path.is_dir():
        raise ValueError("native training export output must be a directory")
    before = _capture_output_guard(path, expected_kind="directory", max_file_bytes=max_bytes)
    _bounded_tree_size(path, max_bytes=max_bytes)
    if not _owned_native_export(path, format_id=format_id):
        raise ValueError("refusing to recursively replace a directory that is not an FSR Viewer training export")
    after = _capture_output_guard(path, expected_kind="directory", max_file_bytes=max_bytes)
    if before != after:
        raise ViewerExportError("training export target changed while its ownership was being verified")
    return after


def _ensure_archive_replaceable(
    path: Path,
    *,
    force: bool,
    format_id: str,
    max_bytes: int,
) -> _OutputGuard | None:
    if path.is_symlink():
        raise ValueError("refusing to replace a symbolic-link training archive target")
    if not path.exists():
        return None
    if not force:
        raise FileExistsError(f"output already exists: {path}")
    if not path.is_file():
        raise ValueError("training archive output must be a regular file")
    if path.stat().st_size > max_bytes:
        raise ViewerLimitError("existing training archive exceeds the configured export byte limit")
    before = _capture_output_guard(path, expected_kind="file", max_file_bytes=max_bytes)
    if not _owned_training_archive(path, format_id=format_id, max_bytes=max_bytes):
        raise ValueError("refusing to replace a file that is not an FSR Viewer training archive")
    after = _capture_output_guard(path, expected_kind="file", max_file_bytes=max_bytes)
    if before != after:
        raise ViewerExportError("training archive target changed while its ownership was being verified")
    return after


def _owned_native_export(path: Path, *, format_id: str) -> bool:
    manifest = path / "fastsim_export_manifest.json"
    try:
        payload: Any = json.loads(_bounded_regular_file_bytes(manifest, max_bytes=1_048_576).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ViewerExportError):
        return False
    return _valid_owned_manifest(payload, format_id=format_id)


def _owned_training_archive(path: Path, *, format_id: str, max_bytes: int) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 1_000_000:
                return False
            total = 0
            seen: set[str] = set()
            for item in entries:
                if item.filename in seen or not _safe_archive_member(item):
                    return False
                seen.add(item.filename)
                total += item.file_size
                if total > max_bytes:
                    return False
            manifests = tuple(
                item
                for item in entries
                if item.filename.count("/") == 1
                and item.filename.endswith("/fastsim_export_manifest.json")
                and item.file_size <= 1_048_576
            )
            if len(manifests) != 1:
                return False
            payload: Any = json.loads(archive.read(manifests[0]).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile, RuntimeError):
        return False
    return _valid_owned_manifest(payload, format_id=format_id)


def _bounded_regular_file_bytes(path: Path, *, max_bytes: int) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_size > max_bytes:
        raise ViewerExportError("training export manifest is not a bounded regular file")
    with path.open("rb") as port:
        payload = port.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ViewerExportError("training export manifest exceeds its byte limit")
    return payload


def _valid_owned_manifest(value: object, *, format_id: str) -> bool:
    if not isinstance(value, dict) or value.get("schema") != "fastsim-training-export-manifest/1":
        return False
    try:
        BUILTIN_TRAINING_FORMATS.descriptor(format_id)
    except ValueError:
        return False
    format_value = value.get("format")
    exporter = value.get("exporter")
    source = value.get("source")
    projection = value.get("projection")
    selection = value.get("selection")
    digest = source.get("sha256") if isinstance(source, dict) else None
    return (
        isinstance(format_value, dict)
        and format_value.get("id") == format_id
        and isinstance(exporter, dict)
        and exporter.get("name") == "fastsim-fsr-viewer"
        and isinstance(exporter.get("version"), str)
        and bool(exporter["version"])
        and isinstance(source, dict)
        and isinstance(source.get("name"), str)
        and isinstance(digest, str)
        and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
        and isinstance(projection, dict)
        and isinstance(projection.get("schema_version"), str)
        and isinstance(projection.get("source_episodes"), int)
        and isinstance(projection.get("source_observations"), int)
        and isinstance(selection, dict)
        and isinstance(selection.get("episodes"), list)
        and isinstance(value.get("alignment"), dict)
        and isinstance(value.get("semantics"), dict)
        and isinstance(value.get("action_encoding"), dict)
    )


def _safe_archive_member(item: zipfile.ZipInfo) -> bool:
    path = Path(item.filename)
    mode = item.external_attr >> 16
    return (
        not item.flag_bits & 0x1
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in item.filename
        and (not mode or not stat.S_ISLNK(mode))
    )


def _renameat2(source: Path, destination: Path, *, flags: int) -> None:
    """Apply one Linux atomic rename primitive without unsafe unlink fallbacks."""

    if os.name != "posix":
        raise ViewerExportError(
            "atomic training export publication is unavailable on this platform; export to a new path"
        )
    library = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(library, "renameat2", None)
    if renameat2 is None:
        raise ViewerExportError("atomic training export publication requires renameat2; export to a new path")
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    result = renameat2(
        at_fdcwd,
        os.fsencode(source),
        at_fdcwd,
        os.fsencode(destination),
        flags,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), destination)


def _atomic_guarded_publish(
    staging: Path,
    destination: Path,
    expected: _OutputGuard | None,
) -> None:
    """Publish without overwriting a target that changed while export was running."""

    rename_noreplace = 1
    rename_exchange = 2
    if expected is None:
        try:
            _renameat2(staging, destination, flags=rename_noreplace)
        except OSError as error:
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                raise ViewerExportError(
                    "training export target appeared while the export was running; it was preserved"
                ) from error
            raise ViewerExportError(f"atomic training export publication failed: {error}") from error
        return

    generated = _capture_output_guard(
        staging,
        expected_kind=expected.kind,
        max_file_bytes=expected.max_file_bytes,
    )
    try:
        _renameat2(staging, destination, flags=rename_exchange)
    except OSError as error:
        raise ViewerExportError(
            f"atomic --force publication failed; the previous target was preserved: {error}"
        ) from error

    try:
        displaced = _capture_output_guard(
            staging,
            expected_kind=None,
            max_file_bytes=expected.max_file_bytes,
        )
    except BaseException as error:
        raise _RetainPublicationEvidence(
            "the target changed during --force publication and could not be inspected safely; "
            f"publication evidence was retained at {staging}"
        ) from error
    if displaced == expected:
        return

    # A different process replaced or mutated the target during the long export.
    # Roll back only while the public path still contains the exact artifact that
    # this invocation generated. This avoids swapping away a second concurrent
    # writer's output.
    try:
        public_now = _capture_output_guard(
            destination,
            expected_kind=generated.kind,
            max_file_bytes=expected.max_file_bytes,
        )
    except BaseException as error:
        raise _RetainPublicationEvidence(
            f"the target changed again during --force rollback; publication evidence was retained at {staging}"
        ) from error
    if public_now != generated:
        raise _RetainPublicationEvidence(
            f"the target changed again during --force rollback; publication evidence was retained at {staging}"
        )
    try:
        _renameat2(staging, destination, flags=rename_exchange)
    except OSError as error:
        raise _RetainPublicationEvidence(
            "the concurrent target could not be restored atomically; publication evidence was retained at "
            f"{staging}: {error}"
        ) from error
    try:
        restored = _capture_output_guard(
            destination,
            expected_kind=displaced.kind,
            max_file_bytes=expected.max_file_bytes,
        )
        rolled_back = _capture_output_guard(
            staging,
            expected_kind=generated.kind,
            max_file_bytes=expected.max_file_bytes,
        )
    except BaseException as error:
        raise _RetainPublicationEvidence(
            f"the concurrent target rollback could not be verified; publication evidence was retained at {staging}"
        ) from error
    if restored != displaced or rolled_back != generated:
        raise _RetainPublicationEvidence(
            f"the concurrent target rollback was not stable; publication evidence was retained at {staging}"
        )
    raise ViewerExportError(
        "training export target changed while export was running; the concurrent target was preserved"
    )


def _capture_output_guard(
    path: Path,
    *,
    expected_kind: str | None,
    max_file_bytes: int,
) -> _OutputGuard:
    """Capture bounded identity/metadata evidence for one publication target."""

    maximum_entries = 1_000_000
    try:
        root_before = path.lstat()
    except OSError as error:
        raise ViewerExportError(f"training export target cannot be inspected: {path}: {error}") from error
    actual_kind = _filesystem_kind(root_before.st_mode)
    if expected_kind is not None and actual_kind != expected_kind:
        raise ViewerExportError(f"training export target changed type; expected {expected_kind}")

    entries: list[tuple[str, int, int, int, int, int, int]] = [_stat_guard_entry(".", root_before)]
    content_sha256 = ""
    if actual_kind == "directory":
        manifest = path / "fastsim_export_manifest.json"
        content_sha256 = _bounded_file_sha256_or_empty(manifest, max_bytes=1_048_576)
        for candidate in sorted(path.rglob("*")):
            if len(entries) >= maximum_entries:
                raise ViewerLimitError(
                    f"training export target contains more than {maximum_entries} filesystem entries"
                )
            info = candidate.lstat()
            entries.append(_stat_guard_entry(candidate.relative_to(path).as_posix(), info))
    elif actual_kind == "file":
        content_sha256 = _bounded_file_sha256_or_empty(path, max_bytes=max_file_bytes)
        if not content_sha256:
            raise ViewerExportError("training archive target could not be hashed within its byte limit")

    root_after = path.lstat()
    if _stat_guard_entry(".", root_before) != _stat_guard_entry(".", root_after):
        raise ViewerExportError("training export target changed while it was being inspected")
    return _OutputGuard(actual_kind, tuple(entries), content_sha256, max_file_bytes)


def _filesystem_kind(mode: int) -> str:
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISLNK(mode):
        return "symlink"
    return "special"


def _stat_guard_entry(relative: str, value: os.stat_result) -> tuple[str, int, int, int, int, int, int]:
    return (
        relative,
        stat.S_IFMT(value.st_mode),
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        # renameat2(RENAME_EXCHANGE) legitimately changes the root inode's ctime.
        # Child ctimes still detect in-place tree mutation; root inode/size/mtime
        # distinguish replacement without turning our own atomic rename into drift.
        0 if relative == "." else value.st_ctime_ns,
    )


def _bounded_file_sha256_or_empty(path: Path, *, max_bytes: int) -> str:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_size > max_bytes:
            return ""
        digest = hashlib.sha256()
        with path.open("rb") as port:
            for block in iter(lambda: port.read(64 << 10), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return ""


def _check_cancelled(cancelled: CancelCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise ViewerExportError("training export was cancelled")


def _notify(progress: ProgressCallback | None, value: float, detail: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, value)), detail)


__all__ = (
    "CancelCallback",
    "PreparedTrainingExport",
    "ProgressCallback",
    "export_training_archive",
    "prepare_training_export",
    "preflight_training_export",
    "write_training_dataset",
)
