"""Lazy registry for simulator-free robot-learning dataset exporters.

The registry is intentionally small and dependency-free.  Heavy format libraries are
resolved only after a user explicitly starts an export, so installing the Viewer does
not change recording, playback, or interactive inspection performance.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from ..errors import ViewerExportError, ViewerLimitError

if TYPE_CHECKING:
    from ..document import FSRDocument
    from .model import TrainingDataset


_FORMAT_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]


@dataclass(frozen=True)
class TrainingExportOptions:
    """Portable choices shared by every training exporter.

    ``cameras=()`` means every RGB camera present when ``include_cameras`` is true.
    Setting ``include_cameras`` false explicitly requests a numeric-only dataset. An
    empty task is represented as unavailable in the provenance manifest; exporters
    must not silently invent task, reward, success, or terminal semantics.
    """

    dataset_name: str = "fastsim_dataset"
    cameras: tuple[str, ...] = ()
    task: str | None = None
    robot_type: str | None = None
    action_encoding: Literal["format-default", "physical", "minmax"] = "format-default"
    invalid_action_policy: Literal["bootstrap-hold", "reject"] = "bootstrap-hold"
    include_cameras: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_name, str):
            raise ValueError("dataset_name must be a string")
        if not isinstance(self.cameras, tuple) or not all(
            isinstance(camera, str) and camera for camera in self.cameras
        ):
            raise ValueError("cameras must be a tuple of non-empty strings")
        if self.task is not None and not isinstance(self.task, str):
            raise ValueError("task must be a string or None")
        if self.robot_type is not None and not isinstance(self.robot_type, str):
            raise ValueError("robot_type must be a string or None")
        if self.action_encoding not in {"format-default", "physical", "minmax"}:
            raise ValueError("action_encoding must be format-default, physical or minmax")
        if self.invalid_action_policy not in {"bootstrap-hold", "reject"}:
            raise ValueError("invalid_action_policy must be bootstrap-hold or reject")
        if type(self.include_cameras) is not bool:
            raise ValueError("include_cameras must be a boolean")

    def as_mapping(self) -> Mapping[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingFormatDescriptor:
    id: str
    label: str
    specification: str
    compatibility: Literal["standard", "compatibility-profile"]
    artifact: str
    required_modules: tuple[str, ...]
    documentation_url: str
    summary: str
    required_executables: tuple[str, ...] = ()
    camera_required_executables: tuple[str, ...] = ()
    minimum_episode_steps: int = 1
    minimum_step_policy: Literal["every-episode", "at-least-one-episode"] = "every-episode"

    def __post_init__(self) -> None:
        if not _FORMAT_ID.fullmatch(self.id):
            raise ValueError(f"invalid training format ID: {self.id!r}")
        if self.minimum_episode_steps < 1:
            raise ValueError("minimum_episode_steps must be positive")

    @property
    def available(self) -> bool:
        return bool(self.dependency_status(include_cameras=False)["ready"])

    def dependency_status(self, *, include_cameras: bool) -> dict[str, object]:
        """Return unconditional and camera-conditional dependency readiness."""

        missing = tuple(module for module in self.required_modules if importlib.util.find_spec(module) is None)
        resolved_executables = {executable: shutil.which(executable) for executable in self.required_executables}
        missing_executables = tuple(executable for executable, path in resolved_executables.items() if path is None)
        resolved_camera_executables = {
            executable: shutil.which(executable) for executable in self.camera_required_executables
        }
        conditional_missing = tuple(
            executable for executable, path in resolved_camera_executables.items() if include_cameras and path is None
        )
        return {
            "ready": not missing and not missing_executables and not conditional_missing,
            "include_cameras": include_cameras,
            "required_modules": list(self.required_modules),
            "missing_modules": list(missing),
            "required_executables": list(self.required_executables),
            "resolved_executables": resolved_executables,
            "missing_executables": list(missing_executables),
            "camera_required_executables": list(self.camera_required_executables),
            "resolved_camera_executables": resolved_camera_executables,
            "missing_camera_executables": list(conditional_missing),
        }

    def to_json(self) -> dict[str, object]:
        base = self.dependency_status(include_cameras=False)
        missing = tuple(cast(list[str], base["missing_modules"]))
        missing_executables = tuple(cast(list[str], base["missing_executables"]))
        camera_missing = tuple(
            executable for executable in self.camera_required_executables if shutil.which(executable) is None
        )
        return {
            "id": self.id,
            "label": self.label,
            "specification": self.specification,
            "compatibility": self.compatibility,
            "artifact": self.artifact,
            "available": not missing and not missing_executables,
            "camera_available": not missing and not missing_executables and not camera_missing,
            "missing_modules": list(missing),
            "missing_executables": list(missing_executables),
            "conditional_requirements": [
                {
                    "when": "one or more RGB cameras are selected",
                    "required_executables": list(self.camera_required_executables),
                    "missing_executables": list(camera_missing),
                }
            ]
            if self.camera_required_executables
            else [],
            "minimum_steps": {
                "count": self.minimum_episode_steps,
                "scope": self.minimum_step_policy,
            },
            "install": (
                None
                if not missing and not missing_executables
                else 'python -m pip install "fastsim-fsr-viewer[training]"; install ffmpeg on the host when listed'
            ),
            "documentation_url": self.documentation_url,
            "summary": self.summary,
        }


class TrainingWriter(Protocol):
    def __call__(
        self,
        document: FSRDocument,
        dataset: TrainingDataset,
        output_dir: Path,
        *,
        options: Mapping[str, object] | None = None,
    ) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class TrainingExportRuntime:
    """Frozen optional writer runtime contract.

    Existing serializers remain valid because the orchestrator detects support for
    the keyword-only ``runtime`` parameter. New serializers may accept
    ``runtime: TrainingExportRuntime | None = None`` and call ``checkpoint`` and
    ``report`` inside their inner loops. The orchestrator still enforces the final
    byte bound before publication, regardless of writer support.
    """

    max_bytes: int
    progress: ProgressCallback | None = None
    cancelled: CancelCallback | None = None

    def __post_init__(self) -> None:
        if type(self.max_bytes) is not int or self.max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")

    def checkpoint(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise ViewerExportError("training export was cancelled")

    def report(self, value: float, detail: str) -> None:
        self.checkpoint()
        if self.progress is not None:
            self.progress(max(0.0, min(1.0, float(value))), detail)

    def enforce_bytes(self, value: int) -> None:
        if value > self.max_bytes:
            raise ViewerLimitError(
                f"training export is {value} bytes and exceeds the {self.max_bytes}-byte export limit"
            )


def invoke_training_writer(
    writer: TrainingWriter,
    document: FSRDocument,
    dataset: TrainingDataset,
    output_dir: Path,
    *,
    options: Mapping[str, object],
    runtime: TrainingExportRuntime,
) -> Mapping[str, object]:
    """Invoke legacy or runtime-aware writers without masking writer TypeErrors."""

    runtime.checkpoint()
    parameters = inspect.signature(writer).parameters
    if "runtime" in parameters:
        value = writer(  # type: ignore[call-arg]
            document,
            dataset,
            output_dir,
            options=options,
            runtime=runtime,
        )
    else:
        value = writer(document, dataset, output_dir, options=options)
    runtime.checkpoint()
    return value


@dataclass(frozen=True)
class _Registration:
    descriptor: TrainingFormatDescriptor
    module: str
    attribute: str


class TrainingFormatRegistry:
    """Immutable-by-default map from public format IDs to lazy writer imports."""

    def __init__(self) -> None:
        self._entries: dict[str, _Registration] = {}

    def register(
        self,
        descriptor: TrainingFormatDescriptor,
        *,
        module: str,
        attribute: str,
    ) -> None:
        if descriptor.id in self._entries:
            raise ValueError(f"training format is already registered: {descriptor.id}")
        self._entries[descriptor.id] = _Registration(descriptor, module, attribute)

    def descriptors(self) -> tuple[TrainingFormatDescriptor, ...]:
        return tuple(entry.descriptor for entry in self._entries.values())

    def descriptor(self, format_id: str) -> TrainingFormatDescriptor:
        try:
            return self._entries[format_id].descriptor
        except KeyError as error:
            supported = ", ".join(self._entries)
            raise ValueError(f"unknown training format {format_id!r}; choose one of: {supported}") from error

    def writer(self, format_id: str, *, include_cameras: bool = False) -> TrainingWriter:
        entry = self._entries.get(format_id)
        if entry is None:
            self.descriptor(format_id)
            raise AssertionError("unreachable")
        dependency = entry.descriptor.dependency_status(include_cameras=include_cameras)
        missing = tuple(cast(list[str], dependency["missing_modules"]))
        missing_executables = tuple(cast(list[str], dependency["missing_executables"])) + tuple(
            cast(list[str], dependency["missing_camera_executables"])
        )
        if missing or missing_executables:
            details: list[str] = []
            if missing:
                details.append(
                    f"missing Python modules: {', '.join(missing)}; "
                    'install them with: python -m pip install "fastsim-fsr-viewer[training]"'
                )
            if missing_executables:
                details.append(
                    f"missing host executables on PATH: {', '.join(missing_executables)}; "
                    "install them with the operating system package manager"
                )
            raise ViewerExportError(f"{entry.descriptor.label} export is unavailable: {'; '.join(details)}")
        value: Any = getattr(importlib.import_module(entry.module), entry.attribute)
        if not callable(value):
            raise TypeError(f"registered training writer is not callable: {entry.module}:{entry.attribute}")
        return cast(TrainingWriter, value)


def _builtins() -> TrainingFormatRegistry:
    registry = TrainingFormatRegistry()
    registry.register(
        TrainingFormatDescriptor(
            id="lerobot-v3",
            label="LeRobotDataset v3",
            specification="LeRobotDataset v3.0",
            compatibility="standard",
            artifact="directory",
            required_modules=("numpy", "pyarrow"),
            documentation_url="https://huggingface.co/docs/lerobot/lerobot-dataset-v3",
            summary="Parquet sensorimotor data, per-camera MP4, and relational episode metadata.",
            camera_required_executables=("ffmpeg",),
            minimum_episode_steps=2,
        ),
        module="fastsim_fsr_viewer.training.lerobot",
        attribute="export_lerobot_v3",
    )
    registry.register(
        TrainingFormatDescriptor(
            id="rlds-tfds",
            label="RLDS / TFDS",
            specification="RLDS episode-step schema in a TFDS directory",
            compatibility="standard",
            artifact="directory",
            required_modules=("numpy", "tensorflow_datasets", "google_crc32c"),
            documentation_url="https://github.com/google-research/rlds/blob/main/README.md",
            summary="Nested episodic steps for sequential decision making and Open-X-style pipelines.",
        ),
        module="fastsim_fsr_viewer.training.rlds",
        attribute="export_rlds_tfds",
    )
    registry.register(
        TrainingFormatDescriptor(
            id="robomimic-hdf5",
            label="robomimic HDF5",
            specification="robomimic dataset structure",
            compatibility="compatibility-profile",
            artifact="hdf5",
            required_modules=("numpy", "h5py"),
            documentation_url="https://robomimic.github.io/docs/datasets/overview.html",
            summary="One HDF5 file containing demonstrations, state/action arrays, and image observations.",
            minimum_episode_steps=2,
            minimum_step_policy="at-least-one-episode",
        ),
        module="fastsim_fsr_viewer.training.robomimic",
        attribute="export_robomimic_hdf5",
    )
    registry.register(
        TrainingFormatDescriptor(
            id="diffusion-policy-zarr",
            label="Diffusion Policy Zarr",
            specification="Diffusion Policy ReplayBuffer layout",
            compatibility="compatibility-profile",
            artifact="zarr-v2",
            required_modules=("numpy", "zarr", "numcodecs"),
            documentation_url="https://github.com/real-stanford/diffusion_policy/blob/main/README.md",
            summary="Chunked Zarr arrays plus episode boundaries compatible with ReplayBuffer-style loaders.",
            minimum_episode_steps=2,
            minimum_step_policy="at-least-one-episode",
        ),
        module="fastsim_fsr_viewer.training.diffusion_policy",
        attribute="export_diffusion_policy_zarr",
    )
    return registry


BUILTIN_TRAINING_FORMATS = _builtins()


def training_format_descriptors() -> tuple[TrainingFormatDescriptor, ...]:
    return BUILTIN_TRAINING_FORMATS.descriptors()


def training_format_catalog() -> list[dict[str, object]]:
    return [descriptor.to_json() for descriptor in training_format_descriptors()]


def resolve_training_writer(format_id: str, *, include_cameras: bool = False) -> TrainingWriter:
    return BUILTIN_TRAINING_FORMATS.writer(format_id, include_cameras=include_cameras)


__all__ = (
    "BUILTIN_TRAINING_FORMATS",
    "TrainingExportOptions",
    "TrainingExportRuntime",
    "TrainingFormatDescriptor",
    "TrainingFormatRegistry",
    "TrainingWriter",
    "invoke_training_writer",
    "resolve_training_writer",
    "training_format_catalog",
    "training_format_descriptors",
)
