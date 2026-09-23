"""Backend-neutral, serializer-friendly training episode values."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainingAxis:
    """One physical joint axis shared by aligned state and action tuples.

    A physical joint can be exposed through more than one overlapping FastSim
    resource group.  ``resource_group`` is the stable primary label retained for
    existing serializers, while ``resource_groups`` records every equivalent
    command route.  ``joint_index`` is populated when observation provenance gives
    an authoritative articulation order.
    """

    full_name: str
    entity_id: str
    resource_group: str
    axis_name: str
    unit: str
    joint_index: int | None = None
    resource_groups: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CameraDescriptor:
    """Static RGB camera contract discovered from the validated FSR index."""

    camera_name: str
    stream_id: str
    width: int
    height: int
    color_space: str


@dataclass(frozen=True, slots=True)
class CameraFrameRef:
    """A lightweight pointer to one RGB record; it never owns image pixels."""

    camera_name: str
    stream_id: str
    generation: int
    tick: int
    sim_time_s: float | None
    record_sequence: int


@dataclass(frozen=True, slots=True)
class TrainingStep:
    """One clock-aligned training step.

    ``state``, ``action``, and ``action_valid`` are positionally aligned with the
    dataset's ``axes`` tuple.  ``action`` is the position target applied *after*
    this post-physics observation and leading to the next observation.  A false
    validity bit distinguishes a measured-state bootstrap value from a causal
    action.  Consequently every episode's final observation has an all-false
    validity mask.
    """

    step_index: int
    generation: int
    tick: int
    sim_time_s: float | None
    anchor_record_sequence: int
    state: tuple[float | None, ...]
    action: tuple[float | None, ...]
    action_valid: tuple[bool, ...]
    camera_frames: tuple[CameraFrameRef, ...]


@dataclass(frozen=True, slots=True)
class TrainingEpisode:
    """One reset generation or contiguous retained source interval as an episode."""

    episode_index: int
    episode_id: str
    generation: int
    steps: tuple[TrainingStep, ...]
    terminal: bool
    truncated: bool


@dataclass(frozen=True, slots=True)
class TrainingDataset:
    """Memory-bounded intermediate representation consumed by format serializers."""

    schema_version: str
    source_name: str
    source_sha256: str
    axes: tuple[TrainingAxis, ...]
    cameras: tuple[CameraDescriptor, ...]
    episodes: tuple[TrainingEpisode, ...]
    total_steps: int
    truncated: bool


__all__ = (
    "CameraDescriptor",
    "CameraFrameRef",
    "TrainingAxis",
    "TrainingDataset",
    "TrainingEpisode",
    "TrainingStep",
)
