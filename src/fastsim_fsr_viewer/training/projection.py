"""Generation-aware, memory-bounded projection from FSR to training episodes."""

from __future__ import annotations

import base64
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from fastsim_recording_format import DecodedRecord, RecordRef, RGBFrame

from ..document import FSRDocument
from ..errors import ViewerExportError, ViewerInputError, ViewerLimitError
from ..model import RangeQuery
from .document import resolve_training_document
from .model import (
    CameraDescriptor,
    CameraFrameRef,
    TrainingAxis,
    TrainingDataset,
    TrainingEpisode,
    TrainingStep,
)

_SCHEMA_VERSION = "fastsim-training-dataset/1"
_JOINT_POSITION_SPACES = frozenset({"joint.position@1", "joint.trajectory_point@1"})
CancelCallback = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class _ObservationBinding:
    key: str
    entity_id: str
    indices: tuple[int, ...]
    unit: str
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _ProjectionContract:
    axes: tuple[TrainingAxis, ...]
    observations: Mapping[str, tuple[_ObservationBinding, ...]]
    command_indices: Mapping[tuple[str, str, str, str], int]
    command_units: Mapping[tuple[str, str, str, str], str]
    resource_axes: Mapping[tuple[str, str], frozenset[str]]
    entity_axis_names: Mapping[str, frozenset[str]]


@dataclass(slots=True)
class _DecodeBudget:
    max_bytes: int
    bytes: int = 0

    def reserve(self, stream_id: str, refs: Sequence[RecordRef]) -> None:
        next_bytes = self.bytes + sum(ref.size_bytes for ref in refs)
        if next_bytes > self.max_bytes:
            raise ViewerLimitError(
                f"training input stream {stream_id!r} would raise encoded decode input to "
                f"{next_bytes} bytes, exceeding the shared limit of {self.max_bytes} bytes"
            )
        self.bytes = next_bytes


class EpisodeProjection:
    """Project one validated document without retaining decoded camera pixels."""

    def __init__(self, document: FSRDocument) -> None:
        self._document = resolve_training_document(document)

    def project(
        self,
        *,
        query: RangeQuery | None = None,
        limit: int | None = None,
        include_cameras: bool = True,
        camera_names: Sequence[str] | None = None,
        cancelled: CancelCallback | None = None,
    ) -> TrainingDataset:
        if type(include_cameras) is not bool:
            raise TypeError("include_cameras must be a boolean")
        selected_camera_names = _normalize_camera_names(camera_names) if include_cameras else None
        _check_cancelled(cancelled)
        effective_query = query or RangeQuery()
        maximum = self._document.limits.max_export_records
        cap = maximum if limit is None else limit
        if type(cap) is not int or not 1 <= cap <= maximum:
            raise ViewerLimitError(f"training step limit must be in [1,{maximum}]")

        manifest = _mapping(self._document.manifest(), "FSR manifest")
        _check_cancelled(cancelled)
        segments = _retained_source_segments(manifest, maximum)
        contract = _projection_contract(manifest, recorded_axes_only=segments is not None)
        axes = contract.axes
        if not axes:
            raise ViewerInputError("training projection requires manifest-declared joint control axes")
        cameras = (
            _camera_descriptors(
                self._document,
                camera_names=selected_camera_names,
                cancelled=cancelled,
            )
            if include_cameras
            else ()
        )
        joint_position_stream = _joint_position_stream(self._document, contract)

        _check_cancelled(cancelled)
        gaps = self._document.gap_refs(query=effective_query, limit=maximum)
        _check_cancelled(cancelled)
        if gaps:
            first = gaps[0]
            raise ViewerInputError(
                f"training projection rejects FSR gaps intersecting the selection: "
                f"{first.stream_id}@generation={first.generation},tick={first.tick}"
            )

        selected_anchor_refs = _anchor_refs(
            self._document,
            joint_position_stream,
            contract,
            query=effective_query,
            limit=maximum,
            cancelled=cancelled,
        )
        limit_truncated = len(selected_anchor_refs) > cap
        selected_anchor_refs = selected_anchor_refs[:cap]
        selected_generations = tuple(sorted({ref.generation for ref in selected_anchor_refs}))
        scalar_values = len(selected_anchor_refs) * len(axes) * 3
        if scalar_values > self._document.limits.max_training_scalar_values:
            raise ViewerLimitError(
                "training projection would retain "
                f"{scalar_values} state/action/validity scalar values, exceeding the configured "
                f"limit of {self._document.limits.max_training_scalar_values}; select a shorter range"
            )
        if len(selected_anchor_refs) * max(1, len(cameras)) > maximum:
            raise ViewerLimitError(f"training projection exceeds the total step/camera-reference limit of {maximum}")

        decode_budget = _DecodeBudget(
            max_bytes=self._document.limits.max_training_input_bytes,
        )
        control_records = self._records_by_generation(
            "control.applied",
            selected_generations,
            budget=decode_budget,
            cancelled=cancelled,
        )
        observation_records = self._records_by_generation(
            "observations.numeric",
            selected_generations,
            budget=decode_budget,
            cancelled=cancelled,
        )
        camera_refs = _camera_refs_by_generation(
            self._document,
            cameras,
            selected_generations,
            maximum,
            cancelled=cancelled,
        )
        run_id = str(manifest.get("run_id", self._document.file_sha256[:16]))
        selected_by_generation = _group_refs(
            selected_anchor_refs,
            selected_generations,
            cancelled=cancelled,
        )

        episodes: list[TrainingEpisode] = []
        emitted = 0
        for generation in selected_generations:
            _check_cancelled(cancelled)
            generation_anchors = selected_by_generation.get(generation, ())
            if not generation_anchors:
                continue
            ranges = segments.get(generation, ()) if segments is not None else ((None, None),)
            if segments is not None and any(
                not any(
                    (start is None or start <= ref.tick) and (end is None or ref.tick < end)
                    for start, end in ranges
                )
                for ref in generation_anchors
            ):
                raise ViewerInputError("training observation lies outside declared retained source segments")
            for segment_index, (start, end) in enumerate(ranges):
                def selected(ref: RecordRef, start: int | None = start, end: int | None = end) -> bool:
                    return (start is None or start <= ref.tick) and (end is None or ref.tick < end)

                anchors = tuple(ref for ref in generation_anchors if selected(ref))
                if not anchors:
                    continue
                # Each retained interval starts fresh: neither action, observation
                # nor camera hold may bridge removed source time.
                segment_cameras = {
                    name: {generation: tuple(ref for ref in values.get(generation, ()) if selected(ref))}
                    for name, values in camera_refs.items()
                }
                steps = self._project_generation(
                    generation,
                    anchors,
                    contract,
                    tuple(record for record in observation_records.get(generation, ()) if selected(record.ref)),
                    tuple(record for record in control_records.get(generation, ()) if selected(record.ref)),
                    cameras,
                    segment_cameras,
                    cancelled=cancelled,
                )
                suffix = f":segment-{segment_index}" if segments is not None else ""
                # Recording boundaries are not task-success/failure labels.
                episodes.append(
                    TrainingEpisode(
                        episode_index=len(episodes),
                        episode_id=f"{run_id}:generation-{generation}{suffix}",
                        generation=generation,
                        steps=steps,
                        terminal=False,
                        truncated=True,
                    )
                )
                emitted += len(steps)
        truncated = limit_truncated or any(episode.truncated for episode in episodes)
        return TrainingDataset(
            schema_version=_SCHEMA_VERSION,
            source_name=self._document.name,
            source_sha256=self._document.file_sha256,
            axes=axes,
            cameras=cameras,
            episodes=tuple(episodes),
            total_steps=emitted,
            truncated=truncated,
        )

    def camera_rgb_frame(self, ref: CameraFrameRef) -> RGBFrame:
        """Decode exactly one referenced RGB frame on demand."""

        if not isinstance(ref, CameraFrameRef):
            raise TypeError("ref must be a CameraFrameRef")
        record_refs = self._document.record_refs(
            ref.stream_id,
            query=RangeQuery(
                generation=ref.generation,
                start_record_sequence=ref.record_sequence,
                end_record_sequence=ref.record_sequence,
            ),
            limit=1,
        )
        if not record_refs:
            raise KeyError((ref.stream_id, ref.record_sequence))
        return self._document.camera_rgb_frame(record_refs[0])

    def _records_by_generation(
        self,
        stream_id: str,
        generations: tuple[int, ...],
        *,
        budget: _DecodeBudget,
        cancelled: CancelCallback | None,
    ) -> dict[int, tuple[DecodedRecord, ...]]:
        _check_cancelled(cancelled)
        try:
            self._document.stream(stream_id)
        except KeyError:
            return {}
        result: dict[int, tuple[DecodedRecord, ...]] = {}
        remaining = self._document.limits.max_export_records
        for generation in generations:
            _check_cancelled(cancelled)
            page = self._document.record_ref_page(
                stream_id,
                query=RangeQuery(generation=generation),
                limit=max(1, remaining),
            )
            if page.has_more or len(page.items) > remaining:
                raise ViewerLimitError(
                    f"training input stream {stream_id!r} exceeds the bounded total decode limit "
                    f"of {self._document.limits.max_export_records} records across selected generations"
                )
            refs = page.items
            remaining -= len(refs)
            budget.reserve(stream_id, refs)
            _check_cancelled(cancelled)
            records: list[DecodedRecord] = []
            if not refs:
                result[generation] = ()
                continue
            for record in self._document.iter_decoded_range(
                stream_id,
                query=RangeQuery(generation=generation),
                limit=len(refs),
            ):
                _check_cancelled(cancelled)
                records.append(record)
            if len(records) != len(refs):
                raise ViewerInputError(f"training input stream {stream_id!r} index and decoded record counts disagree")
            result[generation] = tuple(records)
        return result

    def _project_generation(
        self,
        generation: int,
        anchors: tuple[RecordRef, ...],
        contract: _ProjectionContract,
        observations: tuple[DecodedRecord, ...],
        controls: tuple[DecodedRecord, ...],
        cameras: tuple[CameraDescriptor, ...],
        camera_refs: Mapping[str, Mapping[int, tuple[RecordRef, ...]]],
        *,
        cancelled: CancelCallback | None,
    ) -> tuple[TrainingStep, ...]:
        state: list[float | None] = [None] * len(contract.axes)
        held_action: list[float | None] = [None] * len(contract.axes)
        held_valid = [False] * len(contract.axes)
        observation_iterator = iter(observations)
        control_iterator = iter(controls)
        next_observation = next(observation_iterator, None)
        next_control = next(control_iterator, None)
        camera_positions = {camera.stream_id: 0 for camera in cameras}
        steps: list[TrainingStep] = []
        for anchor_index, anchor in enumerate(anchors):
            _check_cancelled(cancelled)
            while next_observation is not None and next_observation.ref.tick <= anchor.tick:
                _apply_observation(next_observation.decoded, state, contract.observations)
                _check_cancelled(cancelled)
                next_observation = next(observation_iterator, None)
            if any(value is None for value in state):
                raise ViewerInputError(
                    f"joint-position observation at generation={generation},tick={anchor.tick} "
                    "does not cover every declared training axis"
                )

            is_last = anchor_index + 1 == len(anchors)
            if not is_last:
                next_anchor = anchors[anchor_index + 1]
                # FastSim records apply_tick=t before the physics step and records
                # observation tick=t after it.  Therefore commands through the next
                # observation tick causally belong to the current observation.
                while next_control is not None and next_control.ref.tick <= next_anchor.tick:
                    _apply_control(next_control.decoded, held_action, held_valid, contract)
                    _check_cancelled(cancelled)
                    next_control = next(control_iterator, None)
                step_valid = tuple(held_valid)
                action = tuple(
                    held_action[index] if held_valid[index] else state[index] for index in range(len(contract.axes))
                )
            else:
                # No observed successor exists, so no recorded command can be
                # claimed as this observation's causal action.
                step_valid = (False,) * len(contract.axes)
                action = tuple(state)
            frames: list[CameraFrameRef] = []
            for camera in cameras:
                _check_cancelled(cancelled)
                refs = camera_refs[camera.stream_id].get(generation, ())
                position = camera_positions[camera.stream_id]
                while position + 1 < len(refs) and refs[position + 1].tick <= anchor.tick:
                    position += 1
                camera_positions[camera.stream_id] = position
                if refs and refs[position].tick <= anchor.tick:
                    frames.append(_camera_frame_ref(camera, refs[position]))
            steps.append(
                TrainingStep(
                    step_index=len(steps),
                    generation=generation,
                    tick=anchor.tick,
                    sim_time_s=anchor.sim_time_s,
                    anchor_record_sequence=anchor.record_sequence,
                    state=tuple(state),
                    action=action,
                    action_valid=step_valid,
                    camera_frames=tuple(frames),
                )
            )
        return tuple(steps)


def project_training_episodes(
    document: FSRDocument,
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    include_cameras: bool = True,
    camera_names: Sequence[str] | None = None,
    cancelled: CancelCallback | None = None,
) -> TrainingDataset:
    """Convenience wrapper around :class:`EpisodeProjection`."""

    return EpisodeProjection(document).project(
        query=query,
        limit=limit,
        include_cameras=include_cameras,
        camera_names=camera_names,
        cancelled=cancelled,
    )


def _retained_source_segments(
    manifest: Mapping[str, object], maximum: int,
) -> dict[int, tuple[tuple[int, int], ...]] | None:
    """Read the versioned source-time selection without deriving cuts from gaps."""
    source = manifest.get("source_data")
    if source is None:
        return None
    if (not isinstance(source, Mapping) or source.get("schema") != "fastsim-replay-source-data/1"
            or source.get("mode") != "retained_frames"):
        raise ViewerInputError("unsupported retained source_data contract")
    compact = source.get("timeline") == "compact"
    if source.get("timeline") not in (None, "source", "compact"):
        raise ViewerInputError("unsupported retained source timeline")
    values = _strict_mappings(source.get("segments"), "source_data.segments")
    if not values or len(values) > maximum:
        raise ViewerLimitError("retained source segments must be nonempty and within the record limit")
    grouped: dict[int, list[tuple[int, int]]] = {}
    for value in values:
        generation, start, end = (value.get(key) for key in ("generation", "start_tick", "end_tick_exclusive"))
        if any(type(item) is not int or item < 0 for item in (generation, start, end)):
            raise ViewerInputError("retained source segment must have nonnegative generation and increasing ticks")
        generation, start, end = cast(int, generation), cast(int, start), cast(int, end)
        if end <= start:
            raise ViewerInputError("retained source segment must have nonnegative generation and increasing ticks")
        for key in ("start_sim_time_s", "end_sim_time_s_exclusive"):
            if key in value and (not _finite(value[key]) or cast(float, value[key]) < 0):
                raise ViewerInputError("retained source segment timestamps must be finite and nonnegative")
        grouped.setdefault(generation, []).append((start, end))
    result: dict[int, tuple[tuple[int, int], ...]] = {}
    for generation, intervals in grouped.items():
        merged: list[tuple[int, int]] = []
        for start, end in sorted(intervals):
            if merged and start < merged[-1][1]:
                raise ViewerInputError("retained source segments overlap")
            if merged and start == merged[-1][1] and not compact:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        result[generation] = tuple(merged)
    return result


def _projection_contract(
    manifest: Mapping[str, object], *, recorded_axes_only: bool = False,
) -> _ProjectionContract:
    raw_targets = manifest.get("control_targets")
    targets = _strict_mappings(raw_targets, "FSR manifest control_targets")
    physical: dict[tuple[str, str], dict[str, object]] = {}
    declared: dict[tuple[str, str, str], tuple[tuple[str, str], ...]] = {}
    resource_axes: dict[tuple[str, str], frozenset[str]] = {}
    entity_orders: dict[str, list[tuple[str, ...]]] = {}

    for target_index, target in enumerate(targets):
        entity = _nonempty_string(target.get("entity_id"), f"control_targets[{target_index}].entity_id")
        group = _nonempty_string(target.get("resource_group"), f"control_targets[{target_index}].resource_group")
        spaces = _strict_mappings(target.get("command_spaces"), f"control_targets[{target_index}].command_spaces")
        position_declarations: list[tuple[tuple[str, str], ...]] = []
        for space_index, command_space in enumerate(spaces):
            space_id = command_space.get("command_space_id")
            if space_id not in _JOINT_POSITION_SPACES:
                continue
            raw_axes = _strict_mappings(
                command_space.get("axes"),
                f"control_targets[{target_index}].command_spaces[{space_index}].axes",
            )
            parsed: list[tuple[str, str]] = []
            declared_names: set[str] = set()
            for axis_index, raw_axis in enumerate(raw_axes):
                label = f"control_targets[{target_index}].command_spaces[{space_index}].axes[{axis_index}]"
                name = _nonempty_string(raw_axis.get("name"), f"{label}.name")
                units = raw_axis.get("units")
                if not _plain_sequence(units) or len(cast(Sequence[object], units)) != 1:
                    raise ViewerInputError(f"{label}.units must declare exactly one training unit")
                unit = _nonempty_string(cast(Sequence[object], units)[0], f"{label}.units[0]")
                if name in declared_names:
                    raise ViewerInputError(f"{label} duplicates physical joint axis {name!r}")
                declared_names.add(name)
                parsed.append((name, unit))
                identity = (entity, name)
                existing = physical.get(identity)
                if existing is None:
                    physical[identity] = {"unit": unit, "groups": {group}}
                else:
                    if existing["unit"] != unit:
                        raise ViewerInputError(
                            f"physical joint {entity}/{name} has conflicting declared units "
                            f"{existing['unit']!r} and {unit!r}"
                        )
                    cast(set[str], existing["groups"]).add(group)
            if not parsed:
                raise ViewerInputError(f"position command space {entity}/{group}/{space_id} has no axes")
            declaration = tuple(parsed)
            declaration_key = (entity, group, space_id)
            if declaration_key in declared:
                raise ViewerInputError(f"position command space is declared twice: {entity}/{group}/{space_id}")
            declared[declaration_key] = declaration
            position_declarations.append(declaration)
        if not position_declarations:
            continue
        canonical_axes = position_declarations[0]
        if any(item != canonical_axes for item in position_declarations[1:]):
            raise ViewerInputError(f"joint.position@1 and joint.trajectory_point@1 disagree for {entity}/{group}")
        names = tuple(name for name, _ in canonical_axes)
        resource_axes[(entity, group)] = frozenset(names)
        entity_orders.setdefault(entity, []).append(names)

    if not physical:
        raise ViewerInputError("training projection requires joint.position@1 or joint.trajectory_point@1")

    observation_descriptors = _strict_mappings(manifest.get("observations"), "FSR manifest observations")
    descriptor_by_entity: dict[str, list[Mapping[str, object]]] = {}
    for index, descriptor in enumerate(observation_descriptors):
        observation_key = descriptor.get("key")
        if observation_key != "robot.joint_position" and not (
            isinstance(observation_key, str) and observation_key.startswith("robot.joint_position.")
        ):
            continue
        entity = _nonempty_string(descriptor.get("entity_id"), f"observations[{index}].entity_id")
        descriptor_by_entity.setdefault(entity, []).append(descriptor)

    training_axes: list[TrainingAxis] = []
    observation_lists: dict[str, list[_ObservationBinding]] = {}
    physical_index: dict[tuple[str, str], int] = {}
    entities = tuple(dict.fromkeys(entity for entity, _ in physical))
    for entity in entities:
        physical_names = {name for candidate, name in physical if candidate == entity}
        descriptors = descriptor_by_entity.get(entity, [])
        if recorded_axes_only and not descriptors:
            continue
        aggregate = [item for item in descriptors if item.get("key") == "robot.joint_position"]
        per_axis = [item for item in descriptors if item.get("key") != "robot.joint_position"]
        if bool(aggregate) == bool(per_axis):
            raise ViewerInputError(
                f"entity {entity!r} must declare exactly one aggregate or one complete per-axis "
                "joint-position observation layout"
            )
        ordered: list[tuple[str, int | None]] = []
        descriptor_by_name: dict[str, Mapping[str, object]] = {}
        if aggregate:
            if len(aggregate) != 1:
                raise ViewerInputError(f"entity {entity!r} declares duplicate aggregate joint positions")
            descriptor = aggregate[0]
            _validate_position_descriptor(
                descriptor,
                f"{entity} aggregate joint position",
                expected_schema="robot.joint-position@1",
            )
            unit = _descriptor_unit(descriptor, f"{entity} aggregate joint position")
            shape = _descriptor_shape(descriptor, f"{entity} aggregate joint position")
            if shape != (len(physical_names),):
                raise ViewerInputError(
                    f"entity {entity!r} aggregate joint-position shape {shape!r} does not cover "
                    f"{len(physical_names)} unique physical joints"
                )
            if any(physical[(entity, name)]["unit"] != unit for name in physical_names):
                raise ViewerInputError(f"entity {entity!r} aggregate unit {unit!r} does not match every declared axis")
            ordered_names = _aggregate_axis_order(entity, physical_names, entity_orders[entity])
            ordered = [(name, None) for name in ordered_names]
        else:
            by_index: dict[int, tuple[str, Mapping[str, object]]] = {}
            observed_names: set[str] = set()
            for descriptor in per_axis:
                observation_key = _nonempty_string(descriptor.get("key"), f"{entity} per-axis observation key")
                _validate_position_descriptor(
                    descriptor,
                    f"observation {observation_key!r}",
                    expected_schema="robot.joint-position-axis@1",
                )
                provenance = _mapping(descriptor.get("provenance"), f"observation {observation_key!r} provenance")
                joint_name = _nonempty_string(
                    provenance.get("joint_name"), f"observation {observation_key!r} joint_name"
                )
                joint_index = provenance.get("joint_index")
                if type(joint_index) is not int or joint_index < 0:
                    raise ViewerInputError(f"observation {observation_key!r} joint_index must be a nonnegative integer")
                unit = _descriptor_unit(descriptor, f"observation {observation_key!r}")
                provenance_unit = _nonempty_string(
                    provenance.get("joint_position_unit"),
                    f"observation {observation_key!r} joint_position_unit",
                )
                if observation_key != f"robot.joint_position.{joint_name}":
                    raise ViewerInputError(f"observation {observation_key!r} disagrees with provenance joint_name")
                if _descriptor_shape(descriptor, f"observation {observation_key!r}") != (1,):
                    raise ViewerInputError(f"observation {observation_key!r} must have shape [1]")
                if unit != provenance_unit or physical.get((entity, joint_name), {}).get("unit") != unit:
                    raise ViewerInputError(f"observation {observation_key!r} has conflicting physical units")
                if joint_name in observed_names or joint_index in by_index:
                    raise ViewerInputError(f"entity {entity!r} has ambiguous per-axis observation provenance")
                observed_names.add(joint_name)
                by_index[joint_index] = (joint_name, descriptor)
                descriptor_by_name[joint_name] = descriptor
            if not recorded_axes_only and (
                observed_names != physical_names or set(by_index) != set(range(len(physical_names)))
            ):
                raise ViewerInputError(
                    f"entity {entity!r} per-axis observations must cover every physical joint "
                    "with contiguous joint_index provenance"
                )
            ordered = [(by_index[index][0], index) for index in sorted(by_index)]

        entity_start = len(training_axes)
        for name, joint_index in ordered:
            metadata = physical[(entity, name)]
            groups = tuple(sorted(cast(set[str], metadata["groups"])))
            primary = groups[0]
            physical_index[(entity, name)] = len(training_axes)
            training_axes.append(
                TrainingAxis(
                    full_name=f"{entity}/{primary}/{name}",
                    entity_id=entity,
                    resource_group=primary,
                    axis_name=name,
                    unit=cast(str, metadata["unit"]),
                    joint_index=joint_index,
                    resource_groups=groups,
                )
            )
        if aggregate:
            descriptor = aggregate[0]
            observation_key = _nonempty_string(descriptor.get("key"), "aggregate observation key")
            observation_lists.setdefault(observation_key, []).append(
                _ObservationBinding(
                    key=observation_key,
                    entity_id=entity,
                    indices=tuple(range(entity_start, len(training_axes))),
                    unit=_descriptor_unit(descriptor, f"observation {observation_key!r}"),
                    shape=_descriptor_shape(descriptor, f"observation {observation_key!r}"),
                )
            )
        else:
            for name, _ in ordered:
                descriptor = descriptor_by_name[name]
                observation_key = _nonempty_string(descriptor.get("key"), "per-axis observation key")
                observation_lists.setdefault(observation_key, []).append(
                    _ObservationBinding(
                        key=observation_key,
                        entity_id=entity,
                        indices=(physical_index[(entity, name)],),
                        unit=_descriptor_unit(descriptor, f"observation {observation_key!r}"),
                        shape=(1,),
                    )
                )

    unknown_entities = set(descriptor_by_entity) - set(entities)
    if unknown_entities:
        raise ViewerInputError(
            "joint-position observations have no position-control declaration for entities: "
            + ", ".join(sorted(unknown_entities))
        )

    command_indices: dict[tuple[str, str, str, str], int] = {}
    command_units: dict[tuple[str, str, str, str], str] = {}
    for (entity, group, space), declaration in declared.items():
        for name, unit in declaration:
            if (entity, name) not in physical_index:
                continue
            command_key = (entity, group, space, name)
            command_indices[command_key] = physical_index[(entity, name)]
            command_units[command_key] = unit
    entity_axis_names = {
        entity: frozenset(name for candidate, name in physical_index if candidate == entity) for entity in entities
    }
    return _ProjectionContract(
        axes=tuple(training_axes),
        observations={key: tuple(values) for key, values in observation_lists.items()},
        command_indices=command_indices,
        command_units=command_units,
        resource_axes=resource_axes,
        entity_axis_names=entity_axis_names,
    )


def _aggregate_axis_order(
    entity: str,
    physical_names: set[str],
    group_orders: Sequence[tuple[str, ...]],
) -> tuple[str, ...]:
    """Resolve aggregate vector order only when its coverage is unambiguous."""

    complete = [order for order in group_orders if len(order) == len(physical_names) and set(order) == physical_names]
    if complete:
        first = complete[0]
        if any(order != first for order in complete[1:]):
            raise ViewerInputError(
                f"entity {entity!r} has conflicting full-coverage joint orders in overlapping groups"
            )
        return first

    ordered: list[str] = []
    seen: set[str] = set()
    for group_order in group_orders:
        overlap = seen.intersection(group_order)
        if overlap:
            raise ViewerInputError(
                f"entity {entity!r} aggregate joint order is ambiguous because partial groups overlap: "
                + ", ".join(sorted(overlap))
            )
        ordered.extend(group_order)
        seen.update(group_order)
    if seen != physical_names or len(ordered) != len(physical_names):
        raise ViewerInputError(f"entity {entity!r} aggregate joint order does not cover every physical joint")
    return tuple(ordered)


def _descriptor_unit(descriptor: Mapping[str, object], label: str) -> str:
    return _nonempty_string(descriptor.get("unit"), f"{label} unit")


def _descriptor_shape(descriptor: Mapping[str, object], label: str) -> tuple[int, ...]:
    raw = descriptor.get("shape")
    if not _plain_sequence(raw):
        raise ViewerInputError(f"{label} shape must be an integer array")
    values = cast(Sequence[object], raw)
    if not values or any(type(item) is not int or item < 1 for item in values):
        raise ViewerInputError(f"{label} shape must contain positive integers")
    return tuple(cast(Sequence[int], values))


def _validate_position_descriptor(
    descriptor: Mapping[str, object],
    label: str,
    *,
    expected_schema: str,
) -> None:
    if descriptor.get("schema") != expected_schema:
        raise ViewerInputError(f"{label} must use schema {expected_schema!r}")
    if descriptor.get("dtype") not in {"float32", "float64"}:
        raise ViewerInputError(f"{label} must use float32 or float64 values")


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ViewerInputError(f"{label} must be a nonempty string")
    return value


def _strict_mappings(value: object, label: str) -> tuple[Mapping[str, object], ...]:
    if not _plain_sequence(value):
        raise ViewerInputError(f"{label} must be an array")
    items = cast(Sequence[object], value)
    if any(not isinstance(item, Mapping) for item in items):
        raise ViewerInputError(f"{label} entries must be mappings")
    return tuple(cast(Mapping[str, object], item) for item in items)


def _normalize_camera_names(camera_names: Sequence[str] | None) -> tuple[str, ...] | None:
    if camera_names is None:
        return None
    if not _plain_sequence(camera_names):
        raise TypeError("camera_names must be a sequence of non-empty strings or None")
    if any(not isinstance(name, str) or not name for name in camera_names):
        raise ValueError("camera_names must contain only non-empty strings")
    normalized = tuple(dict.fromkeys(camera_names))
    return normalized or None


def _camera_descriptors(
    document: FSRDocument,
    *,
    camera_names: tuple[str, ...] | None,
    cancelled: CancelCallback | None,
) -> tuple[CameraDescriptor, ...]:
    result: list[CameraDescriptor] = []
    if camera_names is not None:
        for camera_name in camera_names:
            _check_cancelled(cancelled)
            try:
                stream_id = document.camera_rgb_stream_id(camera_name)
            except KeyError as error:
                raise ViewerInputError(f"unknown training camera: {camera_name}") from error
            stream = document.stream(stream_id)
            shape = stream.attributes.get("shape")
            if (
                not isinstance(shape, Sequence)
                or isinstance(shape, (str, bytes, bytearray))
                or len(shape) != 3
                or any(type(value) is not int for value in shape)
            ):
                raise ViewerInputError(f"training camera {camera_name!r} has no valid RGB shape")
            result.append(
                CameraDescriptor(
                    camera_name=camera_name,
                    stream_id=stream.stream_id,
                    width=cast(int, shape[1]),
                    height=cast(int, shape[0]),
                    color_space=str(stream.attributes.get("color_space", "srgb")),
                )
            )
        return tuple(sorted(result, key=lambda item: (item.camera_name, item.stream_id)))

    _check_cancelled(cancelled)
    summaries = document.camera_summaries()
    _check_cancelled(cancelled)
    for summary in summaries:
        _check_cancelled(cancelled)
        camera = summary.get("camera")
        roles = summary.get("roles")
        shape = summary.get("shape")
        if (
            not isinstance(camera, str)
            or not isinstance(roles, Mapping)
            or not isinstance(roles.get("rgb"), str)
            or not isinstance(shape, Sequence)
            or len(shape) != 3
            or any(type(value) is not int for value in shape)
        ):
            continue
        stream = document.stream(cast(str, roles["rgb"]))
        result.append(
            CameraDescriptor(
                camera_name=camera,
                stream_id=stream.stream_id,
                width=cast(int, shape[1]),
                height=cast(int, shape[0]),
                color_space=str(stream.attributes.get("color_space", "srgb")),
            )
        )
    return tuple(sorted(result, key=lambda item: (item.camera_name, item.stream_id)))


def _joint_position_stream(document: FSRDocument, contract: _ProjectionContract) -> str:
    if not contract.observations:
        raise ViewerInputError("training projection requires manifest-declared joint-position observations")
    try:
        document.stream("observations.numeric")
    except KeyError as error:
        raise ViewerInputError("joint-position anchor stream observations.numeric is absent") from error
    return "observations.numeric"


def _joint_position_anchor_refs(
    document: FSRDocument,
    stream_id: str,
    contract: _ProjectionContract,
    limit: int,
    *,
    query: RangeQuery,
    cancelled: CancelCallback | None,
) -> tuple[RecordRef, ...]:
    """Build one post-physics anchor per joint-position tick.

    Mixed-unit articulations record one channel per axis.  Those records share a
    physical tick and must form one state vector, rather than several artificial
    training steps.
    """

    _check_cancelled(cancelled)
    page = document.record_ref_page(stream_id, query=query, limit=limit)
    _check_cancelled(cancelled)
    if page.has_more:
        raise ViewerLimitError(f"joint-position fallback clock exceeds the bounded decode limit of {limit} records")
    source_refs = page.items
    by_clock: dict[tuple[int, int], RecordRef] = {}
    if not source_refs:
        return ()
    for record in document.iter_decoded_range(stream_id, query=query, limit=len(source_refs)):
        _check_cancelled(cancelled)
        if not _has_training_observation(record.decoded, contract.observations):
            continue
        clock = (record.ref.generation, record.ref.tick)
        existing = by_clock.get(clock)
        if existing is None or record.ref.record_sequence > existing.record_sequence:
            by_clock[clock] = record.ref
    return tuple(sorted(by_clock.values(), key=lambda item: (item.generation, item.tick, item.record_sequence)))


def _anchor_refs(
    document: FSRDocument,
    joint_position_stream: str,
    contract: _ProjectionContract,
    *,
    query: RangeQuery,
    limit: int,
    cancelled: CancelCallback | None,
) -> tuple[RecordRef, ...]:
    return _joint_position_anchor_refs(
        document,
        joint_position_stream,
        contract,
        limit,
        query=query,
        cancelled=cancelled,
    )


def _camera_refs_by_generation(
    document: FSRDocument,
    cameras: tuple[CameraDescriptor, ...],
    generations: tuple[int, ...],
    limit: int,
    *,
    cancelled: CancelCallback | None,
) -> dict[str, dict[int, tuple[RecordRef, ...]]]:
    remaining = limit
    result: dict[str, dict[int, tuple[RecordRef, ...]]] = {}
    for camera in cameras:
        _check_cancelled(cancelled)
        grouped: dict[int, tuple[RecordRef, ...]] = {}
        for generation in generations:
            _check_cancelled(cancelled)
            page = document.record_ref_page(
                camera.stream_id,
                query=RangeQuery(generation=generation),
                limit=max(1, remaining),
            )
            _check_cancelled(cancelled)
            if page.has_more or (remaining == 0 and page.items):
                raise ViewerLimitError(f"training camera references exceed the bounded total limit of {limit}")
            refs = page.items if remaining else ()
            remaining -= len(refs)
            grouped[generation] = refs
        result[camera.stream_id] = grouped
    return result


def _group_refs(
    refs: Sequence[RecordRef],
    generations: Sequence[int],
    *,
    cancelled: CancelCallback | None,
) -> dict[int, tuple[RecordRef, ...]]:
    accepted = frozenset(generations)
    grouped: dict[int, list[RecordRef]] = {}
    for ref in refs:
        _check_cancelled(cancelled)
        if ref.generation in accepted:
            grouped.setdefault(ref.generation, []).append(ref)
    return {generation: tuple(values) for generation, values in grouped.items()}


def _apply_observation(
    decoded: object,
    state: list[float | None],
    bindings: Mapping[str, tuple[_ObservationBinding, ...]],
) -> None:
    if not isinstance(decoded, Mapping) or decoded.get("barrier") is True:
        return
    raw_values = decoded.get("values")
    values = raw_values if isinstance(raw_values, Mapping) else _pairs_mapping(raw_values)
    for channel, raw_envelope in values.items():
        if not isinstance(channel, str) or channel not in bindings:
            continue
        if not isinstance(raw_envelope, Mapping):
            raise ViewerInputError(f"joint-position observation {channel!r} is not an envelope")
        entity = raw_envelope.get("entity_id")
        if isinstance(entity, Mapping):
            entity = entity.get("value")
        candidates = bindings[channel]
        binding = next((item for item in candidates if item.entity_id == entity), None)
        if binding is None:
            raise ViewerInputError(
                f"joint-position observation {channel!r} entity does not match its manifest descriptor"
            )
        record_unit = raw_envelope.get("unit")
        if record_unit is not None and record_unit != binding.unit:
            raise ViewerInputError(
                f"joint-position observation {channel!r} unit {record_unit!r} does not match {binding.unit!r}"
            )
        record_shape = raw_envelope.get("shape")
        if record_shape is not None and _runtime_shape(record_shape) != binding.shape:
            raise ViewerInputError(
                f"joint-position observation {channel!r} shape does not match its manifest descriptor"
            )
        numbers = _numeric_tuple(raw_envelope.get("value"))
        if len(numbers) != len(binding.indices):
            raise ViewerInputError(f"joint-position observation {channel!r} payload does not cover its declared axes")
        for target_index, value in zip(binding.indices, numbers, strict=True):
            state[target_index] = value


def _has_training_observation(
    decoded: object,
    bindings: Mapping[str, tuple[_ObservationBinding, ...]],
) -> bool:
    if not isinstance(decoded, Mapping) or decoded.get("barrier") is True:
        return False
    raw_values = decoded.get("values")
    values = raw_values if isinstance(raw_values, Mapping) else _pairs_mapping(raw_values)
    return any(isinstance(channel, str) and channel in bindings for channel in values)


def _runtime_shape(value: object) -> tuple[int, ...] | None:
    if not _plain_sequence(value):
        return None
    items = cast(Sequence[object], value)
    if any(type(item) is not int or item < 0 for item in items):
        return None
    return tuple(cast(Sequence[int], items))


def _apply_control(
    decoded: object,
    held_action: list[float | None],
    action_valid: list[bool],
    contract: _ProjectionContract,
) -> None:
    if not isinstance(decoded, Mapping):
        raise ViewerInputError("applied control record must be a mapping")
    commands = decoded.get("commands")
    if not isinstance(commands, Sequence) or isinstance(commands, (str, bytes, bytearray)):
        raise ViewerInputError("applied control record commands must be an array")
    assignments: dict[int, float] = {}
    for command in commands:
        if not isinstance(command, Mapping):
            raise ViewerInputError("applied control command must be a mapping")
        resource = command.get("resource")
        axes = command.get("axes")
        values = command.get("values")
        units = command.get("units")
        space = command.get("command_space")
        dtype = command.get("dtype")
        if not isinstance(resource, Mapping):
            raise ViewerInputError("applied control command resource must be a mapping")
        entity = resource.get("entity_id")
        group = resource.get("group")
        if not isinstance(entity, str) or not isinstance(group, str):
            raise ViewerInputError("applied control resource entity_id/group must be strings")
        resource_key = (entity, group)
        known_resource = resource_key in contract.resource_axes
        if not _plain_sequence(axes):
            if known_resource:
                raise ViewerInputError(f"applied control for {entity}/{group} has invalid axes")
            continue
        axis_values = cast(Sequence[object], axes)
        touches_entity_axis = any(
            isinstance(axis, str) and axis in contract.entity_axis_names.get(entity, ()) for axis in axis_values
        )
        if not known_resource and not touches_entity_axis:
            continue
        if not isinstance(space, str) or space not in _JOINT_POSITION_SPACES:
            raise ViewerInputError(
                f"applied control affecting training axes uses unsupported command space {space!r}; "
                "only joint.position@1 and joint.trajectory_point@1 are accepted"
            )
        if dtype not in {"float32", "float64"}:
            raise ViewerInputError(f"applied position control for {entity}/{group} must use float32 or float64 values")
        if not _plain_sequence(values) or not _plain_sequence(units):
            raise ViewerInputError(f"applied position control for {entity}/{group} lacks values or units")
        axis_values = cast(Sequence[object], axes)
        command_values = cast(Sequence[object], values)
        command_units = cast(Sequence[object], units)
        if not axis_values or len(axis_values) != len(command_values) or len(axis_values) != len(command_units):
            raise ViewerInputError(f"applied position control for {entity}/{group} has inconsistent vector lengths")
        if any(not isinstance(axis, str) for axis in axis_values):
            raise ViewerInputError(f"applied position control for {entity}/{group} has a non-string axis")
        if len(set(cast(Sequence[str], axis_values))) != len(axis_values):
            raise ViewerInputError(f"applied position control for {entity}/{group} duplicates an axis")
        for axis_name, raw_value, unit in zip(axis_values, command_values, command_units, strict=True):
            if not isinstance(axis_name, str) or not _finite(raw_value) or not isinstance(unit, str):
                raise ViewerInputError(f"applied position control for {entity}/{group} has invalid axis data")
            if (axis_name in contract.resource_axes.get(resource_key, ())
                    and axis_name not in contract.entity_axis_names.get(entity, ())):
                # Retained-source recordings may expose only selected observed
                # axes. Do not invent state/action for other declared joints.
                continue
            command_key = (entity, group, space, axis_name)
            index = contract.command_indices.get(command_key)
            expected_unit = contract.command_units.get(command_key)
            if index is None or expected_unit is None:
                raise ViewerInputError(
                    f"applied position control axis {entity}/{group}/{axis_name} is not manifest-declared"
                )
            if unit != expected_unit:
                raise ViewerInputError(
                    f"applied position control axis {entity}/{group}/{axis_name} unit {unit!r} "
                    f"does not match {expected_unit!r}"
                )
            value = float(cast(float, raw_value))
            previous = assignments.get(index)
            if previous is not None and previous != value:
                raise ViewerInputError(
                    f"one applied frame assigns conflicting values to overlapping physical axis "
                    f"{contract.axes[index].entity_id}/{contract.axes[index].axis_name}"
                )
            assignments[index] = value
    for index, value in assignments.items():
        held_action[index] = value
        action_valid[index] = True


def _camera_frame_ref(camera: CameraDescriptor, ref: RecordRef) -> CameraFrameRef:
    return CameraFrameRef(
        camera_name=camera.camera_name,
        stream_id=camera.stream_id,
        generation=ref.generation,
        tick=ref.tick,
        sim_time_s=ref.sim_time_s,
        record_sequence=ref.record_sequence,
    )


def _numeric_tuple(value: object) -> tuple[float, ...]:
    if _plain_sequence(value):
        items = cast(Sequence[object], value)
        numbers = tuple(float(cast(float, item)) for item in items if _finite(item))
        return numbers if len(numbers) == len(items) else ()
    if not isinstance(value, Mapping):
        return ()
    encoded = value.get("data")
    dtype = value.get("dtype")
    shape = value.get("shape")
    if not isinstance(encoded, str) or dtype not in {"float32", "float64"} or not _plain_sequence(shape):
        return ()
    dimensions = cast(Sequence[object], shape)
    if any(type(item) is not int or item < 0 for item in dimensions):
        return ()
    count = math.prod(cast(Sequence[int], dimensions))
    width, code = (4, "f") if dtype == "float32" else (8, "d")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != count * width:
            return ()
        return tuple(float(item) for item in struct.unpack(f"<{count}{code}", raw))
    except (ValueError, struct.error):
        return ()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ViewerInputError(f"{label} must be a mapping")
    return cast(Mapping[str, object], value)


def _pairs_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return {}
    try:
        return dict(cast(Sequence[tuple[str, object]], value))
    except (TypeError, ValueError):
        return {}


def _plain_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _finite(value: object) -> bool:
    return type(value) in {int, float} and math.isfinite(float(cast(float, value)))


def _check_cancelled(cancelled: CancelCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise ViewerExportError("training export was cancelled")


__all__ = ("EpisodeProjection", "project_training_episodes")
