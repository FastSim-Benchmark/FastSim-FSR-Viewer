"""Validated, indexed and lazily decoded view of one immutable FSR file."""

from __future__ import annotations

import base64
import concurrent.futures
import heapq
import json
import math
import os
import stat
import struct
import threading
import zlib
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import Any, BinaryIO, Concatenate, ParamSpec, Protocol, TypeVar, cast

from fastsim_recording_format import (
    DecodedRecord,
    FSRError,
    FSRGeometryTransformSnapshot,
    FSRReader,
    FSRRenderStateFrame,
    FSRTypedReader,
    GapRecord,
    NumericFrame,
    RecordRef,
    RGBFrame,
    StreamDefinition,
    classify_stream,
)

from .cache import PreparedFrameCache
from .errors import ViewerInputError, ViewerLimitError, ViewerStateError
from .model import RangeQuery, ViewerLimits
from .png import encode_rgb24_png
from .portable import to_json_value

_P = ParamSpec("_P")
_R = TypeVar("_R")
_Owner = TypeVar("_Owner", bound="_OperationOwner")
_MISSING = object()
_GEOMETRY_INDEX_ASSET_ID = "scene.geometry.index"
_GEOMETRY_INDEX_CODEC = "fastsim-scene-geometry-zlib-json-v1"
_GEOMETRY_CHUNK_CODEC = "fastsim-scene-geometry-zlib-v1"
_GEOMETRY_DECODE_LIMIT = 64 << 20
_GEOMETRY_JSON_NODE_LIMIT = 2_000_000
_GEOMETRY_EMPTY_MESSAGE = (
    "This FSR does not contain 3D geometry. Enable "
    "plugins.record.config.streams.geometry.enabled to record it."
)


@dataclass(frozen=True, slots=True)
class RecordRefPage:
    """One bounded index page with explicit overflow information."""

    items: tuple[RecordRef, ...]
    has_more: bool


class _OperationOwner(Protocol):
    def _operation(self) -> AbstractContextManager[None]: ...


def _typed_payload_error(error: FSRError) -> ViewerInputError:
    return ViewerInputError(f"FSR typed payload could not be decoded safely: {error}")


def _leased(method: Callable[Concatenate[_Owner, _P], _R]) -> Callable[Concatenate[_Owner, _P], _R]:
    @wraps(method)
    def wrapped(self: _Owner, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            with self._operation():
                return method(self, *args, **kwargs)
        except FSRError as error:
            raise _typed_payload_error(error) from error

    return wrapped


def _leased_iterator(
    method: Callable[Concatenate[_Owner, _P], Iterator[_R]],
) -> Callable[Concatenate[_Owner, _P], Iterator[_R]]:
    @wraps(method)
    def wrapped(self: _Owner, /, *args: _P.args, **kwargs: _P.kwargs) -> Iterator[_R]:
        try:
            with self._operation():
                yield from method(self, *args, **kwargs)
        except FSRError as error:
            raise _typed_payload_error(error) from error

    return wrapped


class FSRDocument:
    """Own one pinned input and one profile-validated public FSR index.

    The format reader is created eagerly because no data is exposed before the
    selected FSR profile validates. The typed format facade borrows that exact
    reader, so payload decoding cannot build a second index or observe a replaced
    pathname. Structural recordings validate their container and index without
    claiming payload tamper evidence; their whole-file SHA-256 remains an explicit,
    lazy operation.
    """

    def __init__(
        self,
        path: Path,
        index_port: BinaryIO,
        reader: FSRReader,
        *,
        limits: ViewerLimits,
        input_identity: tuple[int, int],
    ) -> None:
        self._path = path
        self._index_port = index_port
        self._reader = reader
        self._limits = limits
        self._input_identity = input_identity
        self._streams = reader.streams
        self._assets = reader.assets
        self._geometry_index_cache: dict[str, Any] | None = None
        self._typed_reader: FSRTypedReader | None = None
        self._frame_cache: PreparedFrameCache | None = None
        self._preview_cache: OrderedDict[tuple[int, int, int], tuple[bytes, dict[str, Any]]] = OrderedDict()
        self._preview_cache_bytes = 0
        self._clock_domain_cache: dict[str, Any] | None = None
        self._io_lock = threading.RLock()
        self._index_lock = self._io_lock
        self._typed_lock = self._io_lock
        self._state = threading.Condition()
        self._local = threading.local()
        self._active_operations = 0
        self._closing = False
        self._closed = False

    @classmethod
    def open(cls, path: str | os.PathLike[str], *, limits: ViewerLimits | None = None,
             validation: str = "full") -> FSRDocument:
        effective = limits or ViewerLimits()
        candidate = Path(path)
        index_port: BinaryIO | None = None
        try:
            index_port, index_stat = _open_regular(candidate, max_bytes=effective.max_file_bytes)
            reader = (FSRReader(index_port, limits=effective.fsr_limits()) if validation == "full"
                      else FSRReader(index_port, limits=effective.fsr_limits(), validation=validation))
            return cls(
                candidate,
                index_port,
                reader,
                limits=effective,
                input_identity=(index_stat.st_dev, index_stat.st_ino),
            )
        except ViewerInputError:
            if index_port is not None:
                index_port.close()
            raise
        except FSRError as error:
            if index_port is not None:
                index_port.close()
            raise ViewerInputError(
                "FSR failed format, structure, or selected digest-profile validation"
            ) from error
        except BaseException:
            if index_port is not None:
                index_port.close()
            raise

    @property
    def name(self) -> str:
        return self._path.name

    @property
    def limits(self) -> ViewerLimits:
        return self._limits

    @property
    def input_identity(self) -> tuple[int, int]:
        """Stable device/inode identity used only to protect export destinations."""

        return self._input_identity

    @property
    def file_sha256(self) -> str:
        """Lazily compute and cache the digest of the exact pinned FSR bytes."""

        with self._index_lock:
            return self._reader.file_sha256

    @property
    def source_size_bytes(self) -> int:
        """Size of the pinned validated FSR input."""

        with self._index_lock:
            return self._reader.file_size

    @property
    def closed(self) -> bool:
        with self._state:
            return self._closed

    @_leased
    def manifest(self) -> dict[str, Any]:
        """Return the validated recording manifest without scanning stream indexes."""

        self._require_open()
        with self._index_lock:
            value = to_json_value(self._reader.manifest)
        if not isinstance(value, dict):
            raise ViewerInputError("FSR manifest is not a JSON object")
        return value

    @_leased
    def geometry_summary(self) -> dict[str, Any]:
        """Describe whether this FSR contains the optional scene-geometry asset set."""

        self._require_open()
        ref = self._assets.get(_GEOMETRY_INDEX_ASSET_ID)
        if ref is None:
            return {
                "available": False,
                "configuration_path": "plugins.record.config.streams.geometry.enabled",
                "message": _GEOMETRY_EMPTY_MESSAGE,
                "schema": "fastsim-fsr-viewer-geometry-summary/1",
            }
        index = self._geometry_index()
        entries = index.get("entries")
        return {
            "available": True,
            "configuration_path": "plugins.record.config.streams.geometry.enabled",
            "entry_count": len(entries) if isinstance(entries, list) else 0,
            "message": None,
            "purpose": index.get("selected_purpose"),
            "schema": "fastsim-fsr-viewer-geometry-summary/1",
        }

    @_leased
    def geometry_index(self) -> dict[str, Any]:
        """Return the decoded portable scene-geometry index without mesh bytes."""

        self._require_open()
        if _GEOMETRY_INDEX_ASSET_ID not in self._assets:
            raise KeyError(_GEOMETRY_INDEX_ASSET_ID)
        # One geometry entry contains several nested poses, resource descriptors,
        # chunk references and semantic fields.  A realistic scanned environment
        # can therefore exceed the generic 100k-node response budget while staying
        # well inside the separately bounded 64 MiB geometry-index payload.
        return cast(
            dict[str, Any],
            to_json_value(self._geometry_index(), max_nodes=_GEOMETRY_JSON_NODE_LIMIT),
        )

    @_leased
    def geometry_asset(self, asset_id: str) -> tuple[bytes, dict[str, Any]]:
        """Return one bounded decompressed geometry-resource chunk."""

        self._require_open()
        if type(asset_id) is not str or not asset_id.startswith("scene.geometry.resource."):
            raise KeyError(asset_id)
        ref = self._assets.get(asset_id)
        if ref is None or ref.payload_codec != _GEOMETRY_CHUNK_CODEC:
            raise KeyError(asset_id)
        with self._index_lock:
            metadata, payload = self._reader.read_asset(asset_id)
        raw = _bounded_zlib(payload, _GEOMETRY_DECODE_LIMIT, "scene geometry resource")
        attributes = metadata.get("attributes")
        if not isinstance(attributes, Mapping):
            raise ViewerInputError("scene geometry resource attributes are invalid")
        expected = attributes.get("raw_length")
        if type(expected) is not int or expected != len(raw):
            raise ViewerInputError("scene geometry resource decoded length differs from its index")
        return raw, to_json_value(attributes)

    @_leased
    def geometry_frame(self, *, generation: int, tick: int) -> dict[str, Any]:
        """Overlay the last actual geometry sample in this generation, retaining its clock."""

        self._require_open()
        if _GEOMETRY_INDEX_ASSET_ID not in self._assets:
            raise KeyError(_GEOMETRY_INDEX_ASSET_ID)
        if type(generation) is not int or generation < 0 or type(tick) is not int or tick < 0:
            raise ValueError("geometry frame generation and tick must be non-negative exact integers")
        index = self._geometry_index()
        transforms: dict[str, dict[str, Any]] = {}
        entries = index.get("entries")
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, Mapping) or type(entry.get("geometry_id")) is not str:
                    continue
                pose = entry.get("initial_world_pose")
                if isinstance(pose, Mapping):
                    transforms[entry["geometry_id"]] = {
                        "orientation_xyzw": to_json_value(pose.get("quat_xyzw")),
                        "position_m": to_json_value(pose.get("xyz_m")),
                    }
        snapshot = self._geometry_snapshot_at_or_before(generation, tick)
        if snapshot is not None:
            for item in snapshot.transforms:
                transforms[item.geometry_id] = {
                    "orientation_xyzw": list(item.orientation_xyzw),
                    "position_m": list(item.position_m),
                }
        return {
            "generation": generation if snapshot is None else snapshot.generation,
            "schema": "fastsim-fsr-viewer-geometry-frame/1",
            "sim_tick": tick if snapshot is None else snapshot.sim_tick,
            "sim_time_s": None if snapshot is None else snapshot.sim_time_s,
            "transform_revision": None if snapshot is None else snapshot.transform_revision,
            "transforms": [
                {"geometry_id": geometry_id, **pose}
                for geometry_id, pose in sorted(transforms.items())
            ],
            "world_frame_id": (
                index.get("initial_transform", {}).get("world_frame_id")
                if snapshot is None
                else snapshot.world_frame_id
            ),
        }

    def _geometry_snapshot_at_or_before(self, generation: int, tick: int) -> FSRGeometryTransformSnapshot | None:
        if "render.state" not in self._streams:
            return None
        # Reuse the validated immutable index; decode only a bounded backwards
        # window. Render-only callbacks must not erase the last geometry sample.
        with self._index_lock:
            refs = self._reader.records("render.state")
            index = _last_at_or_before(refs, generation, tick)
            inspected = 0
            while index >= 0:
                ref = refs[index]
                if ref.generation != generation:
                    break
                if inspected >= self._limits.max_decode_records:
                    raise ViewerLimitError("geometry snapshot search exceeded its bounded record window")
                decoded = self._decode_ref(ref).decoded
                inspected += 1
                if isinstance(decoded, FSRRenderStateFrame) and decoded.geometry_transforms is not None:
                    snapshot = decoded.geometry_transforms
                    source_data = self._reader.manifest.get("source_data")
                    if (isinstance(source_data, Mapping)
                            and source_data.get("schema") == "fastsim-replay-source-data/1"
                            and source_data.get("timeline") == "compact"
                            and source_data.get("payload_clock") == "source"):
                        # Native payload clocks are provenance in compact output;
                        # the validated record envelope is the playback clock.
                        if ref.sim_time_s is None:
                            raise ViewerInputError("compact geometry record has no output timestamp")
                        return replace(snapshot, generation=ref.generation, sim_tick=ref.tick,
                                       sim_time_s=ref.sim_time_s)
                    # An asynchronous service may sample after its callback's
                    # envelope tick. Respect the geometry's actual source clock.
                    if snapshot.generation == generation and snapshot.sim_tick <= tick:
                        return snapshot
                index -= 1
        return None

    def _geometry_index(self) -> dict[str, Any]:
        cached = self._geometry_index_cache
        if cached is not None:
            return cached
        ref = self._assets.get(_GEOMETRY_INDEX_ASSET_ID)
        if ref is None or ref.payload_codec != _GEOMETRY_INDEX_CODEC:
            raise ViewerInputError("FSR scene geometry index uses an unsupported codec")
        with self._index_lock:
            _, payload = self._reader.read_asset(_GEOMETRY_INDEX_ASSET_ID)
        raw = _bounded_zlib(payload, _GEOMETRY_DECODE_LIMIT, "scene geometry index")
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ViewerInputError("FSR scene geometry index is invalid JSON") from error
        if not isinstance(value, dict) or value.get("schema") != "fastsim-scene-geometry/1":
            raise ViewerInputError("FSR scene geometry index schema is incompatible")
        self._geometry_index_cache = value
        return value

    @_leased
    def inspect(self, *, gap_detail_limit: int = 100) -> dict[str, Any]:
        self._require_open()
        if (
            type(gap_detail_limit) is not int
            or gap_detail_limit < 0
            or gap_detail_limit > self._limits.max_page_records
        ):
            raise ViewerLimitError(f"gap_detail_limit must be in [0,{self._limits.max_page_records}]")
        with self._index_lock:
            footer = self._reader.footer
            refs = self._reader.records()
            gaps = self._reader.gaps()
            manifest = self._reader.manifest
            first = refs[0] if refs else None
            last = refs[-1] if refs else None
            generation_counts = Counter(ref.generation for ref in refs)
            generation_counts.update(ref.generation for ref in gaps)
            gap_stream_counts = Counter(ref.stream_id for ref in gaps)
            details = [self._gap_json(ref) for ref in gaps[:gap_detail_limit]]
        return {
            "schema": "fastsim-fsr-viewer-inspect/1",
            "file": {"name": self.name, "size_bytes": self._reader.file_size},
            "integrity": {
                "validated": getattr(self._reader, "validation_scope", "full") == "full",
                "validation_scope": getattr(self._reader, "validation_scope", "full"),
                "format": footer.format,
                "binary_version": list(footer.binary_version),
                "canonical_profile": footer.canonical_profile,
                "integrity_profile": footer.integrity_profile,
                "primary_integrity": footer.primary_integrity,
                "command_replayable": footer.command_replayable,
                "content_sha256": footer.content_sha256,
                "index_sha256": footer.index_sha256,
                "completion": to_json_value(footer.completion),
            },
            "counts": {
                "frames": footer.frame_count,
                "records": footer.data_record_count,
                "gaps": footer.gap_count,
                "streams": footer.stream_count,
                "schemas": footer.schema_count,
            },
            "timeline": {
                "first_record_sequence": None if first is None else first.record_sequence,
                "last_record_sequence": footer.last_record_sequence,
                "first_sim_time_s": None if first is None else first.sim_time_s,
                "last_sim_time_s": None if last is None else last.sim_time_s,
                "generations": [
                    {"generation": generation, "record_count": count}
                    for generation, count in sorted(generation_counts.items())
                ],
            },
            "manifest": to_json_value(manifest),
            "streams": self.stream_summaries(),
            "gaps": {
                "count": len(gaps),
                "by_stream": dict(sorted(gap_stream_counts.items())),
                "details": details,
                "details_truncated": len(gaps) > len(details),
            },
        }

    @_leased
    def stream_summaries(self) -> list[dict[str, Any]]:
        self._require_open()
        result: list[dict[str, Any]] = []
        with self._index_lock:
            for stream_id, stream in sorted(self._streams.items()):
                records = self._reader.records(stream_id)
                gaps = self._reader.gaps(stream_id)
                first = records[0] if records else None
                last = records[-1] if records else None
                result.append(
                    {
                        "stream_id": stream_id,
                        "kind": classify_stream(stream),
                        "required": stream.required,
                        "record_schema_id": stream.record_schema_id,
                        "media_type": stream.media_type,
                        "payload_codec": stream.payload_codec,
                        "attributes": to_json_value(stream.attributes),
                        "record_count": len(records),
                        "gap_count": len(gaps),
                        "payload_bytes": sum(ref.payload_length for ref in records),
                        "first": None if first is None else _clock_json(first),
                        "last": None if last is None else _clock_json(last),
                    }
                )
        return result

    @_leased
    def camera_summaries(self) -> list[dict[str, Any]]:
        self._require_open()
        grouped: dict[str, dict[str, StreamDefinition]] = {}
        for stream in self._streams.values():
            camera = stream.attributes.get("camera")
            if type(camera) is not str:
                continue
            role = _camera_role(stream)
            if role is not None:
                grouped.setdefault(camera, {})[role] = stream
        result: list[dict[str, Any]] = []
        with self._index_lock:
            for camera, roles in sorted(grouped.items()):
                rgb = roles.get("rgb")
                rgb_records = () if rgb is None else self._reader.records(rgb.stream_id)
                result.append(
                    {
                        "camera": camera,
                        "roles": {role: stream.stream_id for role, stream in sorted(roles.items())},
                        "frame_count": len(rgb_records),
                        "first": None if not rgb_records else _clock_json(rgb_records[0]),
                        "last": None if not rgb_records else _clock_json(rgb_records[-1]),
                        "shape": None if rgb is None else to_json_value(rgb.attributes.get("shape")),
                        "initial_calibration_digest": None if rgb is None else rgb.attributes.get("calibration_digest"),
                    }
                )
        return result

    @_leased
    def workspace_metadata(self) -> dict[str, Any]:
        """Return a bounded, SDK-free workbench model without decoding payloads.

        Entity names are deliberately inferred only from immutable manifest/stream
        labels.  The viewer never guesses simulator topology or imports a backend.
        """

        self._require_open()
        manifest = self._reader.manifest
        candidates: set[str] = set()
        entities = manifest.get("entities") if isinstance(manifest, Mapping) else None
        if isinstance(entities, Mapping):
            candidates.update(str(key) for key in entities if isinstance(key, str))
        observations = _manifest_mappings(manifest.get("observations") if isinstance(manifest, Mapping) else None)
        controls = _manifest_mappings(manifest.get("control_targets") if isinstance(manifest, Mapping) else None)
        for descriptor in observations:
            entity_id = descriptor.get("entity_id")
            if isinstance(entity_id, str):
                candidates.add(entity_id)
        for target in controls:
            entity_id = target.get("entity_id")
            if isinstance(entity_id, str):
                candidates.add(entity_id)
        for stream_id in self._streams:
            parts = stream_id.split(".")
            if len(parts) >= 2 and parts[0] in {"robots", "objects", "entities", "scenes"}:
                candidates.add(".".join(parts[:2]))
        hierarchy = [
            {"id": item, "label": _entity_label(item), "kind": item.split(".", 1)[0], "children": []}
            for item in sorted(candidates)[: self._limits.max_page_records]
        ]
        numeric = [
            {
                "stream_id": item.stream_id,
                "label": item.stream_id,
                "kind": classify_stream(item),
                "record_count": len(self._reader.records(item.stream_id)),
            }
            for item in sorted(self._streams.values(), key=lambda value: value.stream_id)
            if item.media_type != "image/rgb"
        ]
        semantic_series: list[dict[str, Any]] = []
        for descriptor in observations:
            entity_id, key = descriptor.get("entity_id"), descriptor.get("key")
            if not isinstance(entity_id, str) or not isinstance(key, str):
                continue
            shape = descriptor.get("shape")
            dimensions = shape[0] if isinstance(shape, Sequence) and len(shape) == 1 and type(shape[0]) is int else 1
            if not 1 <= dimensions <= 64:
                continue
            for component in range(dimensions):
                semantic_series.append(
                    {
                        "stream_id": "observations.numeric",
                        "field": f"observation:{key}:{component}",
                        "label": _observation_axis_label(key, component, controls),
                        "path": f"{entity_id}.{key}",
                        "entity_id": entity_id,
                        "unit": descriptor.get("unit"),
                        "kind": "observation",
                        "component": component,
                    }
                )
        return {
            "schema": "fastsim-fsr-viewer-workspace/1",
            "hierarchy": hierarchy,
            "series": (semantic_series or numeric)[: self._limits.max_page_records],
            "cameras": self.camera_summaries(),
        }

    @_leased
    def entity_state(self, entity_id: str, *, generation: int, tick: int, limit: int = 64) -> dict[str, Any]:
        """Return latest bounded record values whose stream label belongs to an entity."""

        if not entity_id or type(limit) is not int or not 1 <= limit <= self._limits.max_page_records:
            raise ViewerLimitError("entity state request is outside Viewer bounds")
        prefix = f"{entity_id}."
        matching = [stream_id for stream_id in self._streams if stream_id.startswith(prefix)]
        values: list[dict[str, Any]] = []
        for stream_id in matching[:limit]:
            with self._typed_lock:
                ref = self._reader.seek(
                    stream_id,
                    generation=generation,
                    tick=tick,
                    mode="at_or_before",
                )
            if ref is not None and ref.generation == generation:
                record = self._decode_ref(ref)
                values.append({"stream_id": stream_id, "record": self._offline_json(record, include_binary=False)})
        if len(values) < limit:
            values.extend(
                self._embedded_entity_state(entity_id, generation=generation, tick=tick, limit=limit - len(values))
            )
        return {
            "schema": "fastsim-fsr-viewer-entity-state/1",
            "entity_id": entity_id,
            "generation": generation,
            "tick": tick,
            "values": values,
            "truncated": len(matching) > len(values),
        }

    def _embedded_entity_state(self, entity_id: str, *, generation: int, tick: int, limit: int) -> list[dict[str, Any]]:
        """Read only the records at the selected clock from multiplexed observations.

        Observation channels intentionally share a physical stream, so prefix-based
        stream discovery cannot identify their owning entity.  Exact-tick scanning is
        bounded by the caller and avoids replaying the recording from its beginning.
        """

        results: list[dict[str, Any]] = []
        observation_streams = [stream_id for stream_id in self._streams if stream_id.startswith("observations.")]
        with self._typed_lock:
            typed_reader = self._ensure_typed_reader_locked()
            for stream_id in observation_streams:
                for record in typed_reader.iter_records(stream_id, start_generation=generation, start_tick=tick):
                    if record.ref.generation != generation or record.ref.tick > tick:
                        break
                    if record.ref.tick != tick:
                        continue
                    for item in _embedded_observation_items(record.decoded, entity_id):
                        results.append(item)
                        if len(results) >= limit:
                            return results
        return results

    @_leased
    def stream(self, stream_id: str) -> StreamDefinition:
        self._require_open()
        try:
            return self._streams[stream_id]
        except KeyError:
            raise KeyError(stream_id) from None

    @_leased
    def camera_rgb_stream_id(self, camera: str) -> str:
        return self._camera_stream(camera, "rgb").stream_id

    @_leased
    def record_refs(
        self,
        stream_id: str | None = None,
        *,
        query: RangeQuery | None = None,
        limit: int | None = None,
    ) -> tuple[RecordRef, ...]:
        """Return bounded immutable record references without decoding payloads.

        This is the public index boundary for offline projections. Callers never
        need access to the document's private format reader.
        """

        return self._record_ref_page(stream_id, query=query, limit=limit).items

    @_leased
    def record_ref_page(
        self,
        stream_id: str | None = None,
        *,
        query: RangeQuery | None = None,
        limit: int | None = None,
    ) -> RecordRefPage:
        """Return at most ``limit`` references and whether another match exists.

        Unlike inferring overflow from ``len(record_refs(...)) == limit``, the
        explicit ``has_more`` bit distinguishes an exact-cap result from a
        truncated result without decoding record payloads.
        """

        return self._record_ref_page(stream_id, query=query, limit=limit)

    def _record_ref_page(
        self,
        stream_id: str | None,
        *,
        query: RangeQuery | None,
        limit: int | None,
    ) -> RecordRefPage:
        self._require_open()
        cap = self._limits.max_export_records if limit is None else limit
        if type(cap) is not int or not 1 <= cap <= self._limits.max_export_records:
            raise ViewerLimitError(f"record-ref limit must be in [1,{self._limits.max_export_records}]")
        effective_query = query or RangeQuery()
        with self._index_lock:
            if stream_id is None:
                refs = self._reader.records()
            else:
                if stream_id not in self._streams:
                    raise KeyError(stream_id)
                refs = self._reader.records(stream_id)
            values = tuple(islice(self._iter_matching_refs(refs, effective_query), cap + 1))
        return RecordRefPage(items=values[:cap], has_more=len(values) > cap)

    @_leased
    def gap_refs(
        self,
        stream_id: str | None = None,
        *,
        query: RangeQuery | None = None,
        limit: int | None = None,
    ) -> tuple[RecordRef, ...]:
        """Return bounded gap references whose intervals intersect ``query``.

        Gaps do not carry simulation timestamps. A simulation-time query therefore
        includes every gap in the selected generation, which is the safe fail-closed
        interpretation for training-data export.
        """

        self._require_open()
        cap = self._limits.max_export_records if limit is None else limit
        if type(cap) is not int or not 1 <= cap <= self._limits.max_export_records:
            raise ViewerLimitError(f"gap-ref limit must be in [1,{self._limits.max_export_records}]")
        effective_query = query or RangeQuery()
        with self._index_lock:
            refs = self._reader.gaps(stream_id)
            result: list[RecordRef] = []
            for ref in refs:
                gap = self._reader.read_gap(ref)
                if _gap_intersects(gap, effective_query):
                    result.append(ref)
                    if len(result) >= cap:
                        break
            return tuple(result)

    @_leased
    def camera_rgb_frame(self, ref: RecordRef) -> RGBFrame:
        """Lazily decode one exact, document-owned RGB reference to RGB24."""

        self._require_open()
        if not isinstance(ref, RecordRef) or ref.kind != "record":
            raise TypeError("camera RGB reference must be a RecordRef for a data record")
        owned = self._find_ref(ref.stream_id, ref.record_sequence)
        if (
            owned is None
            or owned.kind != "record"
            or owned.generation != ref.generation
            or owned.tick != ref.tick
            or owned.sim_time_s != ref.sim_time_s
        ):
            raise KeyError((ref.stream_id, ref.record_sequence))
        stream = self._streams[owned.stream_id]
        if _camera_role(stream) != "rgb":
            raise ViewerInputError(f"stream {owned.stream_id!r} is not an RGB camera stream")
        record = self._decode_ref(owned)
        if not isinstance(record.decoded, RGBFrame):
            raise ViewerInputError(f"camera stream {owned.stream_id!r} did not decode to RGB24")
        return record.decoded

    @_leased
    def timeline(
        self,
        *,
        stream_ids: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        query: RangeQuery | None = None,
        limit: int = 500,
        include_gaps: bool = True,
    ) -> dict[str, Any]:
        self._require_open()
        if type(limit) is not int or limit < 1 or limit > self._limits.max_page_records:
            raise ViewerLimitError(f"limit must be in [1,{self._limits.max_page_records}]")
        effective_query = query or RangeQuery()
        selected = self._select_streams(stream_ids, kinds)
        with self._index_lock:
            entries = self._merge_refs(selected, effective_query, include_gaps=include_gaps, limit=limit + 1)
            has_more = len(entries) > limit
            entries = entries[:limit]
            values = [self._timeline_json(ref) for ref in entries]
        return {
            "schema": "fastsim-fsr-viewer-timeline/1",
            "items": values,
            "has_more": has_more,
            "next_after_record_sequence": None if not values or not has_more else values[-1]["record_sequence"],
        }

    @_leased
    def timeline_overview(
        self,
        *,
        stream_ids: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        query: RangeQuery | None = None,
        points_per_stream: int = 512,
        include_gaps: bool = True,
    ) -> dict[str, Any]:
        """Return a bounded, index-only overview that still spans long recordings.

        Sampling affects this visual overview only. Record reads and every export use
        the untouched FSR index and typed payloads.
        """

        self._require_open()
        if (
            type(points_per_stream) is not int
            or points_per_stream < 2
            or points_per_stream > self._limits.max_page_records
        ):
            raise ViewerLimitError(f"points_per_stream must be in [2,{self._limits.max_page_records}]")
        effective_query = query or RangeQuery()
        selected = self._select_streams(stream_ids, kinds)
        if not selected:
            return {
                "schema": "fastsim-fsr-viewer-timeline-overview/1",
                "items": [],
                "source_record_count": 0,
                "sampled": False,
                "domain": self._clock_domain(),
            }
        budget = max(2, min(points_per_stream, self._limits.max_timeline_points // len(selected)))
        sampled_refs: list[RecordRef] = []
        source_count = 0
        with self._index_lock:
            for stream_id in selected:
                refs = self._reader.records(stream_id)
                matching: Sequence[RecordRef]
                if effective_query == RangeQuery():
                    matching = refs
                else:
                    matching = tuple(self._iter_matching_refs(refs, effective_query))
                source_count += len(matching)
                sampled_refs.extend(_evenly_sample_refs(matching, budget))
            if include_gaps:
                selected_set = set(selected)
                gaps = tuple(
                    ref
                    for ref in self._iter_matching_refs(self._reader.gaps(), effective_query)
                    if ref.stream_id in selected_set
                )
                source_count += len(gaps)
                gap_budget = max(0, self._limits.max_timeline_points - len(sampled_refs))
                sampled_refs.extend(_evenly_sample_refs(gaps, gap_budget))
            sampled_refs.sort(key=lambda ref: ref.record_sequence)
            if len(sampled_refs) > self._limits.max_timeline_points:
                sampled_refs = _evenly_sample_refs(sampled_refs, self._limits.max_timeline_points)
            values = [self._timeline_json(ref) for ref in sampled_refs]
        return {
            "schema": "fastsim-fsr-viewer-timeline-overview/1",
            "items": values,
            "source_record_count": source_count,
            "sampled": source_count > len(values),
            "domain": self._clock_domain(),
        }

    def _clock_domain(self) -> dict[str, Any]:
        with self._index_lock:
            if self._clock_domain_cache is not None:
                return self._clock_domain_cache
            records = tuple(self._reader.records())
            gaps = tuple(self._reader.read_gap(ref) for ref in self._reader.gaps())
            generation_domains: dict[int, dict[str, int | float | None]] = {}
            min_sim_time: float | None = None
            max_sim_time: float | None = None

            def include_clock(
                generation: int,
                min_tick: int,
                max_tick: int,
                min_time: float | None,
                max_time: float | None,
            ) -> None:
                domain = generation_domains.setdefault(
                    generation,
                    {
                        "generation": generation,
                        "min_tick": min_tick,
                        "max_tick": max_tick,
                        "min_sim_time_s": min_time,
                        "max_sim_time_s": max_time,
                    },
                )
                domain["min_tick"] = min(cast(int, domain["min_tick"]), min_tick)
                domain["max_tick"] = max(cast(int, domain["max_tick"]), max_tick)
                if min_time is not None:
                    generation_min_time = domain["min_sim_time_s"]
                    domain["min_sim_time_s"] = (
                        min_time if generation_min_time is None else min(float(generation_min_time), min_time)
                    )
                if max_time is not None:
                    generation_max_time = domain["max_sim_time_s"]
                    domain["max_sim_time_s"] = (
                        max_time if generation_max_time is None else max(float(generation_max_time), max_time)
                    )

            for ref in records:
                include_clock(
                    ref.generation,
                    ref.tick,
                    ref.tick,
                    ref.sim_time_s,
                    ref.sim_time_s,
                )
                if ref.sim_time_s is not None:
                    min_sim_time = ref.sim_time_s if min_sim_time is None else min(min_sim_time, ref.sim_time_s)
                    max_sim_time = ref.sim_time_s if max_sim_time is None else max(max_sim_time, ref.sim_time_s)
            for gap in gaps:
                include_clock(
                    gap.generation,
                    gap.first_tick,
                    gap.last_tick,
                    None,
                    None,
                )
            offset = 0
            time_offset = 0.0
            generations: list[dict[str, int | float | None]] = []
            for generation in sorted(generation_domains):
                domain = generation_domains[generation]
                domain["offset"] = offset
                domain["time_offset_s"] = time_offset
                generations.append(domain)
                offset += cast(int, domain["max_tick"]) - cast(int, domain["min_tick"]) + 1
                if domain["min_sim_time_s"] is not None and domain["max_sim_time_s"] is not None:
                    time_offset += float(domain["max_sim_time_s"]) - float(domain["min_sim_time_s"])
            self._clock_domain_cache = {
                "first_record_sequence": min(
                    (
                        *(ref.record_sequence for ref in records),
                        *(gap.first_record_sequence for gap in gaps),
                    ),
                    default=None,
                ),
                "last_record_sequence": max(
                    (
                        *(ref.record_sequence for ref in records),
                        *(gap.last_record_sequence for gap in gaps),
                    ),
                    default=None,
                ),
                "min_sim_time_s": min_sim_time,
                "max_sim_time_s": max_sim_time,
                "frame_count": offset,
                "simulation_duration_s": time_offset,
                "generations": generations,
            }
            return self._clock_domain_cache

    @_leased
    def record(self, stream_id: str, record_sequence: int, *, include_binary: bool = False) -> dict[str, Any]:
        self._require_open()
        ref = self._find_ref(stream_id, record_sequence)
        if ref is None or ref.kind != "record":
            raise KeyError((stream_id, record_sequence))
        decoded = self._decode_ref(ref)
        return self._offline_json(decoded, include_binary=include_binary)

    @_leased
    def decoded_range(
        self,
        stream_id: str,
        *,
        query: RangeQuery | None = None,
        limit: int | None = None,
    ) -> list[DecodedRecord]:
        self._require_open()
        if stream_id not in self._streams:
            raise KeyError(stream_id)
        effective_query = query or RangeQuery()
        cap = self._limits.max_decode_records if limit is None else limit
        if type(cap) is not int or cap < 1 or cap > self._limits.max_decode_records:
            raise ViewerLimitError(f"decode limit must be in [1,{self._limits.max_decode_records}]")
        return list(self.iter_decoded_range(stream_id, query=effective_query, limit=cap))

    @_leased_iterator
    def iter_decoded_range(
        self,
        stream_id: str,
        *,
        query: RangeQuery | None = None,
        limit: int | None = None,
    ) -> Iterator[DecodedRecord]:
        """Yield decoded records one at a time while serializing access to one port."""

        self._require_open()
        if stream_id not in self._streams:
            raise KeyError(stream_id)
        effective_query = query or RangeQuery()
        cap = self._limits.max_export_records if limit is None else limit
        if type(cap) is not int or cap < 1 or cap > self._limits.max_export_records:
            raise ViewerLimitError(f"record limit must be in [1,{self._limits.max_export_records}]")
        emitted = 0
        with self._typed_lock:
            typed_reader = self._ensure_typed_reader_locked()
            for record in typed_reader.iter_records(
                stream_id,
                start_generation=effective_query.generation,
                start_tick=effective_query.start_tick,
                start_sim_time_s=effective_query.start_sim_time_s,
            ):
                if _past_query(record.ref, effective_query):
                    break
                if not effective_query.contains(
                    record.ref.generation,
                    record.ref.tick,
                    record.ref.sim_time_s,
                    record.ref.record_sequence,
                ):
                    continue
                yield record
                emitted += 1
                if emitted >= cap:
                    break

    @_leased
    def numeric_series(
        self,
        stream_id: str,
        *,
        field: str | None = None,
        query: RangeQuery | None = None,
        limit: int = 5_000,
        pixels: int | None = None,
    ) -> dict[str, Any]:
        records = self.decoded_range(stream_id, query=query, limit=limit)
        samples: list[dict[str, Any]] = []
        for record in records:
            value: object = record.decoded
            if field:
                if field.startswith("observation:") or field.startswith("control-applied:"):
                    value = _semantic_field(value, field)
                    if value is _MISSING:
                        continue
                else:
                    value = _extract_field(value, field)
            if isinstance(value, NumericFrame):
                value = value.values
            samples.append({**_clock_json(record.ref), "value": to_json_value(value)})
        if pixels is not None:
            if type(pixels) is not int or not 16 <= pixels <= self._limits.max_page_records:
                raise ViewerLimitError(f"series pixels must be in [16,{self._limits.max_page_records}]")
            samples = _decimate_samples(samples, pixels)
        return {
            "schema": "fastsim-fsr-viewer-series/1",
            "stream_id": stream_id,
            "field": field,
            "samples": samples,
            "truncated": len(records) == limit,
            "lod_pixels": pixels,
        }

    @_leased
    def joint_comparison(
        self,
        entity_id: str,
        axis: str,
        *,
        query: RangeQuery | None = None,
        limit: int = 5_000,
        pixels: int | None = None,
    ) -> dict[str, Any]:
        """Align actual joint position to the applied target with zero-order hold."""

        axis_index, unit = _joint_axis(self._reader.manifest, entity_id, axis)
        if axis_index is None or unit != "rad":
            raise ViewerInputError("joint comparison requires a declared radian control axis")
        measured = self.numeric_series(
            "observations.numeric",
            field=f"observation:robot.joint_position:{axis_index}",
            query=query,
            limit=limit,
            pixels=None,
        )["samples"]
        target = self.numeric_series(
            "control.applied",
            field=f"control-applied:{entity_id}:{axis}",
            query=query,
            limit=limit,
            pixels=None,
        )["samples"]
        target_index = 0
        current_target: float | None = None
        aligned: list[dict[str, Any]] = []
        for sample in measured:
            while target_index < len(target) and _sample_clock(target[target_index]) <= _sample_clock(sample):
                candidate = target[target_index].get("value")
                current_target = float(candidate) if _finite_number(candidate) else None
                target_index += 1
            actual = sample.get("value")
            if not _finite_number(actual):
                continue
            value = float(actual)
            aligned.append(
                {
                    **sample,
                    "measured": value,
                    "target": current_target,
                    "error": None if current_target is None else value - current_target,
                }
            )
        if pixels is not None:
            aligned = _decimate_comparison_samples(aligned, pixels)
        return {
            "schema": "fastsim-fsr-viewer-joint-comparison/1",
            "entity_id": entity_id,
            "axis": axis,
            "unit": unit,
            "alignment": "applied-target-zero-order-hold-at-measured-clock",
            "samples": aligned,
            "lod_pixels": pixels,
        }

    @_leased
    def current_values(
        self,
        stream_ids: Sequence[str],
        *,
        query: RangeQuery,
    ) -> dict[str, Any]:
        """Return one bounded latest numeric value per requested visible track."""

        if not stream_ids or len(stream_ids) > self._limits.max_page_records:
            raise ViewerLimitError("current-value stream count is outside Viewer bounds")
        values: dict[str, object] = {}
        for stream_id in dict.fromkeys(stream_ids):
            if stream_id not in self._streams:
                raise KeyError(stream_id)
            with self._index_lock:
                refs = self._reader.records(stream_id)
                # Each stream is ordered by sequence and generation-local clocks.
                # Find the inclusive range end without copying or decoding its history.
                low, high = 0, len(refs)
                while low < high:
                    middle = (low + high) // 2
                    if _past_query(refs[middle], query):
                        high = middle
                    else:
                        low = middle + 1
                ref = refs[low - 1] if low else None
            if ref is None or not query.contains(ref.generation, ref.tick, ref.sim_time_s, ref.record_sequence):
                values[stream_id] = None
                continue
            decoded: object = self._decode_ref(ref).decoded
            if isinstance(decoded, NumericFrame):
                decoded = decoded.values
            values[stream_id] = to_json_value(decoded)
        return {"schema": "fastsim-fsr-viewer-current-values/1", "values": values}

    @_leased
    def camera_frame(
        self,
        camera: str,
        *,
        generation: int,
        tick: int | None = None,
        sim_time_s: float | None = None,
        mode: str = "at_or_before",
        compression_level: int = 1,
        native_encoding: bool = False,
        max_width: int | None = None,
        jpeg_quality: int = 75,
    ) -> tuple[bytes, dict[str, Any]]:
        stream_id = self._camera_stream(camera, "rgb").stream_id
        with self._typed_lock:
            ref = self._reader.seek(
                stream_id, generation=generation, tick=tick, sim_time_s=sim_time_s, mode=cast(Any, mode)
            )
        if ref is None or ref.generation != generation:
            raise KeyError((camera, generation, tick, sim_time_s))
        if max_width is not None:
            if type(max_width) is not int or not 1 <= max_width <= 4096:
                raise ValueError("max_width must be an integer in [1,4096]")
            if type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 95:
                raise ValueError("jpeg_quality must be an integer in [1,95]")
            preview_key = (ref.record_sequence, max_width, jpeg_quality)
            with self._typed_lock:
                cached_preview = self._preview_cache.get(preview_key)
                if cached_preview is not None:
                    self._preview_cache.move_to_end(preview_key)
                    return cached_preview[0], dict(cached_preview[1])
        stream = self._streams[stream_id]
        if stream.payload_codec == "jpeg-rgb24-srgb" and max_width is not None:
            # Only indexed byte access needs the shared seek lock. JPEG header
            # checks, draft decode and resize run independently per request.
            with self._typed_lock:
                jpeg = self._reader.read_payload(ref)
            payload, width, height = _jpeg_preview_bytes(
                jpeg, stream, max_width=max_width, quality=jpeg_quality, max_pixels=self._limits.max_image_pixels)
            metadata = {"kind": "rgb", "stream_id": stream_id, **_clock_json(ref),
                        "source_sequence": ref.source_sequence, "content_type": "image/jpeg",
                        "width": width, "height": height}
            if max_width is not None:
                metadata["encoding_tag"] = f"-preview-{max_width}-q{jpeg_quality}"
                self._cache_preview(preview_key, payload, metadata)
            return payload, dict(metadata)
        codec_settings = {"compression_level": compression_level}
        cache = self._frame_cache if compression_level == 1 and not native_encoding and max_width is None else None
        if cache is not None:
            prepared = cache.get(
                self.file_sha256,
                camera,
                ref.record_sequence,
                codec_settings=codec_settings,
            )
            if prepared is not None:
                return prepared.png_bytes, dict(prepared.metadata)
        record = self._decode_ref(ref)
        if not isinstance(record.decoded, RGBFrame):
            raise ViewerInputError(f"camera stream {stream_id!r} did not decode to RGB24")
        frame = record.decoded
        if max_width is not None:
            from PIL import Image

            width = min(frame.width, max_width)
            height = max(1, round(frame.height * width / frame.width))
            output = BytesIO()
            with Image.frombytes("RGB", (frame.width, frame.height), frame.pixels_rgb24) as full:
                if (width, height) == full.size:
                    full.save(output, format="JPEG", quality=jpeg_quality)
                else:
                    with full.resize((width, height), Image.Resampling.BILINEAR) as scaled:
                        scaled.save(output, format="JPEG", quality=jpeg_quality)
            payload = output.getvalue()
            metadata = {"kind": record.kind, "stream_id": record.stream.stream_id,
                        **_clock_json(record.ref), "source_sequence": ref.source_sequence,
                        "content_type": "image/jpeg", "width": width, "height": height,
                        "encoding_tag": f"-preview-{max_width}-q{jpeg_quality}"}
            self._cache_preview(preview_key, payload, metadata)
            return payload, dict(metadata)
        if native_encoding and record.stream.payload_codec == "jpeg-rgb24-srgb":
            with self._typed_lock:
                payload = self._reader.read_payload(ref)
            return payload, {"kind": record.kind, "stream_id": record.stream.stream_id,
                             **_clock_json(record.ref), "source_sequence": ref.source_sequence,
                             "content_type": "image/jpeg"}
        png = encode_rgb24_png(
            frame.width,
            frame.height,
            frame.pixels_rgb24,
            max_pixels=self._limits.max_image_pixels,
            compression_level=compression_level,
        )
        metadata = {
            "kind": record.kind,
            "stream_id": record.stream.stream_id,
            **_clock_json(record.ref),
            "source_sequence": record.ref.source_sequence,
        }
        if cache is not None:
            cache.put(
                self.file_sha256,
                camera,
                ref.record_sequence,
                png,
                metadata,
                codec_settings=codec_settings,
            )
        return png, metadata

    def _cache_preview(self, key: tuple[int, int, int], payload: bytes, metadata: dict[str, Any]) -> None:
        with self._typed_lock:
            prior = self._preview_cache.pop(key, None)
            if prior is not None:
                self._preview_cache_bytes -= len(prior[0])
            self._preview_cache[key] = (payload, metadata)
            self._preview_cache_bytes += len(payload)
            while len(self._preview_cache) > 256 or self._preview_cache_bytes > 16 << 20:
                _, evicted = self._preview_cache.popitem(last=False)
                self._preview_cache_bytes -= len(evicted[0])

    @_leased
    def prepare_frame_cache(
        self,
        cache: PreparedFrameCache,
        *,
        rebuild: bool = False,
        workers: int = 4,
        max_namespace_bytes: int | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Prepare every RGB camera frame before interactive playback.

        The validated FSR remains the source of truth. Reads from the shared file
        handle are serialized, while PNG encoding and cache writes may overlap.
        """

        self._require_open()
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("workers must be an exact integer in [1,32]")
        digest = self.file_sha256
        camera_records: list[tuple[str, tuple[RecordRef, ...]]] = []
        with self._index_lock:
            for stream in self._streams.values():
                camera = stream.attributes.get("camera")
                if type(camera) is str and _camera_role(stream) == "rgb":
                    camera_records.append((camera, self._reader.records(stream.stream_id)))
        expected = sum(len(records) for _, records in camera_records)
        if rebuild:
            cache.invalidate_namespace(digest)
        if max_namespace_bytes is not None:
            cache.bind_namespace_budget(digest, max_namespace_bytes, expected)
        if cache.is_complete(digest, expected, self.source_size_bytes):
            self._frame_cache = cache
            if progress is not None:
                progress(expected, expected, "reused")
            return {
                "schema": "fastsim-fsr-viewer-cache-preparation/1",
                "file_sha256": digest,
                "expected_entries": expected,
                "generated_entries": 0,
                "reused": True,
                "cache_root": str(cache.root),
            }

        inventory = [(camera, ref) for camera, records in camera_records for ref in records]
        inventory.sort(key=lambda item: item[1].record_sequence)
        codec_settings = {"compression_level": 1}

        def prepare(item: tuple[str, RecordRef]) -> bool:
            camera, ref = item
            if cache.get(digest, camera, ref.record_sequence, codec_settings=codec_settings) is not None:
                return False
            record = self._decode_ref(ref)
            if not isinstance(record.decoded, RGBFrame):
                raise ViewerInputError(f"camera stream {ref.stream_id!r} did not decode to RGB24")
            frame = record.decoded
            png = encode_rgb24_png(
                frame.width,
                frame.height,
                frame.pixels_rgb24,
                max_pixels=self._limits.max_image_pixels,
                compression_level=1,
            )
            metadata = {
                "kind": record.kind,
                "stream_id": record.stream.stream_id,
                **_clock_json(ref),
                "source_sequence": ref.source_sequence,
            }
            cache.put(digest, camera, ref.record_sequence, png, metadata, codec_settings=codec_settings)
            return True

        completed = 0
        generated = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fsr-cache") as executor:
            pending: dict[concurrent.futures.Future[bool], tuple[str, RecordRef]] = {}
            iterator = iter(inventory)
            for item in iterator:
                pending[executor.submit(prepare, item)] = item
                if len(pending) >= workers:
                    break
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    generated += int(future.result())
                    completed += 1
                    if progress is not None:
                        progress(completed, expected, "preparing")
                    try:
                        item = next(iterator)
                    except StopIteration:
                        continue
                    pending[executor.submit(prepare, item)] = item
        cache.mark_complete(
            digest,
            expected,
            self.source_size_bytes,
            metadata={"camera_count": len({camera for camera, _ in inventory})},
        )
        self._frame_cache = cache
        if progress is not None:
            progress(expected, expected, "complete")
        return {
            "schema": "fastsim-fsr-viewer-cache-preparation/1",
            "file_sha256": digest,
            "expected_entries": expected,
            "generated_entries": generated,
            "reused": False,
            "cache_root": str(cache.root),
        }

    @_leased
    def camera_calibration(
        self,
        camera: str,
        *,
        generation: int,
        tick: int,
    ) -> dict[str, Any]:
        """Resolve the exact dynamic calibration declaration referenced at a frame.

        Digest and calibration profile are read from the intrinsics *record metadata*.
        Stream-definition attributes are reported only as initial provenance.
        """

        rgb_stream = self._camera_stream(camera, "rgb")
        with self._typed_lock:
            typed_reader = self._ensure_typed_reader_locked()
            rgb = typed_reader.seek(rgb_stream.stream_id, generation=generation, tick=tick, mode="exact")
        if rgb is None:
            raise KeyError((camera, generation, tick))
        rgb_attributes = _record_attributes(rgb)
        digest = _required_text(rgb_attributes, "calibration_digest")
        intrinsics_stream = self._camera_stream(camera, "intrinsics")
        declaration_ref, declaration_metadata = self._find_calibration_declaration(
            intrinsics_stream.stream_id,
            generation=generation,
            at_tick=tick,
            digest=digest,
        )
        intrinsics = self._decode_ref(declaration_ref)
        if not isinstance(intrinsics.decoded, NumericFrame) or intrinsics.decoded.shape != (3, 3):
            raise ViewerInputError("camera intrinsics declaration is not a 3x3 float64 matrix")
        declaration_attributes = _mapping(declaration_metadata.get("attributes"), "intrinsics record attributes")
        profile = _mapping(declaration_attributes.get("calibration"), "intrinsics calibration profile")
        if _required_text(declaration_attributes, "calibration_digest") != digest:
            raise ViewerInputError("intrinsics declaration digest differs from the RGB reference")
        if not isinstance(rgb.decoded, RGBFrame):
            raise ViewerInputError("camera RGB record did not decode to RGB24")
        _validate_calibration_profile(profile, digest=digest, intrinsics=intrinsics.decoded, rgb=rgb.decoded)
        translation = self._camera_pose_value(camera, "translation", generation, tick, digest, (3,))
        quaternion = self._camera_pose_value(camera, "quaternion_xyzw", generation, tick, digest, (4,))
        translation_value = translation.decoded
        quaternion_value = quaternion.decoded
        if not isinstance(translation_value, NumericFrame) or not isinstance(quaternion_value, NumericFrame):
            raise ViewerInputError("camera pose records did not decode to numeric frames")
        return {
            "schema": "fastsim-fsr-viewer-camera-calibration/1",
            "camera": camera,
            "generation": generation,
            "frame_tick": tick,
            "calibration_digest": digest,
            "profile": to_json_value(profile),
            "intrinsics": list(intrinsics.decoded.values),
            "translation": list(translation_value.values),
            "quaternion_xyzw": list(quaternion_value.values),
            "records": {
                "rgb": rgb.ref.record_sequence,
                "intrinsics": intrinsics.ref.record_sequence,
                "translation": translation.ref.record_sequence,
                "quaternion_xyzw": quaternion.ref.record_sequence,
            },
        }

    def close(self) -> None:
        if getattr(self._local, "depth", 0):
            raise ViewerStateError("cannot close an FSR document from inside an active operation")
        with self._state:
            if self._closed:
                return
            if self._closing:
                while not self._closed:
                    self._state.wait()
                return
            self._closing = True
            while self._active_operations:
                self._state.wait()
            self._closed = True
        first_error: BaseException | None = None
        try:
            with self._io_lock:
                try:
                    self._index_port.close()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
        finally:
            with self._state:
                self._state.notify_all()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> FSRDocument:
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback
        self.close()

    def _ensure_typed_reader_locked(self) -> FSRTypedReader:
        self._require_open()
        if self._typed_reader is None:
            self._typed_reader = FSRTypedReader.from_validated_reader(self._reader)
        return self._typed_reader

    def _decode_ref(self, ref: RecordRef) -> DecodedRecord:
        with self._typed_lock:
            return self._ensure_typed_reader_locked().read(ref)

    def _find_calibration_declaration(
        self,
        stream_id: str,
        *,
        generation: int,
        at_tick: int,
        digest: str,
    ) -> tuple[RecordRef, Mapping[str, Any]]:
        with self._index_lock:
            refs = self._reader.records(stream_id)
            index = _last_at_or_before(refs, generation, at_tick)
            inspected = 0
            while index >= 0:
                ref = refs[index]
                if ref.generation != generation:
                    break
                metadata = self._reader.read_metadata(ref)
                attributes = _mapping(metadata.get("attributes"), "calibration record attributes")
                if attributes.get("calibration_declaration") is True and attributes.get("calibration_digest") == digest:
                    return ref, metadata
                inspected += 1
                if inspected >= self._limits.max_decode_records:
                    raise ViewerLimitError("calibration declaration search exceeded its bounded record window")
                index -= 1
        raise ViewerInputError(f"no intrinsics declaration matches camera calibration digest {digest}")

    def _camera_pose_value(
        self,
        camera: str,
        role: str,
        generation: int,
        tick: int,
        digest: str,
        shape: tuple[int, ...],
    ) -> DecodedRecord:
        stream = self._camera_stream(camera, role)
        with self._typed_lock:
            typed_reader = self._ensure_typed_reader_locked()
            record = typed_reader.seek(stream.stream_id, generation=generation, tick=tick, mode="exact")
        if record is None or not isinstance(record.decoded, NumericFrame) or record.decoded.shape != shape:
            raise ViewerInputError(f"camera {role} is missing at the RGB committed tick or has the wrong shape")
        if _required_text(_record_attributes(record), "calibration_digest") != digest:
            raise ViewerInputError(f"camera {role} calibration digest differs from the RGB reference")
        return record

    def _camera_stream(self, camera: str, role: str) -> StreamDefinition:
        for stream in self._streams.values():
            if stream.attributes.get("camera") == camera and _camera_role(stream) == role:
                return stream
        raise KeyError((camera, role))

    def _select_streams(self, stream_ids: Sequence[str] | None, kinds: Sequence[str] | None) -> tuple[str, ...]:
        if stream_ids is None:
            selected = set(self._streams)
        else:
            selected = set(stream_ids)
            unknown = selected.difference(self._streams)
            if unknown:
                raise KeyError(sorted(unknown)[0])
        if kinds is not None:
            accepted = set(kinds)
            selected = {stream_id for stream_id in selected if classify_stream(self._streams[stream_id]) in accepted}
        return tuple(sorted(selected))

    def _merge_refs(
        self,
        stream_ids: Sequence[str],
        query: RangeQuery,
        *,
        include_gaps: bool,
        limit: int,
    ) -> list[RecordRef]:
        heap: list[tuple[int, int, RecordRef, Iterator[RecordRef]]] = []
        ordinal = 0
        for stream_id in stream_ids:
            iterator = self._iter_matching_refs(self._reader.records(stream_id), query)
            first = next(iterator, None)
            if first is not None:
                heapq.heappush(heap, (first.record_sequence, ordinal, first, iterator))
                ordinal += 1
        if include_gaps:
            selected = set(stream_ids)
            iterator = (
                ref for ref in self._iter_matching_refs(self._reader.gaps(), query) if ref.stream_id in selected
            )
            first = next(iterator, None)
            if first is not None:
                heapq.heappush(heap, (first.record_sequence, ordinal, first, iterator))
        result: list[RecordRef] = []
        while heap and len(result) < limit:
            _, item_ordinal, ref, iterator = heapq.heappop(heap)
            result.append(ref)
            following = next(iterator, None)
            if following is not None:
                heapq.heappush(heap, (following.record_sequence, item_ordinal, following, iterator))
        return result

    def _iter_matching_refs(self, refs: Sequence[RecordRef], query: RangeQuery) -> Iterator[RecordRef]:
        index = _first_candidate(refs, query)
        for ref in refs[index:]:
            if _past_query(ref, query):
                return
            if query.contains(ref.generation, ref.tick, ref.sim_time_s, ref.record_sequence):
                yield ref

    def _find_ref(self, stream_id: str, sequence: int) -> RecordRef | None:
        if stream_id not in self._streams:
            raise KeyError(stream_id)
        if type(sequence) is not int or sequence < 1:
            raise ValueError("record_sequence must be a positive exact integer")
        with self._index_lock:
            refs = self._reader.records(stream_id, include_gaps=True)
            index = _lower_bound_sequence(refs, sequence)
            return refs[index] if index < len(refs) and refs[index].record_sequence == sequence else None

    def _timeline_json(self, ref: RecordRef) -> dict[str, Any]:
        if ref.kind == "gap":
            return self._gap_json(ref)
        stream = self._streams[ref.stream_id]
        return {
            "kind": classify_stream(stream),
            "stream_id": ref.stream_id,
            **_clock_json(ref),
            "source_sequence": ref.source_sequence,
            "payload_bytes": ref.payload_length,
        }

    def _gap_json(self, ref: RecordRef) -> dict[str, Any]:
        gap = self._reader.read_gap(ref)
        return {
            "kind": "gap",
            "stream_id": gap.stream_id,
            "record_sequence": gap.first_record_sequence,
            "last_record_sequence": gap.last_record_sequence,
            "source_sequence": gap.first_source_sequence,
            "last_source_sequence": gap.last_source_sequence,
            "generation": gap.generation,
            "tick": gap.first_tick,
            "last_tick": gap.last_tick,
            "sim_time_s": None,
            "reason": gap.reason,
            "item_count": gap.item_count,
            "byte_count": gap.byte_count,
        }

    def _offline_json(self, record: DecodedRecord, *, include_binary: bool) -> dict[str, Any]:
        return {
            "kind": record.kind,
            "stream_id": record.stream.stream_id,
            **_clock_json(record.ref),
            "source_sequence": record.ref.source_sequence,
            "metadata": to_json_value(record.metadata),
            "value": to_json_value(
                record.decoded,
                include_bytes=include_binary,
                max_binary_bytes=self._limits.max_export_bytes,
            ),
        }

    def _require_open(self) -> None:
        with self._state:
            if self._closed:
                raise ViewerStateError("FSR document is closed")
            if self._closing and not getattr(self._local, "depth", 0):
                raise ViewerStateError("FSR document is closing")

    @contextmanager
    def _operation(self) -> Iterator[None]:
        depth = int(getattr(self._local, "depth", 0))
        if depth:
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth = depth
            return
        with self._state:
            if self._closing or self._closed:
                raise ViewerStateError("FSR document is closed")
            self._active_operations += 1
        self._local.depth = 1
        try:
            yield
        finally:
            self._local.depth = 0
            with self._state:
                self._active_operations -= 1
                if self._active_operations == 0:
                    self._state.notify_all()


def _open_regular(path: Path, *, max_bytes: int) -> tuple[BinaryIO, os.stat_result]:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(path, flags)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ViewerInputError("FSR input must be a regular file")
        if metadata.st_size > max_bytes:
            raise ViewerLimitError(f"FSR input is {metadata.st_size} bytes; limit is {max_bytes}")
        os.set_blocking(descriptor, True)
        port = os.fdopen(descriptor, "rb", closefd=True)
        descriptor = -1
        return port, metadata
    except (ViewerInputError, ViewerLimitError):
        if descriptor >= 0:
            os.close(descriptor)
        raise
    except OSError as error:
        if descriptor >= 0:
            os.close(descriptor)
        raise ViewerInputError(f"cannot open FSR input: {type(error).__name__}") from error


def _clock_json(ref: RecordRef) -> dict[str, Any]:
    return {
        "record_sequence": ref.record_sequence,
        "generation": ref.generation,
        "tick": ref.tick,
        "sim_time_s": ref.sim_time_s,
    }


def _gap_intersects(gap: GapRecord, query: RangeQuery) -> bool:
    """Return whether an interval-valued gap can affect a selected range."""

    if query.generation is not None and gap.generation != query.generation:
        return False
    if query.start_record_sequence is not None and gap.last_record_sequence < query.start_record_sequence:
        return False
    if query.end_record_sequence is not None and gap.first_record_sequence > query.end_record_sequence:
        return False
    if query.after_record_sequence is not None and gap.last_record_sequence <= query.after_record_sequence:
        return False
    if query.start_tick is not None and gap.last_tick < query.start_tick:
        return False
    # Gap frames intentionally have no simulation timestamp, so a time-bounded query
    # cannot prove that a same-generation gap lies outside its selection.
    return query.end_tick is None or gap.first_tick <= query.end_tick


def _camera_role(stream: StreamDefinition) -> str | None:
    role = stream.attributes.get("camera_role")
    if type(role) is str:
        return role
    suffixes = {
        ".rgb": "rgb",
        ".intrinsics": "intrinsics",
        ".extrinsics.translation": "translation",
        ".extrinsics.quaternion_xyzw": "quaternion_xyzw",
    }
    for suffix, inferred in suffixes.items():
        if stream.stream_id.endswith(suffix):
            return inferred
    return None


def _record_attributes(record: DecodedRecord) -> Mapping[str, Any]:
    return _mapping(record.metadata.get("attributes"), "record attributes")


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ViewerInputError(f"{label} is not a portable mapping")
    return cast(Mapping[str, Any], value)


def _required_text(values: Mapping[str, Any], key: str) -> str:
    value = values.get(key)
    if type(value) is not str or not value:
        raise ViewerInputError(f"record metadata has no valid {key}")
    return value


def _validate_calibration_profile(
    profile: Mapping[str, Any],
    *,
    digest: str,
    intrinsics: NumericFrame,
    rgb: RGBFrame,
) -> None:
    if profile.get("calibration_digest") != digest:
        raise ViewerInputError("calibration profile digest differs from its declaration")
    width = profile.get("width_px")
    height = profile.get("height_px")
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ViewerInputError("calibration profile image dimensions are invalid")
    if (width, height) != (rgb.width, rgb.height):
        raise ViewerInputError("calibration profile dimensions differ from the referenced RGB frame")
    expected_conventions = {
        "projection_model": "pinhole",
        "distortion_model": "none",
        "pixel_convention": "center",
        "optical_frame_convention": "opencv",
    }
    for key, expected in expected_conventions.items():
        if profile.get(key) != expected:
            raise ViewerInputError(f"calibration profile {key} must be {expected!r}")
    if profile.get("distortion_parameters") not in ((), []):
        raise ViewerInputError("pinhole calibration distortion parameters must be empty")
    near = profile.get("near_plane_m")
    far = profile.get("far_plane_m")
    fov = profile.get("horizontal_fov_degrees")
    if not _finite_number(near) or not _finite_number(far) or not 0 < float(cast(Any, near)) < float(cast(Any, far)):
        raise ViewerInputError("calibration profile near/far planes are invalid")
    if not _finite_number(fov) or not 0 < float(cast(Any, fov)) < 180:
        raise ViewerInputError("calibration profile horizontal field of view is invalid")
    values = intrinsics.values
    if len(values) != 9 or not all(math.isfinite(value) for value in values):
        raise ViewerInputError("camera intrinsics matrix contains invalid values")
    fx, skew_x, cx, skew_y, fy, cy, bottom_x, bottom_y, bottom_one = values
    if fx <= 0 or fy <= 0 or not 0 <= cx <= width or not 0 <= cy <= height:
        raise ViewerInputError("camera intrinsics focal lengths or principal point are invalid")
    if not all(
        math.isclose(value, expected, abs_tol=1e-12)
        for value, expected in (
            (skew_x, 0.0),
            (skew_y, 0.0),
            (bottom_x, 0.0),
            (bottom_y, 0.0),
            (bottom_one, 1.0),
        )
    ):
        raise ViewerInputError("camera intrinsics matrix is not canonical pinhole K")
    expected_fx = width / (2.0 * math.tan(math.radians(float(cast(Any, fov))) / 2.0))
    if not math.isclose(fx, expected_fx, rel_tol=1e-6, abs_tol=1e-6):
        raise ViewerInputError("camera intrinsics fx differs from the calibration horizontal field of view")


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _manifest_mappings(value: object) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(item for item in value if isinstance(item, Mapping))


def _entity_label(entity_id: str) -> str:
    return entity_id.rsplit(".", 1)[-1].replace("-", " ").replace("_", " ").title()


def _observation_axis_label(key: str, component: int, controls: Sequence[Mapping[str, Any]]) -> str:
    if key in {"robot.joint_position", "robot.joint_velocity"}:
        axes: list[str] = []
        for target in controls:
            for command_space in _manifest_mappings(target.get("command_spaces")):
                for axis in _manifest_mappings(command_space.get("axes")):
                    name = axis.get("name")
                    if isinstance(name, str) and name not in axes:
                        axes.append(name)
        if component < len(axes):
            return axes[component]
    return f"{key}[{component}]"


def _embedded_observation_items(decoded: object, entity_id: str) -> list[dict[str, Any]]:
    if not isinstance(decoded, Mapping):
        return []
    raw_values = decoded.get("values")
    values = raw_values if isinstance(raw_values, Mapping) else {}
    if not values and isinstance(raw_values, (tuple, list)):
        values = dict(raw_values)
    if not isinstance(values, Mapping):
        return []
    result: list[dict[str, Any]] = []
    for channel, envelope in values.items():
        if not isinstance(channel, str) or not isinstance(envelope, Mapping):
            continue
        embedded_entity = envelope.get("entity_id")
        if isinstance(embedded_entity, Mapping):
            embedded_entity = embedded_entity.get("value")
        if embedded_entity != entity_id:
            continue
        result.append(
            {
                "channel": channel,
                "entity_id": entity_id,
                "unit": envelope.get("unit"),
                "shape": to_json_value(envelope.get("shape")),
                "value": _decode_embedded_numeric(envelope.get("value")),
            }
        )
    return result


def _decode_embedded_numeric(value: object) -> object:
    if not isinstance(value, Mapping):
        return to_json_value(value)
    encoded, dtype = value.get("data"), value.get("dtype")
    shape = value.get("shape")
    if not isinstance(encoded, str) or dtype not in {"float64", "float32"} or not isinstance(shape, (tuple, list)):
        return to_json_value(value)
    if not all(type(dimension) is int and dimension >= 0 for dimension in shape):
        return to_json_value(value)
    count = math.prod(cast(Sequence[int], shape))
    if count > 4_096:
        return to_json_value(value)
    width, code = (8, "d") if dtype == "float64" else (4, "f")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != count * width:
            return to_json_value(value)
        return list(struct.unpack(f"<{count}{code}", raw))
    except (ValueError, struct.error):
        return to_json_value(value)


def _semantic_field(value: object, field: str) -> object:
    if field.startswith("observation:"):
        _, key, component_text = field.split(":", 2)
        if not component_text.isdecimal() or not isinstance(value, Mapping):
            return _MISSING
        raw_values = value.get("values")
        channels = raw_values if isinstance(raw_values, Mapping) else {}
        if not channels and isinstance(raw_values, (tuple, list)):
            channels = dict(raw_values)
        envelope = channels.get(key) if isinstance(channels, Mapping) else None
        if not isinstance(envelope, Mapping):
            return _MISSING
        decoded = _decode_embedded_numeric(envelope.get("value"))
        component = int(component_text)
        return decoded[component] if isinstance(decoded, list) and component < len(decoded) else _MISSING
    _, entity_id, axis = field.split(":", 2)
    if not isinstance(value, Mapping):
        return _MISSING
    commands = value.get("commands")
    if not isinstance(commands, (tuple, list)):
        return _MISSING
    for command in commands:
        if not isinstance(command, Mapping):
            continue
        resource = command.get("resource")
        if not isinstance(resource, Mapping) or resource.get("entity_id") != entity_id:
            continue
        axes, values = command.get("axes"), command.get("values")
        if isinstance(axes, (tuple, list)) and isinstance(values, (tuple, list)) and axis in axes:
            index = axes.index(axis)
            return values[index] if index < len(values) else _MISSING
    return _MISSING


def _joint_axis(manifest: Mapping[str, Any], entity_id: str, axis: str) -> tuple[int | None, str | None]:
    axes: list[tuple[str, str | None]] = []
    for target in _manifest_mappings(manifest.get("control_targets")):
        if target.get("entity_id") != entity_id:
            continue
        for command_space in _manifest_mappings(target.get("command_spaces")):
            if command_space.get("command_space_id") != "joint.position@1":
                continue
            for descriptor in _manifest_mappings(command_space.get("axes")):
                name, units = descriptor.get("name"), descriptor.get("units")
                unit = units[0] if isinstance(units, (tuple, list)) and units and isinstance(units[0], str) else None
                if isinstance(name, str) and name not in [item[0] for item in axes]:
                    axes.append((name, unit))
    for index, (name, unit) in enumerate(axes):
        if name == axis:
            return index, unit
    return None, None


def _sample_clock(sample: Mapping[str, Any]) -> tuple[int, int]:
    generation = sample.get("generation")
    tick = sample.get("tick")
    return (int(generation) if type(generation) is int else 0, int(tick) if type(tick) is int else -1)


def _extract_field(value: object, path: str) -> object:
    current = value
    parts = path.split(".")
    for index, part in enumerate(parts):
        if not part:
            raise ValueError("field path contains an empty segment")
        if isinstance(current, Mapping):
            remainder = ".".join(parts[index:])
            if remainder in current:
                return current[remainder]
            if part not in current:
                raise KeyError(path)
            current = current[part]
        elif isinstance(current, (tuple, list)) and part.isdecimal():
            current = current[int(part)]
        else:
            raise KeyError(path)
    return current


def _first_candidate(refs: Sequence[RecordRef], query: RangeQuery) -> int:
    index = 0
    if query.start_record_sequence is not None:
        index = _lower_bound_sequence(refs, query.start_record_sequence)
    if query.after_record_sequence is not None:
        index = max(index, _lower_bound_sequence(refs, query.after_record_sequence + 1))
    if query.generation is not None:
        index = max(index, _lower_bound_clock(refs, query.generation, query.start_tick, query.start_sim_time_s))
    return index


def _lower_bound_sequence(refs: Sequence[RecordRef], sequence: int) -> int:
    low = 0
    high = len(refs)
    while low < high:
        middle = (low + high) // 2
        if refs[middle].record_sequence < sequence:
            low = middle + 1
        else:
            high = middle
    return low


def _lower_bound_clock(
    refs: Sequence[RecordRef],
    generation: int,
    tick: int | None,
    sim_time_s: float | None,
) -> int:
    low = 0
    high = len(refs)
    while low < high:
        middle = (low + high) // 2
        ref = refs[middle]
        if tick is not None:
            key: tuple[int, int | float] = (ref.generation, ref.tick)
            target: tuple[int, int | float] = (generation, tick)
        elif sim_time_s is not None:
            key = (ref.generation, -1.0 if ref.sim_time_s is None else ref.sim_time_s)
            target = (generation, sim_time_s)
        else:
            key = (ref.generation, 0)
            target = (generation, 0)
        if key < target:
            low = middle + 1
        else:
            high = middle
    return low


def _last_at_or_before(refs: Sequence[RecordRef], generation: int, tick: int) -> int:
    low = 0
    high = len(refs)
    target = (generation, tick)
    while low < high:
        middle = (low + high) // 2
        if (refs[middle].generation, refs[middle].tick) <= target:
            low = middle + 1
        else:
            high = middle
    return low - 1


def _past_query(ref: RecordRef, query: RangeQuery) -> bool:
    if query.end_record_sequence is not None and ref.record_sequence > query.end_record_sequence:
        return True
    if query.generation is not None and ref.generation > query.generation:
        return True
    if query.generation is not None and ref.generation == query.generation:
        if query.end_tick is not None and ref.tick > query.end_tick:
            return True
        if query.end_sim_time_s is not None and ref.sim_time_s is not None and ref.sim_time_s > query.end_sim_time_s:
            return True
    return False


def _bounded_zlib(payload: bytes, maximum: int, label: str) -> bytes:
    if type(payload) is not bytes or not payload:
        raise ViewerInputError(f"{label} payload is empty")
    decoder = zlib.decompressobj()
    try:
        value = decoder.decompress(payload, maximum + 1)
        if len(value) > maximum or decoder.unconsumed_tail:
            raise ViewerLimitError(f"{label} exceeds the {maximum}-byte decoded limit")
        value += decoder.flush(maximum + 1 - len(value))
    except zlib.error as error:
        raise ViewerInputError(f"{label} payload is not valid zlib data") from error
    if len(value) > maximum:
        raise ViewerLimitError(f"{label} exceeds the {maximum}-byte decoded limit")
    if not decoder.eof or decoder.unused_data:
        raise ViewerInputError(f"{label} payload is truncated or has trailing data")
    return value


def _evenly_sample_refs(refs: Sequence[RecordRef], maximum: int) -> list[RecordRef]:
    if maximum <= 0 or not refs:
        return []
    if len(refs) <= maximum:
        return list(refs)
    if maximum == 1:
        return [refs[0]]
    indices = {round(position * (len(refs) - 1) / (maximum - 1)) for position in range(maximum)}
    return [refs[index] for index in sorted(indices)]


def _decimate_samples(samples: list[dict[str, Any]], pixels: int) -> list[dict[str, Any]]:
    """Keep a bounded visual envelope; exports always use the untouched records."""

    if len(samples) <= pixels * 2:
        return samples
    bucket_size = len(samples) / pixels
    result: list[dict[str, Any]] = []
    for bucket in range(pixels):
        start = int(bucket * bucket_size)
        end = min(len(samples), max(start + 1, int((bucket + 1) * bucket_size)))
        group = samples[start:end]
        numeric = [
            item
            for item in group
            if isinstance(item.get("value"), (int, float)) and not isinstance(item.get("value"), bool)
        ]
        if numeric:
            result.extend(
                (
                    min(numeric, key=lambda item: float(cast(Any, item["value"]))),
                    max(numeric, key=lambda item: float(cast(Any, item["value"]))),
                )
            )
        else:
            result.extend((group[0], group[-1]))
    # Min/max envelopes must remain in recording-clock order for a Canvas polyline
    # and for target zero-order-hold alignment in downstream consumers.
    return sorted(result, key=_sample_clock)


def _decimate_comparison_samples(samples: list[dict[str, Any]], pixels: int) -> list[dict[str, Any]]:
    """Preserve extrema of measured, target, and error independently per pixel bin."""

    if len(samples) <= pixels * 3:
        return samples
    chosen: dict[tuple[int, int], dict[str, Any]] = {}
    bucket_size = len(samples) / pixels
    for bucket in range(pixels):
        start = int(bucket * bucket_size)
        end = min(len(samples), max(start + 1, int((bucket + 1) * bucket_size)))
        group = samples[start:end]
        for key in ("measured", "target", "error"):
            numeric = [item for item in group if _finite_number(item.get(key))]
            if numeric:
                for item in (
                    min(numeric, key=lambda value: float(cast(Any, value[key]))),
                    max(numeric, key=lambda value: float(cast(Any, value[key]))),
                ):
                    chosen[_sample_clock(item)] = item
        chosen[_sample_clock(group[0])] = group[0]
        chosen[_sample_clock(group[-1])] = group[-1]
    return [chosen[key] for key in sorted(chosen)]


__all__ = ("FSRDocument",)


def _jpeg_preview_bytes(
    payload: bytes, stream: StreamDefinition, *, max_width: int | None, quality: int, max_pixels: int,
) -> tuple[bytes, int, int]:
    """Inspect dimensions, then decode only the preview resolution outside file locks."""
    from PIL import Image, UnidentifiedImageError

    shape = stream.attributes.get("shape")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 3 or shape[2] != 3
            or any(type(v) is not int or v <= 0 for v in shape)):
        raise ViewerInputError("RGB stream shape must be [height,width,3]")
    height, width = shape[:2]
    if width * height > max_pixels:
        raise ViewerLimitError("camera image exceeds configured pixel limit")
    for key, expected in (("dtype", "uint8"), ("layout", "HWC"), ("color_space", "srgb")):
        if stream.attributes.get(key) != expected:
            raise ViewerInputError(f"RGB stream {key} must be {expected}")
    prefix = "FSR typed payload could not be decoded safely: "
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format != "JPEG":
                raise ViewerInputError(prefix + f"JPEG RGB codec received {image.format} image data")
            if image.size != (width, height):
                raise ViewerInputError(prefix + "compressed RGB dimensions differ from declared dimensions")
            if image.mode != "RGB":
                raise ViewerInputError(prefix + f"compressed RGB image mode must be RGB, got {image.mode}")
            if max_width is None:
                return payload, width, height
            target_width = min(width, max_width)
            target_height = max(1, round(height * target_width / width))
            image.draft("RGB", (target_width, target_height))
            image.load()
            output = BytesIO()
            if image.size == (target_width, target_height):
                image.save(output, format="JPEG", quality=quality)
            else:
                with image.resize((target_width, target_height), Image.Resampling.BILINEAR) as scaled:
                    scaled.save(output, format="JPEG", quality=quality)
            return output.getvalue(), target_width, target_height
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise ViewerInputError(prefix + "JPEG RGB payload is invalid") from error
