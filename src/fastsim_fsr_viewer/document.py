"""Validated, indexed and lazily decoded view of one immutable FSR file."""

from __future__ import annotations

import heapq
import math
import os
import stat
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, BinaryIO, Concatenate, ParamSpec, Protocol, TypeVar, cast

from fastsim_plugin_replay import (
    NumericFrame,
    OfflineRecord,
    ReplayError,
    ReplayReader,
    RGBFrame,
    classify_stream,
)
from fastsim_recording_format import FSRError, FSRReader, RecordRef, StreamDefinition

from .errors import ViewerInputError, ViewerLimitError, ViewerStateError
from .model import RangeQuery, ViewerLimits
from .png import encode_rgb24_png
from .portable import to_json_value

_P = ParamSpec("_P")
_R = TypeVar("_R")
_Owner = TypeVar("_Owner", bound="_OperationOwner")


class _OperationOwner(Protocol):
    def _operation(self) -> AbstractContextManager[None]: ...


def _leased(method: Callable[Concatenate[_Owner, _P], _R]) -> Callable[Concatenate[_Owner, _P], _R]:
    @wraps(method)
    def wrapped(self: _Owner, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with self._operation():
            return method(self, *args, **kwargs)

    return wrapped


def _leased_iterator(
    method: Callable[Concatenate[_Owner, _P], Iterator[_R]],
) -> Callable[Concatenate[_Owner, _P], Iterator[_R]]:
    @wraps(method)
    def wrapped(self: _Owner, /, *args: _P.args, **kwargs: _P.kwargs) -> Iterator[_R]:
        with self._operation():
            yield from method(self, *args, **kwargs)

    return wrapped


class FSRDocument:
    """Own two pinned regular-file handles and one validated public FSR index.

    The format reader is created eagerly because no data is exposed before complete
    container validation. The official Replay reader is created on the second pinned
    handle only when a typed value is requested. This keeps `inspect` payload-free and
    prevents a path replacement between index validation and typed decoding.
    """

    def __init__(
        self,
        path: Path,
        index_port: BinaryIO,
        typed_port: BinaryIO,
        reader: FSRReader,
        *,
        limits: ViewerLimits,
        input_identity: tuple[int, int],
    ) -> None:
        self._path = path
        self._index_port = index_port
        self._typed_port = typed_port
        self._reader = reader
        self._limits = limits
        self._input_identity = input_identity
        self._streams = reader.streams
        self._replay: ReplayReader | None = None
        self._index_lock = threading.RLock()
        self._typed_lock = threading.RLock()
        self._state = threading.Condition()
        self._local = threading.local()
        self._active_operations = 0
        self._closing = False
        self._closed = False

    @classmethod
    def open(cls, path: str | os.PathLike[str], *, limits: ViewerLimits | None = None) -> FSRDocument:
        effective = limits or ViewerLimits()
        candidate = Path(path)
        index_port: BinaryIO | None = None
        typed_port: BinaryIO | None = None
        try:
            index_port, index_stat = _open_regular(candidate, max_bytes=effective.max_file_bytes)
            typed_port, typed_stat = _open_regular(candidate, max_bytes=effective.max_file_bytes)
            identity = (index_stat.st_dev, index_stat.st_ino, index_stat.st_size)
            if identity != (typed_stat.st_dev, typed_stat.st_ino, typed_stat.st_size):
                raise ViewerInputError("FSR input changed while it was being opened")
            reader = FSRReader(index_port, limits=effective.fsr_limits())
            return cls(
                candidate,
                index_port,
                typed_port,
                reader,
                limits=effective,
                input_identity=(index_stat.st_dev, index_stat.st_ino),
            )
        except ViewerInputError:
            if typed_port is not None:
                typed_port.close()
            if index_port is not None:
                index_port.close()
            raise
        except FSRError as error:
            if typed_port is not None:
                typed_port.close()
            if index_port is not None:
                index_port.close()
            raise ViewerInputError("FSR failed complete format and integrity validation") from error
        except BaseException:
            if typed_port is not None:
                typed_port.close()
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
    def closed(self) -> bool:
        with self._state:
            return self._closed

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
                "validated": True,
                "format": footer.format,
                "canonical_profile": footer.canonical_profile,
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
                result.append(
                    {
                        "camera": camera,
                        "roles": {role: stream.stream_id for role, stream in sorted(roles.items())},
                        "frame_count": 0 if rgb is None else len(self._reader.records(rgb.stream_id)),
                        "shape": None if rgb is None else to_json_value(rgb.attributes.get("shape")),
                        "initial_calibration_digest": None
                        if rgb is None
                        else rgb.attributes.get("calibration_digest"),
                    }
                )
        return result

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
    ) -> list[OfflineRecord]:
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
    ) -> Iterator[OfflineRecord]:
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
            replay = self._ensure_replay_locked()
            for record in replay.iter_records(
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
    ) -> dict[str, Any]:
        records = self.decoded_range(stream_id, query=query, limit=limit)
        samples: list[dict[str, Any]] = []
        for record in records:
            value: object = record.decoded
            if field:
                value = _extract_field(value, field)
            if isinstance(value, NumericFrame):
                value = value.values
            samples.append({**_clock_json(record.ref), "value": to_json_value(value)})
        return {
            "schema": "fastsim-fsr-viewer-series/1",
            "stream_id": stream_id,
            "field": field,
            "samples": samples,
            "truncated": len(samples) == limit,
        }

    @_leased
    def camera_frame(
        self,
        camera: str,
        *,
        generation: int,
        tick: int | None = None,
        sim_time_s: float | None = None,
        mode: str = "at_or_before",
    ) -> tuple[bytes, dict[str, Any]]:
        stream_id = self._camera_stream(camera, "rgb").stream_id
        with self._typed_lock:
            replay = self._ensure_replay_locked()
            record = replay.seek(
                stream_id,
                generation=generation,
                tick=tick,
                sim_time_s=sim_time_s,
                mode=cast(Any, mode),
            )
        if record is None:
            raise KeyError((camera, generation, tick, sim_time_s))
        if not isinstance(record.decoded, RGBFrame):
            raise ViewerInputError(f"camera stream {stream_id!r} did not decode to RGB24")
        frame = record.decoded
        png = encode_rgb24_png(
            frame.width,
            frame.height,
            frame.pixels_rgb24,
            max_pixels=self._limits.max_image_pixels,
        )
        return png, self._offline_json(record, include_binary=False)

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
            replay = self._ensure_replay_locked()
            rgb = replay.seek(rgb_stream.stream_id, generation=generation, tick=tick, mode="exact")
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
            with self._typed_lock:
                try:
                    if self._replay is not None:
                        self._replay.close()
                except BaseException as error:
                    first_error = error
                finally:
                    try:
                        self._typed_port.close()
                    except BaseException as error:
                        if first_error is None:
                            first_error = error
            with self._index_lock:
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

    def _ensure_replay_locked(self) -> ReplayReader:
        self._require_open()
        if self._replay is None:
            self._typed_port.seek(0)
            try:
                self._replay = ReplayReader(self._typed_port, limits=self._limits.fsr_limits(), owns_port=False)
            except ReplayError as error:
                raise ViewerInputError("FSR failed typed Replay validation") from error
        return self._replay

    def _decode_ref(self, ref: RecordRef) -> OfflineRecord:
        with self._typed_lock:
            replay = self._ensure_replay_locked()
            for record in replay.iter_records(
                ref.stream_id,
                start_generation=ref.generation,
                start_tick=ref.tick,
            ):
                if record.ref.record_sequence == ref.record_sequence:
                    return record
                if record.ref.record_sequence > ref.record_sequence:
                    break
        raise ViewerInputError("validated Replay index differs from the format index")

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
    ) -> OfflineRecord:
        stream = self._camera_stream(camera, role)
        with self._typed_lock:
            replay = self._ensure_replay_locked()
            record = replay.seek(stream.stream_id, generation=generation, tick=tick, mode="exact")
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

    def _offline_json(self, record: OfflineRecord, *, include_binary: bool) -> dict[str, Any]:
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


def _record_attributes(record: OfflineRecord) -> Mapping[str, Any]:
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
    if (
        not _finite_number(near)
        or not _finite_number(far)
        or not 0 < float(cast(Any, near)) < float(cast(Any, far))
    ):
        raise ViewerInputError("calibration profile near/far planes are invalid")
    if not _finite_number(fov) or not 0 < float(cast(Any, fov)) < 180:
        raise ViewerInputError("calibration profile horizontal field of view is invalid")
    values = intrinsics.values
    if len(values) != 9 or not all(math.isfinite(value) for value in values):
        raise ViewerInputError("camera intrinsics matrix contains invalid values")
    fx, skew_x, cx, skew_y, fy, cy, bottom_x, bottom_y, bottom_one = values
    if fx <= 0 or fy <= 0 or not 0 <= cx <= width or not 0 <= cy <= height:
        raise ViewerInputError("camera intrinsics focal lengths or principal point are invalid")
    if not all(math.isclose(value, expected, abs_tol=1e-12) for value, expected in (
        (skew_x, 0.0),
        (skew_y, 0.0),
        (bottom_x, 0.0),
        (bottom_y, 0.0),
        (bottom_one, 1.0),
    )):
        raise ViewerInputError("camera intrinsics matrix is not canonical pinhole K")
    expected_fx = width / (2.0 * math.tan(math.radians(float(cast(Any, fov))) / 2.0))
    if not math.isclose(fx, expected_fx, rel_tol=1e-6, abs_tol=1e-6):
        raise ViewerInputError("camera intrinsics fx differs from the calibration horizontal field of view")


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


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
    if query.after_record_sequence is not None:
        index = _lower_bound_sequence(refs, query.after_record_sequence + 1)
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
    if query.generation is not None and ref.generation > query.generation:
        return True
    if query.generation is not None and ref.generation == query.generation:
        if query.end_tick is not None and ref.tick > query.end_tick:
            return True
        if query.end_sim_time_s is not None and ref.sim_time_s is not None and ref.sim_time_s > query.end_sim_time_s:
            return True
    return False


__all__ = ("FSRDocument",)
