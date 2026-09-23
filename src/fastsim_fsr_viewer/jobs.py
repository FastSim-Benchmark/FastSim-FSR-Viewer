"""Bounded, local-only asynchronous export jobs.

The HTTP handler never streams a partially written artifact.  Workers write into a
private temporary directory, atomically publish the completed file, and expose it
only through the job download endpoint.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import fstat
from pathlib import Path
from typing import Any, BinaryIO

from .document import FSRDocument
from .errors import ViewerLimitError
from .exporter import export_csv, export_jsonl, export_mp4
from .model import RangeQuery
from .training.export import export_training_archive, prepare_training_export
from .training.registry import TrainingExportOptions, training_format_descriptors

_TRAINING_FORMATS = frozenset(descriptor.id for descriptor in training_format_descriptors())


@dataclass(frozen=True)
class ExportRequest:
    format: str
    streams: tuple[str, ...] = ()
    camera: str | None = None
    query: RangeQuery = RangeQuery()
    limit: int = 2_000
    fps: float = 30.0
    cameras: tuple[str, ...] = ()
    dataset_name: str = "fastsim_dataset"
    task: str | None = None
    robot_type: str | None = None
    action_encoding: str = "format-default"
    invalid_action_policy: str = "bootstrap-hold"
    include_cameras: bool = True


@dataclass
class _Job:
    id: str
    request: ExportRequest
    created_at: float
    cancel: threading.Event = field(default_factory=threading.Event)
    status: str = "queued"
    progress: float = 0.0
    detail: str = "queued"
    output: Path | None = None
    error: str | None = None
    finished_at: float | None = None
    worker: threading.Thread | None = None
    preflight: dict[str, object] | None = None


class ExportJobs:
    """Own a small pool of bounded export workers for one Viewer session."""

    def __init__(
        self,
        document: FSRDocument,
        *,
        ttl_s: float = 600.0,
        max_jobs: int = 2,
        close_timeout_s: float = 5.0,
    ) -> None:
        if not math.isfinite(close_timeout_s) or close_timeout_s <= 0:
            raise ValueError("close_timeout_s must be a positive finite number")
        self._document = document
        # Disk-backed jobs stream their artifacts; the in-memory HTTP response
        # bound applies to JSON and synchronous responses, not this artifact.
        self._max_output_bytes = document.limits.max_export_bytes
        self._ttl_s = ttl_s
        self._max_jobs = max_jobs
        self._root = Path(tempfile.mkdtemp(prefix="fastsim-fsr-viewer-jobs-"))
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._closed = False
        self._close_timeout_s = close_timeout_s
        self._root_cleaned = False

    def submit(self, request: ExportRequest) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("export jobs are closed")
        preflight = self._validate(request)
        with self._lock:
            self._cleanup_locked()
            if self._closed:
                raise RuntimeError("export jobs are closed")
            active = sum(job.status in {"queued", "running"} for job in self._jobs.values())
            if active >= self._max_jobs:
                raise ViewerLimitError("export worker capacity is exhausted")
            job = _Job(id=uuid.uuid4().hex, request=request, created_at=time.time(), preflight=preflight)
            self._jobs[job.id] = job
            worker = threading.Thread(
                target=self._run,
                args=(job,),
                name=f"fsr-view-export-{job.id[:8]}",
                daemon=False,
            )
            job.worker = worker
            worker.start()
            return self._json(job)

    def status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            self._cleanup_locked()
            return self._json(self._get_locked(job_id))

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._get_locked(job_id)
            if job.status in {"queued", "running"}:
                job.cancel.set()
                job.detail = "cancellation requested"
            return self._json(job)

    @contextmanager
    def completed_file(self, job_id: str) -> Iterator[tuple[BinaryIO, int, str, str]]:
        """Open one completed artifact before releasing the job-table lock.

        The open descriptor is the download lease. A concurrent TTL cleanup may
        unlink the private job directory after this method releases ``_lock``, but
        it cannot invalidate the already-open regular file on the supported POSIX
        runtime. This closes the cleanup/open time-of-check race without retaining
        expired job metadata for the duration of a slow client download.
        """

        with self._lock:
            job = self._get_locked(job_id)
            if job.status != "completed" or job.output is None:
                raise ValueError("export is not completed")
            output = job.output
            payload = output.open("rb")
            try:
                size = fstat(payload.fileno()).st_size
            except BaseException:
                payload.close()
                raise
            content_type = _content_type(job.request.format)
            filename = output.name
        try:
            yield payload, size, content_type, filename
        finally:
            payload.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for job in self._jobs.values():
                job.cancel.set()
            workers = tuple(
                job.worker for job in self._jobs.values() if job.worker is not None and job.worker.is_alive()
            )
        deadline = time.monotonic() + self._close_timeout_s
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = tuple(worker.name for worker in workers if worker.is_alive())
        if alive:
            raise RuntimeError(
                f"export workers did not stop within {self._close_timeout_s:.3f}s; "
                f"temporary outputs are retained at {self._root}: {', '.join(alive)}"
            )
        if not self._root_cleaned:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root_cleaned = True

    def _run(self, job: _Job) -> None:
        with self._lock:
            if job.cancel.is_set():
                job.status, job.detail, job.finished_at = "cancelled", "cancelled", time.time()
                return
            job.status, job.detail = "running", "preparing export"
        try:
            directory = self._root / job.id
            directory.mkdir(mode=0o700)
            suffix = {"fsr": "fsr", "bundle": "zip", "mp4": "mp4"}.get(job.request.format, "zip")
            staging = directory / f"result.part.{suffix}"
            output = directory / f"result.{suffix}"
            self._write(job, staging)
            if job.cancel.is_set():
                staging.unlink(missing_ok=True)
                with self._lock:
                    job.status, job.detail, job.finished_at = "cancelled", "cancelled", time.time()
                return
            if staging.stat().st_size > self._max_output_bytes:
                raise ViewerLimitError("export exceeds the configured export byte limit")
            staging.replace(output)
            with self._lock:
                job.status, job.detail, job.progress, job.output, job.finished_at = (
                    "completed",
                    "ready for download",
                    1.0,
                    output,
                    time.time(),
                )
        except BaseException as error:
            with self._lock:
                if job.cancel.is_set():
                    job.status, job.error, job.detail, job.finished_at = (
                        "cancelled",
                        None,
                        "cancelled",
                        time.time(),
                    )
                else:
                    job.status, job.error, job.detail, job.finished_at = "failed", str(error), "failed", time.time()

    def _write(self, job: _Job, output: Path) -> None:
        request = job.request
        if request.format in _TRAINING_FORMATS:
            options = TrainingExportOptions(
                dataset_name=request.dataset_name,
                cameras=request.cameras,
                task=request.task,
                robot_type=request.robot_type,
                action_encoding=request.action_encoding,  # type: ignore[arg-type]
                invalid_action_policy=request.invalid_action_policy,  # type: ignore[arg-type]
                include_cameras=request.include_cameras,
            )

            def progress(value: float, detail: str) -> None:
                with self._lock:
                    job.progress = value
                    job.detail = detail

            prepared = prepare_training_export(
                self._document,
                request.format,
                query=request.query,
                limit=request.limit,
                options=options,
                progress=lambda value, detail: progress(value * 0.15, detail),
                cancelled=job.cancel.is_set,
            )
            with self._lock:
                job.preflight = dict(prepared.preflight)
            export_training_archive(
                self._document,
                request.format,
                output,
                query=request.query,
                limit=request.limit,
                options=options,
                max_bytes=self._max_output_bytes,
                progress=progress,
                cancelled=job.cancel.is_set,
                prepared=prepared,
            )
            return
        if request.format == "mp4":
            if request.camera is None:
                raise ValueError("MP4 export requires a camera")
            export_mp4(
                self._document, request.camera, output, fps=request.fps, query=request.query, limit=request.limit
            )
            return
        if request.format == "fsr":
            _export_subset(self._document, request.streams, output, request.query, request.limit, job)
            return
        _export_bundle(self._document, request.streams, output, request.query, request.limit, job)

    def _validate(self, request: ExportRequest) -> dict[str, object] | None:
        supported = {"fsr", "bundle", "mp4", *_TRAINING_FORMATS}
        if request.format not in supported:
            raise ValueError(f"format must be one of: {', '.join(sorted(supported))}")
        if request.limit < 1 or request.limit > self._document.limits.max_export_records:
            raise ViewerLimitError("export request exceeds bounded limits")
        if request.format in _TRAINING_FORMATS:
            TrainingExportOptions(
                dataset_name=request.dataset_name,
                cameras=request.cameras,
                task=request.task,
                robot_type=request.robot_type,
                action_encoding=request.action_encoding,  # type: ignore[arg-type]
                invalid_action_policy=request.invalid_action_policy,  # type: ignore[arg-type]
                include_cameras=request.include_cameras,
            )
            if len(request.cameras) > 32:
                raise ViewerLimitError("training export selects more than 32 cameras")
            if not request.dataset_name.strip() or len(request.dataset_name) > 128:
                raise ValueError("dataset_name must contain 1 to 128 characters")
            if request.task is not None and len(request.task) > 4_096:
                raise ViewerLimitError("training task text exceeds 4096 characters")
            if request.robot_type is not None and len(request.robot_type) > 256:
                raise ViewerLimitError("training robot_type exceeds 256 characters")
            if request.action_encoding not in {"format-default", "physical", "minmax"}:
                raise ValueError("action_encoding must be format-default, physical or minmax")
            if request.invalid_action_policy not in {"bootstrap-hold", "reject"}:
                raise ValueError("invalid_action_policy must be bootstrap-hold or reject")
            if type(request.include_cameras) is not bool:
                raise ValueError("include_cameras must be a boolean")
            # Semantic projection and dependency preflight belong to the worker so
            # POST stays responsive and the expensive FSR scan is cancellable and
            # performed exactly once.
            return None
        if request.format == "mp4" and not request.camera:
            raise ValueError("MP4 export requires camera")
        if request.format not in {"mp4", *_TRAINING_FORMATS} and not request.streams:
            raise ValueError("export requires at least one stream")
        if len(request.streams) > 64:
            raise ViewerLimitError("export request exceeds bounded limits")
        return None

    def _get_locked(self, job_id: str) -> _Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _cleanup_locked(self) -> None:
        cutoff = time.time() - self._ttl_s
        for job_id, job in list(self._jobs.items()):
            terminal_at = job.finished_at
            if job.status in {"queued", "running"} or terminal_at is None or terminal_at >= cutoff:
                continue
            shutil.rmtree(self._root / job.id, ignore_errors=True)
            del self._jobs[job_id]

    def _json(self, job: _Job) -> dict[str, Any]:
        return {
            "schema": "fastsim-fsr-viewer-export-job/1",
            "id": job.id,
            "status": job.status,
            "progress": job.progress,
            "detail": job.detail,
            "error": job.error,
            "download_ready": job.status == "completed",
            "format": job.request.format,
            "preflight": job.preflight,
            "expires_at": None if job.finished_at is None else job.finished_at + self._ttl_s,
        }


def _export_bundle(
    document: FSRDocument, streams: Sequence[str], output: Path, query: RangeQuery, limit: int, job: _Job
) -> None:
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, stream in enumerate(dict.fromkeys(streams)):
            if job.cancel.is_set():
                return
            temporary = output.parent / f"{index}.jsonl"
            job.detail = f"{stream}: JSONL"
            export_jsonl(document, stream, temporary, query=query, limit=limit, force=True)
            archive.write(temporary, f"{stream}.jsonl")
            temporary.unlink(missing_ok=True)
            job.progress = (index * 2 + 1) / (len(streams) * 2)
            if job.cancel.is_set():
                return
            temporary = output.parent / f"{index}.csv"
            job.detail = f"{stream}: CSV"
            export_csv(document, stream, temporary, query=query, limit=limit, force=True)
            archive.write(temporary, f"{stream}.csv")
            temporary.unlink(missing_ok=True)
            job.progress = (index * 2 + 2) / (len(streams) * 2)


def _export_subset(
    document: FSRDocument, streams: Sequence[str], output: Path, query: RangeQuery, limit: int, job: _Job
) -> None:
    from fastsim_recording_format import FSRWriter

    reader = document._reader  # noqa: SLF001 - raw validated reader preserves original FSR payloads
    selected = tuple(dict.fromkeys(streams))
    for stream_id in selected:
        document.stream(stream_id)
    with output.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(dict(reader.manifest))
        schema_ids = {document.stream(stream_id).record_schema_id for stream_id in selected}
        for schema_id in sorted(schema_ids):
            writer.define_schema(schema_id, dict(reader.schemas[schema_id]))
        for stream_id in selected:
            stream = document.stream(stream_id)
            writer.define_stream(
                stream_id,
                stream.record_schema_id,
                required=stream.required,
                media_type=stream.media_type,
                payload_codec=stream.payload_codec,
                attributes=stream.attributes,
            )
        count = 0
        last_sequence = 0
        for stream_id in selected:
            emitted = 0
            for ref in reader.records(stream_id):
                if job.cancel.is_set():
                    return
                if not query.contains(ref.generation, ref.tick, ref.sim_time_s, ref.record_sequence):
                    continue
                metadata, payload = reader.read_record(ref)
                writer.write_record(
                    stream_id,
                    record_sequence=count + 1,
                    source_sequence=ref.source_sequence,
                    generation=ref.generation,
                    tick=ref.tick,
                    sim_time_s=ref.sim_time_s or 0.0,
                    attributes=metadata.get("attributes"),
                    payload=payload,
                )
                count += 1
                emitted += 1
                last_sequence = count
                if emitted >= limit:
                    break
                if count > document.limits.max_export_records:
                    raise ViewerLimitError("subset exceeds configured record limit")
                job.progress = min(0.99, count / max(1, len(selected) * limit))
        writer.finalize(
            completion={"status": "succeeded", "reason_code": "VIEWER_SUBSET"},
            last_record_sequence=last_sequence,
            primary_integrity="complete",
            command_replayable=None,
        )


def _content_type(format_name: str) -> str:
    if format_name in _TRAINING_FORMATS or format_name == "bundle":
        return "application/zip"
    return {"fsr": "application/octet-stream", "mp4": "video/mp4"}[format_name]


__all__ = ("ExportJobs", "ExportRequest")
