"""Bounded, local-only asynchronous export jobs.

The HTTP handler never streams a partially written artifact.  Workers write into a
private temporary directory, atomically publish the completed file, and expose it
only through the job download endpoint.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .document import FSRDocument
from .errors import ViewerLimitError
from .exporter import export_csv, export_jsonl, export_mp4
from .model import RangeQuery


@dataclass(frozen=True)
class ExportRequest:
    format: str
    streams: tuple[str, ...] = ()
    camera: str | None = None
    query: RangeQuery = RangeQuery()
    limit: int = 2_000
    fps: float = 30.0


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


class ExportJobs:
    """Own a small pool of bounded export workers for one Viewer session."""

    def __init__(self, document: FSRDocument, *, ttl_s: float = 600.0, max_jobs: int = 2) -> None:
        self._document = document
        self._ttl_s = ttl_s
        self._max_jobs = max_jobs
        self._root = Path(tempfile.mkdtemp(prefix="fastsim-fsr-viewer-jobs-"))
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._closed = False

    def submit(self, request: ExportRequest) -> dict[str, Any]:
        self._validate(request)
        with self._lock:
            self._cleanup_locked()
            if self._closed:
                raise RuntimeError("export jobs are closed")
            active = sum(job.status in {"queued", "running"} for job in self._jobs.values())
            if active >= self._max_jobs:
                raise ViewerLimitError("export worker capacity is exhausted")
            job = _Job(id=uuid.uuid4().hex, request=request, created_at=time.time())
            self._jobs[job.id] = job
            threading.Thread(target=self._run, args=(job,), name=f"fsr-view-export-{job.id[:8]}", daemon=True).start()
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

    def completed_file(self, job_id: str) -> tuple[Path, str]:
        with self._lock:
            job = self._get_locked(job_id)
            if job.status != "completed" or job.output is None:
                raise ValueError("export is not completed")
            return job.output, _content_type(job.request.format)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for job in self._jobs.values():
                job.cancel.set()
        shutil.rmtree(self._root, ignore_errors=True)

    def _run(self, job: _Job) -> None:
        with self._lock:
            if job.cancel.is_set():
                job.status, job.detail, job.finished_at = "cancelled", "cancelled", time.time()
                return
            job.status, job.detail = "running", "preparing export"
        try:
            directory = self._root / job.id
            directory.mkdir(mode=0o700)
            suffix = {"fsr": "fsr", "bundle": "zip", "mp4": "mp4"}[job.request.format]
            staging = directory / f"result.part.{suffix}"
            output = directory / f"result.{suffix}"
            self._write(job, staging)
            if job.cancel.is_set():
                staging.unlink(missing_ok=True)
                with self._lock:
                    job.status, job.detail, job.finished_at = "cancelled", "cancelled", time.time()
                return
            if staging.stat().st_size > self._document.limits.max_export_bytes:
                raise ViewerLimitError("export exceeds the configured byte limit")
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
                job.status, job.error, job.detail, job.finished_at = "failed", str(error), "failed", time.time()

    def _write(self, job: _Job, output: Path) -> None:
        request = job.request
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

    def _validate(self, request: ExportRequest) -> None:
        if request.format not in {"fsr", "bundle", "mp4"}:
            raise ValueError("format must be fsr, bundle or mp4")
        if request.format == "mp4" and not request.camera:
            raise ValueError("MP4 export requires camera")
        if request.format != "mp4" and not request.streams:
            raise ValueError("export requires at least one stream")
        if len(request.streams) > 64 or request.limit < 1 or request.limit > self._document.limits.max_export_records:
            raise ViewerLimitError("export request exceeds bounded limits")

    def _get_locked(self, job_id: str) -> _Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _cleanup_locked(self) -> None:
        cutoff = time.time() - self._ttl_s
        for job_id, job in list(self._jobs.items()):
            if job.status in {"queued", "running"} or job.created_at >= cutoff:
                continue
            if job.output is not None:
                shutil.rmtree(job.output.parent, ignore_errors=True)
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
            "expires_at": job.created_at + self._ttl_s,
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
    return {"fsr": "application/octet-stream", "bundle": "application/zip", "mp4": "video/mp4"}[format_name]


__all__ = ("ExportJobs", "ExportRequest")
