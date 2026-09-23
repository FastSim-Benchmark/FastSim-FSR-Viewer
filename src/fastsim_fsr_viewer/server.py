"""Token-protected loopback HTTP service for the standalone Web application."""

from __future__ import annotations

import hmac
import ipaddress
import json
import secrets
import socket
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO, cast
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .document import FSRDocument
from .errors import ViewerError, ViewerLimitError
from .exporter import export_mp4
from .jobs import ExportJobs, ExportRequest
from .model import RangeQuery
from .portable import to_json_value
from .training.export import preflight_training_export
from .training.registry import TrainingExportOptions, training_format_catalog

_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/api.js": ("api.js", "text/javascript; charset=utf-8"),
    "/assets/export-jobs.js": ("export-jobs.js", "text/javascript; charset=utf-8"),
    "/assets/geometry.js": ("geometry.js", "text/javascript; charset=utf-8"),
    "/assets/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/assets/workbench.css": ("workbench.css", "text/css; charset=utf-8"),
    "/assets/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/assets/favicon.svg": ("favicon.svg", "image/svg+xml"),
}
_HTTP_SPOOL_MEMORY_BYTES = 1 << 20
_HTTP_COPY_CHUNK_BYTES = 128 << 10
_MAX_QUERY_FIELDS = 4_096
_MAX_REQUEST_TARGET_BYTES = 65_536
_CLIENT_IO_TIMEOUT_S = 1.0


class _ServiceClosing(RuntimeError):
    pass


class ViewerService:
    """Own one document, one loopback listener and deterministic shutdown."""

    def __init__(
        self,
        document: FSRDocument,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
    ) -> None:
        if not _is_loopback(host):
            raise ValueError("Viewer HTTP service may bind only to a loopback address")
        if type(port) is not int or not 0 <= port <= 65_535:
            raise ValueError("port must be in [0,65535]")
        effective_token = secrets.token_urlsafe(32) if token is None else token
        if type(effective_token) is not str or len(effective_token) < 32:
            raise ValueError("token must contain at least 32 characters")
        self._document = document
        self._token = effective_token
        self._jobs = ExportJobs(document)
        self._server = _ViewerHTTPServer(
            (host, port), _ViewerHandler, document=document, token=effective_token, jobs=self._jobs
        )
        self._thread: threading.Thread | None = None
        self._serving_thread: threading.Thread | None = None
        self._serve_ready = threading.Event()
        self._state = threading.Condition()
        self._closing = False
        self._closed = False

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        rendered_host = f"[{host}]" if ":" in host else host
        return f"http://{rendered_host}:{port}/#token={quote(self._token, safe='')}"

    def serve_forever(self) -> None:
        with self._state:
            if self._closed or self._closing:
                self._serve_ready.set()
                raise RuntimeError("Viewer service is closed")
            if self._serving_thread is not None:
                raise RuntimeError("Viewer service is already serving")
            self._serving_thread = threading.current_thread()
            self._serve_ready.set()
        try:
            self._server.serve_forever(poll_interval=0.05)
        finally:
            self.close()

    def start(self) -> None:
        with self._state:
            if self._closed or self._closing:
                raise RuntimeError("Viewer service is closed")
            if self._thread is not None or self._serving_thread is not None:
                raise RuntimeError("Viewer service is already started")
            self._thread = threading.Thread(target=self.serve_forever, name="fsr-view-loopback", daemon=False)
            self._thread.start()
        if not self._serve_ready.wait(timeout=5.0):
            raise RuntimeError("Viewer service thread did not become ready")

    def close(self) -> None:
        current = threading.current_thread()
        while True:
            with self._state:
                if self._closed:
                    return
                if self._closing:
                    # An external closer waits for the serve thread. The serve
                    # thread must leave its finally block so join can finish.
                    if current is self._serving_thread:
                        return
                    self._state.wait_for(lambda: self._closed or not self._closing)
                    if self._closed:
                        return
                    # A prior bounded close attempt failed (for example, an export
                    # worker exceeded its join timeout). Take ownership and retry.
                    continue
                self._closing = True
                serving_thread = self._serving_thread or self._thread
                break

        first_error: BaseException | None = None
        jobs_closed = False
        try:
            self._server.begin_close()
            if serving_thread is not None and serving_thread is not current:
                self._server.shutdown()
            try:
                # ThreadingMixIn joins all non-daemon request threads here. The
                # document remains open until every accepted handler is drained.
                self._server.server_close()
                self._server.wait_for_requests()
            except BaseException as error:
                first_error = error
            try:
                self._jobs.close()
                jobs_closed = True
            except BaseException as error:
                if first_error is None:
                    first_error = error
            if jobs_closed:
                try:
                    self._document.close()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
            if serving_thread is not None and serving_thread is not current:
                serving_thread.join(timeout=5.0)
                if serving_thread.is_alive() and first_error is None:
                    first_error = RuntimeError("Viewer serve thread did not stop")
        finally:
            with self._state:
                # Do not claim final closure while an export worker still owns the
                # document. A later close() call must be able to retry cleanup.
                self._closed = jobs_closed and self._document.closed
                self._closing = False
                self._state.notify_all()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> ViewerService:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback
        self.close()


class _ViewerHTTPServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True
    allow_reuse_address = False

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        document: FSRDocument,
        token: str,
        jobs: ExportJobs,
    ) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        self.document = document
        self.token = token
        self.jobs = jobs
        self._request_state = threading.Condition()
        self._accepting_requests = True
        self._active_requests = 0
        super().__init__(address, handler)

    @contextmanager
    def request_scope(self) -> Iterator[None]:
        with self._request_state:
            if not self._accepting_requests:
                raise _ServiceClosing("Viewer service is closing")
            self._active_requests += 1
        try:
            yield
        finally:
            with self._request_state:
                self._active_requests -= 1
                if self._active_requests == 0:
                    self._request_state.notify_all()

    def begin_close(self) -> None:
        with self._request_state:
            self._accepting_requests = False

    def wait_for_requests(self) -> None:
        with self._request_state:
            while self._active_requests:
                self._request_state.wait()


class _ViewerHandler(BaseHTTPRequestHandler):
    server: _ViewerHTTPServer
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(_CLIENT_IO_TIMEOUT_S)

    def handle(self) -> None:
        with suppress(BrokenPipeError, ConnectionResetError, TimeoutError):
            super().handle()

    def finish(self) -> None:
        with suppress(BrokenPipeError, ConnectionResetError, TimeoutError):
            super().finish()

    def do_GET(self) -> None:  # noqa: N802
        try:
            with self.server.request_scope():
                self._do_get()
        except _ServiceClosing:
            self._safe_error(HTTPStatus.SERVICE_UNAVAILABLE, "SERVICE_CLOSING", "Viewer service is closing")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except TimeoutError:
            self.close_connection = True
            self._safe_error(HTTPStatus.REQUEST_TIMEOUT, "REQUEST_TIMEOUT", "client I/O timed out")

    def _do_get(self) -> None:
        try:
            if not self._valid_host():
                self._error(HTTPStatus.BAD_REQUEST, "INVALID_HOST", "Host header differs from the loopback listener")
                return
            if len(self.path.encode("utf-8", errors="replace")) > _MAX_REQUEST_TARGET_BYTES:
                raise ValueError("request target exceeds the Viewer limit")
            parsed = urlsplit(self.path)
            asset = _ASSETS.get(parsed.path)
            if asset is not None:
                self._asset(*asset)
                return
            if not parsed.path.startswith("/api/v1/"):
                self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "resource does not exist")
                return
            if not self._authorized():
                self._error(HTTPStatus.UNAUTHORIZED, "UNAUTHORIZED", "a valid Viewer session token is required")
                return
            query = parse_qs(
                parsed.query,
                keep_blank_values=False,
                strict_parsing=False,
                max_num_fields=_MAX_QUERY_FIELDS,
            )
            self._api_get(parsed.path, query)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "requested stream, record or frame does not exist")
        except (ValueError, ViewerLimitError) as error:
            self._error(HTTPStatus.BAD_REQUEST, "INVALID_REQUEST", str(error))
        except ViewerError as error:
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, "VIEWER_ERROR", str(error))

    def do_POST(self) -> None:  # noqa: N802
        try:
            with self.server.request_scope():
                self._do_post()
        except _ServiceClosing:
            self._safe_error(HTTPStatus.SERVICE_UNAVAILABLE, "SERVICE_CLOSING", "Viewer service is closing")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except TimeoutError:
            self.close_connection = True
            self._safe_error(HTTPStatus.REQUEST_TIMEOUT, "REQUEST_TIMEOUT", "request body timed out")

    def _do_post(self) -> None:
        if not self._valid_host():
            self._error(HTTPStatus.BAD_REQUEST, "INVALID_HOST", "Host header differs from the loopback listener")
            return
        if not self._authorized():
            self._error(HTTPStatus.UNAUTHORIZED, "UNAUTHORIZED", "a valid Viewer session token is required")
            return
        parsed = urlsplit(self.path)
        length = self.headers.get("Content-Length", "0")
        try:
            size = int(length)
        except ValueError:
            self._error(HTTPStatus.BAD_REQUEST, "INVALID_REQUEST", "Content-Length is invalid")
            return
        if size < 0 or size > self.server.document.limits.max_request_bytes:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "REQUEST_TOO_LARGE", "request body exceeds the limit")
            return
        body = b""
        if size:
            body = self.rfile.read(size)
            if len(body) != size:
                self.close_connection = True
                self._error(HTTPStatus.BAD_REQUEST, "INCOMPLETE_BODY", "request body ended before Content-Length")
                return
        if parsed.path == "/api/v1/export-jobs":
            try:
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, Mapping):
                    raise ValueError("job body must be a JSON object")
                streams = payload.get("streams", [])
                if not isinstance(streams, list) or not all(isinstance(item, str) for item in streams):
                    raise ValueError("streams must be a string array")
                cameras = payload.get("cameras", [])
                if not isinstance(cameras, list) or not all(isinstance(item, str) and item for item in cameras):
                    raise ValueError("cameras must be a non-empty string array")
                request = ExportRequest(
                    format=_string(payload, "format"),
                    streams=tuple(streams),
                    camera=_optional_payload_string(payload, "camera"),
                    query=_payload_range(payload),
                    limit=_payload_integer(payload, "limit", 2_000, 1),
                    fps=_payload_float(payload, "fps", 30.0, 0.000_001),
                    cameras=tuple(cameras),
                    dataset_name=_payload_string(payload, "dataset_name", "fastsim_dataset"),
                    task=_optional_payload_string(payload, "task"),
                    robot_type=_optional_payload_string(payload, "robot_type"),
                    action_encoding=_payload_string(payload, "action_encoding", "format-default"),
                    invalid_action_policy=_payload_string(payload, "invalid_action_policy", "bootstrap-hold"),
                    include_cameras=_payload_boolean(payload, "include_cameras", True),
                )
                self._json(HTTPStatus.ACCEPTED, self.server.jobs.submit(request))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, ViewerLimitError) as error:
                self._error(HTTPStatus.BAD_REQUEST, "INVALID_REQUEST", str(error))
            except ViewerError as error:
                self._error(HTTPStatus.UNPROCESSABLE_ENTITY, "EXPORT_PREFLIGHT_FAILED", str(error))
            return
        if parsed.path == "/api/v1/training-preflight":
            try:
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, Mapping):
                    raise ValueError("preflight body must be a JSON object")
                cameras = payload.get("cameras", [])
                if not isinstance(cameras, list) or not all(isinstance(item, str) and item for item in cameras):
                    raise ValueError("cameras must be a non-empty string array")
                options = TrainingExportOptions(
                    dataset_name=_payload_string(payload, "dataset_name", "fastsim_dataset"),
                    cameras=tuple(cameras),
                    task=_optional_payload_string(payload, "task"),
                    robot_type=_optional_payload_string(payload, "robot_type"),
                    action_encoding=_payload_string(payload, "action_encoding", "format-default"),  # type: ignore[arg-type]
                    invalid_action_policy=_payload_string(payload, "invalid_action_policy", "bootstrap-hold"),  # type: ignore[arg-type]
                    include_cameras=_payload_boolean(payload, "include_cameras", True),
                )
                self._json(
                    HTTPStatus.OK,
                    preflight_training_export(
                        self.server.document,
                        _string(payload, "format"),
                        query=_payload_range(payload),
                        limit=_payload_integer(payload, "limit", 2_000, 1),
                        options=options,
                    ),
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, ViewerError) as error:
                self._error(HTTPStatus.BAD_REQUEST, "INVALID_REQUEST", str(error))
            return
        if parsed.path.startswith("/api/v1/export-jobs/") and parsed.path.endswith("/cancel"):
            job_id = parsed.path.removeprefix("/api/v1/export-jobs/").removesuffix("/cancel").strip("/")
            try:
                self._json(HTTPStatus.OK, self.server.jobs.cancel(job_id))
            except KeyError:
                self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "export job does not exist")
            return
        if parsed.path != "/api/v1/shutdown":
            self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "resource does not exist")
            return
        self._json(HTTPStatus.ACCEPTED, {"status": "closing"})
        threading.Thread(target=self.server.shutdown, name="fsr-view-shutdown", daemon=False).start()

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _api_get(self, path: str, values: Mapping[str, list[str]]) -> None:
        document = self.server.document
        if path == "/api/v1/health":
            self._json(HTTPStatus.OK, {"status": "ok", "document": document.name})
            return
        if path == "/api/v1/inspect":
            self._json(HTTPStatus.OK, document.inspect(gap_detail_limit=_integer(values, "gap_limit", 100, 0)))
            return
        if path == "/api/v1/streams":
            self._json(HTTPStatus.OK, {"streams": document.stream_summaries()})
            return
        if path == "/api/v1/cameras":
            self._json(HTTPStatus.OK, {"cameras": document.camera_summaries()})
            return
        if path == "/api/v1/geometry":
            self._json(HTTPStatus.OK, document.geometry_summary())
            return
        if path == "/api/v1/geometry/index":
            self._json(HTTPStatus.OK, document.geometry_index())
            return
        if path == "/api/v1/geometry/frame":
            self._json(
                HTTPStatus.OK,
                document.geometry_frame(
                    generation=_integer(values, "generation", None, 0),
                    tick=_integer(values, "tick", None, 0),
                ),
            )
            return
        if path.startswith("/api/v1/geometry/assets/"):
            asset_id = unquote(path.removeprefix("/api/v1/geometry/assets/"))
            payload, attributes = document.geometry_asset(asset_id)
            self._bytes(
                HTTPStatus.OK,
                payload,
                "application/vnd.fastsim.geometry-resource",
                extra_headers={
                    "X-FSR-Geometry-Asset": asset_id,
                    "X-FSR-Raw-Length": str(attributes["raw_length"]),
                },
                cache="private, max-age=31536000, immutable",
            )
            return
        if path == "/api/v1/workspace":
            self._json(HTTPStatus.OK, document.workspace_metadata())
            return
        if path == "/api/v1/export-formats":
            self._json(
                HTTPStatus.OK,
                {"schema": "fastsim-fsr-viewer-export-formats/1", "training": training_format_catalog()},
            )
            return
        if path == "/api/v1/entity-state":
            self._json(
                HTTPStatus.OK,
                document.entity_state(
                    _required(values, "entity"),
                    generation=_integer(values, "generation", None, 0),
                    tick=_integer(values, "tick", None, 0),
                    limit=_integer(values, "limit", 64, 1),
                ),
            )
            return
        if path == "/api/v1/timeline":
            self._json(
                HTTPStatus.OK,
                document.timeline(
                    stream_ids=_many(values, "stream"),
                    kinds=_many(values, "kind"),
                    query=_range(values),
                    limit=_integer(values, "limit", 500, 1),
                    include_gaps=_boolean(values, "include_gaps", True),
                ),
            )
            return
        if path == "/api/v1/timeline-overview":
            self._json(
                HTTPStatus.OK,
                document.timeline_overview(
                    stream_ids=_many(values, "stream"),
                    kinds=_many(values, "kind"),
                    query=_range(values),
                    points_per_stream=_integer(values, "points_per_stream", 512, 2),
                    include_gaps=_boolean(values, "include_gaps", True),
                ),
            )
            return
        if path == "/api/v1/record":
            self._json(
                HTTPStatus.OK,
                document.record(
                    _required(values, "stream"),
                    _integer(values, "sequence", None, 1),
                    include_binary=False,
                ),
            )
            return
        if path == "/api/v1/series":
            self._json(
                HTTPStatus.OK,
                document.numeric_series(
                    _required(values, "stream"),
                    field=_optional(values, "field"),
                    query=_range(values),
                    limit=_integer(values, "limit", 2_000, 1),
                    pixels=_optional_integer(values, "pixels", 16),
                ),
            )
            return
        if path == "/api/v1/current-values":
            self._json(
                HTTPStatus.OK,
                document.current_values(
                    _many(values, "stream") or (),
                    query=_range(values),
                ),
            )
            return
        if path == "/api/v1/joint-comparison":
            self._json(
                HTTPStatus.OK,
                document.joint_comparison(
                    _required(values, "entity"),
                    _required(values, "axis"),
                    query=_range(values),
                    limit=_integer(values, "limit", 2_000, 1),
                    pixels=_optional_integer(values, "pixels", 16),
                ),
            )
            return
        if path == "/api/v1/frame":
            image_format = _optional(values, "format") or "native"
            if image_format not in {"native", "png"}:
                raise ValueError("frame format must be native or png")
            png, metadata = document.camera_frame(
                _required(values, "camera"),
                generation=_integer(values, "generation", None, 0),
                tick=_optional_integer(values, "tick", 0),
                sim_time_s=_optional_float(values, "time", 0.0),
                mode=_optional(values, "mode") or "at_or_before",
                native_encoding=image_format == "native",
                max_width=_optional_integer(values, "max_width", 1),
                jpeg_quality=_integer(values, "jpeg_quality", 75, 1),
            )
            encoding_tag = metadata.get("encoding_tag", "-jpeg" if metadata.get("content_type") == "image/jpeg" else "")
            frame_headers = {
                "X-FSR-Record-Sequence": str(metadata["record_sequence"]),
                "X-FSR-Generation": str(metadata["generation"]),
                "X-FSR-Tick": str(metadata["tick"]),
                "ETag": f'"fsr-frame-{metadata["record_sequence"]}{encoding_tag}"',
            }
            if "width" in metadata:
                frame_headers["X-FSR-Image-Width"] = str(metadata["width"])
                frame_headers["X-FSR-Image-Height"] = str(metadata["height"])
            if metadata.get("sim_time_s") is not None:
                frame_headers["X-FSR-Sim-Time"] = str(metadata["sim_time_s"])
            self._bytes(
                HTTPStatus.OK,
                png,
                metadata.get("content_type", "image/png"),
                extra_headers=frame_headers,
                cache="private, max-age=31536000, immutable",
            )
            return
        if path == "/api/v1/calibration":
            self._json(
                HTTPStatus.OK,
                document.camera_calibration(
                    _required(values, "camera"),
                    generation=_integer(values, "generation", None, 0),
                    tick=_integer(values, "tick", None, 0),
                ),
            )
            return
        if path == "/api/v1/export":
            self._download(values)
            return
        if path.startswith("/api/v1/export-jobs/"):
            suffix = path.removeprefix("/api/v1/export-jobs/")
            if suffix.endswith("/download"):
                job_id = suffix.removesuffix("/download").strip("/")
                response_limit = self.server.document.limits.max_export_bytes
                with self.server.jobs.completed_file(job_id) as (export_port, size, content_type, filename):
                    if size > response_limit:
                        raise ViewerLimitError("export job exceeds the configured export byte limit")
                    self._stream(
                        HTTPStatus.OK,
                        export_port,
                        size,
                        content_type,
                        extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
                    )
                return
            self._json(HTTPStatus.OK, self.server.jobs.status(suffix))
            return
        self._error(HTTPStatus.NOT_FOUND, "NOT_FOUND", "API route does not exist")

    def _download(self, values: Mapping[str, list[str]]) -> None:
        format_name = _required(values, "format")
        limit = _integer(values, "limit", 2_000, 1)
        response_limit = min(
            self.server.document.limits.max_export_bytes,
            self.server.document.limits.max_http_response_bytes,
        )
        if format_name == "mp4":
            camera = _required(values, "camera")
            safe_camera = "".join(
                character if character.isalnum() or character in "-_" else "_" for character in camera
            )
            with tempfile.TemporaryDirectory(prefix="fastsim-fsr-viewer-") as directory:
                output = Path(directory) / f"{safe_camera}.mp4"
                export_mp4(
                    self.server.document,
                    camera,
                    output,
                    fps=_optional_float(values, "fps", 0.000_001) or 30.0,
                    query=_range(values),
                    limit=limit,
                    timeout_s=_optional_float(values, "timeout", 0.000_001) or 120.0,
                )
                with output.open("rb") as payload:
                    size = output.stat().st_size
                    if size > response_limit:
                        raise ViewerLimitError("MP4 export exceeds the configured HTTP response limit")
                    self._stream(
                        HTTPStatus.OK,
                        payload,
                        size,
                        "video/mp4",
                        extra_headers={"Content-Disposition": f'attachment; filename="{safe_camera}.mp4"'},
                    )
            return
        stream_id = _required(values, "stream")
        content_type: str
        suffix: str
        with tempfile.SpooledTemporaryFile(max_size=_HTTP_SPOOL_MEMORY_BYTES, mode="w+b") as payload:
            binary_payload = cast(BinaryIO, payload)
            size = 0
            if format_name == "jsonl":
                content_type = "application/x-ndjson; charset=utf-8"
                suffix = "jsonl"
                for record in self.server.document.iter_decoded_range(
                    stream_id,
                    query=_range(values),
                    limit=limit,
                ):
                    encoded = (
                        json.dumps(
                            {
                                "stream_id": record.stream.stream_id,
                                "kind": record.kind,
                                "record_sequence": record.ref.record_sequence,
                                "source_sequence": record.ref.source_sequence,
                                "generation": record.ref.generation,
                                "tick": record.ref.tick,
                                "sim_time_s": record.ref.sim_time_s,
                                "metadata": to_json_value(record.metadata),
                                "value": to_json_value(record.decoded),
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        + b"\n"
                    )
                    size = _spool_write(binary_payload, encoded, size=size, limit=response_limit)
            elif format_name == "csv":
                content_type = "text/csv; charset=utf-8"
                suffix = "csv"
                size = _spool_write(
                    binary_payload,
                    b"record_sequence,source_sequence,generation,tick,sim_time_s,value_json\n",
                    size=size,
                    limit=response_limit,
                )
                for record in self.server.document.iter_decoded_range(
                    stream_id,
                    query=_range(values),
                    limit=limit,
                ):
                    encoded_value = json.dumps(
                        to_json_value(record.decoded), sort_keys=True, separators=(",", ":")
                    ).replace('"', '""')
                    encoded = (
                        f"{record.ref.record_sequence},{record.ref.source_sequence},{record.ref.generation},"
                        f'{record.ref.tick},{record.ref.sim_time_s},"{encoded_value}"\n'
                    ).encode()
                    size = _spool_write(binary_payload, encoded, size=size, limit=response_limit)
            else:
                raise ValueError("format must be jsonl or csv")
            binary_payload.seek(0)
            safe_stream = "".join(
                character if character.isalnum() or character in "-_" else "_" for character in stream_id
            )
            self._stream(
                HTTPStatus.OK,
                binary_payload,
                size,
                content_type,
                extra_headers={"Content-Disposition": f'attachment; filename="{safe_stream}.{suffix}"'},
            )

    def _authorized(self) -> bool:
        supplied = self.headers.get("X-FSR-Viewer-Token", "")
        return hmac.compare_digest(supplied, self.server.token)

    def _valid_host(self) -> bool:
        host = self.headers.get("Host", "")
        if not host or any(character in host for character in "\r\n/@\\"):
            return False
        listener, port = self.server.server_address[:2]
        normalized = str(ipaddress.ip_address(str(listener)))
        expected = f"[{normalized}]:{port}" if ":" in normalized else f"{normalized}:{port}"
        allowed = {expected.lower()}
        if normalized in {"127.0.0.1", "::1"}:
            allowed.add(f"localhost:{port}")
        return host.lower() in allowed

    def _asset(self, name: str, content_type: str) -> None:
        payload = files("fastsim_fsr_viewer").joinpath("static", name).read_bytes()
        self._bytes(HTTPStatus.OK, payload, content_type, cache="no-store")

    def _json(self, status: HTTPStatus, value: object) -> None:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._bytes(status, payload, "application/json; charset=utf-8")

    def _error(self, status: HTTPStatus, code: str, message: str) -> None:
        self._json(status, {"error": {"code": code, "message": message}})

    def _safe_error(self, status: HTTPStatus, code: str, message: str) -> None:
        with suppress(BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            self._error(status, code, message)

    def _bytes(
        self,
        status: HTTPStatus,
        payload: bytes,
        content_type: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        cache: str = "no-store",
    ) -> None:
        if len(payload) > self.server.document.limits.max_http_response_bytes:
            raise ViewerLimitError("HTTP response exceeds the configured byte limit")
        self._response_headers(status, len(payload), content_type, extra_headers=extra_headers, cache=cache)
        self.wfile.write(payload)

    def _stream(
        self,
        status: HTTPStatus,
        payload: BinaryIO,
        size: int,
        content_type: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._response_headers(status, size, content_type, extra_headers=extra_headers, cache="no-store")
        while True:
            chunk = payload.read(_HTTP_COPY_CHUNK_BYTES)
            if not chunk:
                break
            self.wfile.write(chunk)

    def _response_headers(
        self,
        status: HTTPStatus,
        size: int,
        content_type: str,
        *,
        extra_headers: Mapping[str, str] | None,
        cache: str,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Connection", "close")
        self.close_connection = True
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()


def _spool_write(port: BinaryIO, payload: bytes, *, size: int, limit: int) -> int:
    if size > limit - len(payload):
        raise ViewerLimitError("download exceeds the configured HTTP response byte limit")
    port.write(payload)
    return size + len(payload)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _optional(values: Mapping[str, list[str]], key: str) -> str | None:
    items = values.get(key)
    if not items:
        return None
    if len(items) != 1:
        raise ValueError(f"{key} must appear once")
    return items[0]


def _required(values: Mapping[str, list[str]], key: str) -> str:
    value = _optional(values, key)
    if value is None or not value:
        raise ValueError(f"{key} is required")
    return value


def _many(values: Mapping[str, list[str]], key: str) -> tuple[str, ...] | None:
    items = values.get(key)
    return None if not items else tuple(items)


def _integer(values: Mapping[str, list[str]], key: str, default: int | None, minimum: int) -> int:
    raw = _optional(values, key)
    if raw is None:
        if default is None:
            raise ValueError(f"{key} is required")
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{key} must be an integer") from error
    if value < minimum:
        raise ValueError(f"{key} must be at least {minimum}")
    return value


def _optional_integer(values: Mapping[str, list[str]], key: str, minimum: int) -> int | None:
    return None if _optional(values, key) is None else _integer(values, key, None, minimum)


def _optional_float(values: Mapping[str, list[str]], key: str, minimum: float) -> float | None:
    raw = _optional(values, key)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{key} must be a number") from error
    if value < minimum or value == float("inf") or value != value:
        raise ValueError(f"{key} must be a finite number at least {minimum}")
    return value


def _string(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} is required")
    return value


def _optional_payload_string(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _payload_string(payload: Mapping[str, object], key: str, default: str) -> str:
    value = payload.get(key, default)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _payload_integer(payload: Mapping[str, object], key: str, default: int, minimum: int) -> int:
    value = payload.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer at least {minimum}")
    return value


def _payload_float(payload: Mapping[str, object], key: str, default: float, minimum: float) -> float:
    value = payload.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    number = float(value)
    if number < minimum or number == float("inf") or number != number:
        raise ValueError(f"{key} must be finite and at least {minimum}")
    return number


def _payload_boolean(payload: Mapping[str, object], key: str, default: bool) -> bool:
    value = payload.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def _payload_range(payload: Mapping[str, object]) -> RangeQuery:
    allowed = {
        "generation",
        "start_tick",
        "end_tick",
        "start_time",
        "end_time",
        "start_sequence",
        "end_sequence",
    }
    values = {key: [str(value)] for key, value in payload.items() if key in allowed}
    return _range(values)


def _boolean(values: Mapping[str, list[str]], key: str, default: bool) -> bool:
    raw = _optional(values, key)
    if raw is None:
        return default
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(f"{key} must be true or false")


def _range(values: Mapping[str, list[str]]) -> RangeQuery:
    return RangeQuery(
        generation=_optional_integer(values, "generation", 0),
        start_tick=_optional_integer(values, "start_tick", 0),
        end_tick=_optional_integer(values, "end_tick", 0),
        start_sim_time_s=_optional_float(values, "start_time", 0.0),
        end_sim_time_s=_optional_float(values, "end_time", 0.0),
        start_record_sequence=_optional_integer(values, "start_sequence", 0),
        end_record_sequence=_optional_integer(values, "end_sequence", 0),
        after_record_sequence=_optional_integer(values, "after", 0),
    )


__all__ = ("ViewerService",)
