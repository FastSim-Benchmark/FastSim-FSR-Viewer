"""Bounded exports derived from validated typed records."""

from __future__ import annotations

import csv
import errno
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Any

from fastsim_recording_format import NumericFrame, RGBFrame

from .document import FSRDocument
from .errors import ViewerExportError, ViewerLimitError
from .model import RangeQuery
from .portable import to_json_value


def export_jsonl(
    document: FSRDocument,
    stream_id: str,
    output: str | os.PathLike[str],
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    count = 0
    with _AtomicOutput(
        Path(output),
        force=force,
        max_bytes=document.limits.max_export_bytes,
        protected_identity=document.input_identity,
    ) as target:
        for record in document.iter_decoded_range(stream_id, query=query, limit=limit):
            value = {
                "stream_id": record.stream.stream_id,
                "kind": record.kind,
                "record_sequence": record.ref.record_sequence,
                "source_sequence": record.ref.source_sequence,
                "generation": record.ref.generation,
                "tick": record.ref.tick,
                "sim_time_s": record.ref.sim_time_s,
                "metadata": to_json_value(record.metadata),
                "value": to_json_value(record.decoded),
            }
            target.write(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
            count += 1
    return {"format": "jsonl", "stream_id": stream_id, "record_count": count, "output": str(output)}


def export_csv(
    document: FSRDocument,
    stream_id: str,
    output: str | os.PathLike[str],
    *,
    query: RangeQuery | None = None,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    record_count = 0
    row_count = 0
    header = ("record_sequence", "source_sequence", "generation", "tick", "sim_time_s", "path", "value")
    with _AtomicOutput(
        Path(output),
        force=force,
        max_bytes=document.limits.max_export_bytes,
        protected_identity=document.input_identity,
    ) as target:
        target.write(_csv_row(header))
        for record in document.iter_decoded_range(stream_id, query=query, limit=limit):
            record_count += 1
            for path, value in _scalar_rows(record.decoded):
                target.write(
                    _csv_row(
                        (
                            record.ref.record_sequence,
                            record.ref.source_sequence,
                            record.ref.generation,
                            record.ref.tick,
                            record.ref.sim_time_s,
                            path,
                            value,
                        )
                    )
                )
                row_count += 1
    return {
        "format": "csv",
        "stream_id": stream_id,
        "record_count": record_count,
        "row_count": row_count,
        "output": str(output),
    }


def export_png(
    document: FSRDocument,
    camera: str,
    output: str | os.PathLike[str],
    *,
    generation: int,
    tick: int | None = None,
    sim_time_s: float | None = None,
    mode: str = "at_or_before",
    force: bool = False,
) -> dict[str, Any]:
    png, metadata = document.camera_frame(
        camera,
        generation=generation,
        tick=tick,
        sim_time_s=sim_time_s,
        mode=mode,
        compression_level=6,
    )
    with _AtomicOutput(
        Path(output),
        force=force,
        max_bytes=document.limits.max_export_bytes,
        protected_identity=document.input_identity,
    ) as target:
        target.write(png)
    return {"format": "png", "camera": camera, "frame": metadata, "output": str(output)}


def export_mp4(
    document: FSRDocument,
    camera: str,
    output: str | os.PathLike[str],
    *,
    fps: float,
    query: RangeQuery | None = None,
    limit: int | None = None,
    force: bool = False,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    if type(fps) not in {int, float} or not 0 < float(fps) <= 240:
        raise ValueError("fps must be in (0,240]")
    if type(timeout_s) not in {int, float} or not math.isfinite(float(timeout_s)) or not 0 < float(timeout_s) <= 3_600:
        raise ValueError("timeout_s must be finite and in (0,3600]")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ViewerExportError("MP4 export requires an ffmpeg executable on PATH")
    stream_id = document.camera_rgb_stream_id(camera)
    target = _AtomicExternalPath(
        Path(output),
        force=force,
        max_bytes=document.limits.max_export_bytes,
        protected_identity=document.input_identity,
    )
    process: subprocess.Popen[bytes] | None = None
    writer_thread: threading.Thread | None = None
    stderr_thread: threading.Thread | None = None
    writer_errors: list[BaseException] = []
    stderr_errors: list[BaseException] = []
    stderr_tail = bytearray()
    frame_count = 0
    width: int | None = None
    height: int | None = None
    try:
        probe = document.iter_decoded_range(stream_id, query=query, limit=limit)
        try:
            first = next(probe, None)
        finally:
            close_probe = getattr(probe, "close", None)
            if close_probe is not None:
                close_probe()
        if first is None or not isinstance(first.decoded, RGBFrame):
            raise ViewerExportError("selected camera range contains no RGB frames")
        width = first.decoded.width
        height = first.decoded.height
        if width > document.limits.max_image_pixels // height:
            raise ViewerLimitError("camera frame exceeds the Viewer pixel limit")
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{float(fps):.12g}",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(target.staging_path),
        ]
        target.close_descriptor()
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
        stdin = process.stdin
        stderr = process.stderr
        assert stdin is not None and stderr is not None

        def feed_frames() -> None:
            nonlocal frame_count
            try:
                for record in document.iter_decoded_range(stream_id, query=query, limit=limit):
                    frame = record.decoded
                    if not isinstance(frame, RGBFrame) or frame.width != width or frame.height != height:
                        raise ViewerExportError("camera dimensions changed inside one MP4 export")
                    stdin.write(frame.pixels_rgb24)
                    frame_count += 1
            except BaseException as error:
                writer_errors.append(error)
            finally:
                with suppress(OSError):
                    stdin.close()

        def drain_stderr() -> None:
            try:
                while True:
                    chunk = stderr.read(64 << 10)
                    if not chunk:
                        return
                    stderr_tail.extend(chunk)
                    if len(stderr_tail) > 4_096:
                        del stderr_tail[:-4_096]
            except BaseException as error:
                stderr_errors.append(error)
            finally:
                with suppress(OSError):
                    stderr.close()

        writer_thread = threading.Thread(target=feed_frames, name="fsr-view-ffmpeg-input", daemon=False)
        stderr_thread = threading.Thread(target=drain_stderr, name="fsr-view-ffmpeg-stderr", daemon=False)
        writer_thread.start()
        stderr_thread.start()
        try:
            return_code = process.wait(timeout=float(timeout_s))
        except subprocess.TimeoutExpired as error:
            _terminate_process(process)
            _join_workers(writer_thread, stderr_thread)
            raise ViewerExportError(f"ffmpeg exceeded the {float(timeout_s):.3g}s export timeout") from error
        _join_workers(writer_thread, stderr_thread)
        if stderr_errors:
            raise ViewerExportError("failed while reading ffmpeg diagnostics") from stderr_errors[0]
        if return_code != 0:
            message = bytes(stderr_tail).decode("utf-8", errors="replace")
            raise ViewerExportError(f"ffmpeg failed with exit {return_code}: {message}")
        if writer_errors:
            writer_error = writer_errors[0]
            if isinstance(writer_error, ViewerExportError):
                raise writer_error
            raise ViewerExportError("failed while streaming RGB frames to ffmpeg") from writer_error
        target.commit()
    except BaseException:
        if process is not None:
            _terminate_process(process)
        if writer_thread is not None and stderr_thread is not None:
            _join_workers(writer_thread, stderr_thread)
        target.abort()
        raise
    return {
        "format": "mp4",
        "camera": camera,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "fps": float(fps),
        "output": str(output),
    }


class _AtomicOutput:
    def __init__(
        self,
        output: Path,
        *,
        force: bool,
        max_bytes: int,
        protected_identity: tuple[int, int],
    ) -> None:
        self._target = _AtomicExternalPath(
            output,
            force=force,
            max_bytes=max_bytes,
            protected_identity=protected_identity,
        )
        self._port = os.fdopen(self._target.descriptor, "wb", closefd=True)
        self._target.descriptor = -1
        self._bytes = 0
        self._committed = False

    def write(self, payload: bytes) -> None:
        if self._bytes > self._target.max_bytes - len(payload):
            raise ViewerLimitError(f"export exceeds {self._target.max_bytes} bytes")
        self._port.write(payload)
        self._bytes += len(payload)

    def __enter__(self) -> _AtomicOutput:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc, traceback
        if exc_type is not None:
            with suppress(OSError):
                self._port.close()
            self._target.abort()
            return
        try:
            self._port.flush()
            os.fsync(self._port.fileno())
            self._port.close()
            self._target.commit()
            self._committed = True
        except BaseException:
            with suppress(OSError):
                self._port.close()
            self._target.abort()
            raise


class _AtomicExternalPath:
    def __init__(
        self,
        output: Path,
        *,
        force: bool,
        max_bytes: int,
        protected_identity: tuple[int, int],
    ) -> None:
        self._finished = True
        self.descriptor = -1
        if not output.name:
            raise ViewerExportError("export output must name a file")
        parent = output.parent if output.parent != Path("") else Path(".")
        if not parent.is_dir():
            raise ViewerExportError("export parent directory does not exist")
        _reject_protected_target(output, protected_identity)
        descriptor, staging = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".part", dir=parent)
        self.output = output
        self.staging_path = Path(staging)
        self.descriptor = descriptor
        self.force = force
        self.max_bytes = max_bytes
        self.protected_identity = protected_identity
        self._finished = False

    def commit(self) -> None:
        if self._finished:
            return
        if self.descriptor >= 0:
            os.fsync(self.descriptor)
            os.close(self.descriptor)
            self.descriptor = -1
        observed = self.staging_path.stat().st_size
        if observed > self.max_bytes:
            self.abort()
            raise ViewerLimitError(f"export is {observed} bytes; limit is {self.max_bytes}")
        _reject_protected_target(self.output, self.protected_identity)
        if self.force:
            os.replace(self.staging_path, self.output)
        else:
            try:
                os.link(self.staging_path, self.output, follow_symlinks=False)
            except OSError as error:
                if error.errno == errno.EEXIST:
                    raise ViewerExportError(f"export target already exists: {self.output}") from error
                raise
            os.unlink(self.staging_path)
        self._finished = True

    def close_descriptor(self) -> None:
        if self.descriptor >= 0:
            os.close(self.descriptor)
            self.descriptor = -1

    def abort(self) -> None:
        if self._finished:
            return
        if self.descriptor >= 0:
            with suppress(OSError):
                os.close(self.descriptor)
            self.descriptor = -1
        with suppress(OSError):
            os.unlink(self.staging_path)
        self._finished = True

    def __del__(self) -> None:
        self.abort()


def _csv_row(values: tuple[object, ...]) -> bytes:
    buffer = StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerow(values)
    return buffer.getvalue().encode("utf-8")


def _reject_protected_target(path: Path, identity: tuple[int, int]) -> None:
    try:
        metadata = path.stat()
    except FileNotFoundError:
        return
    except OSError as error:
        raise ViewerExportError("cannot validate the export destination") from error
    if (metadata.st_dev, metadata.st_ino) == identity:
        raise ViewerExportError("export destination is the input FSR file")


def _scalar_rows(value: object) -> Iterator[tuple[str, str | int | float | bool | None]]:
    if isinstance(value, NumericFrame):
        for index, numeric_item in enumerate(value.values):
            yield f"values.{index}", numeric_item
        return
    portable = to_json_value(value)
    stack: list[tuple[str, object]] = [("value", portable)]
    while stack:
        path, nested_item = stack.pop()
        if nested_item is None:
            yield path, None
        elif isinstance(nested_item, (str, int, float, bool)):
            yield path, nested_item
        elif isinstance(nested_item, Mapping):
            stack.extend((f"{path}.{key}", nested) for key, nested in reversed(tuple(nested_item.items())))
        elif isinstance(nested_item, list):
            stack.extend((f"{path}.{index}", nested) for index, nested in reversed(tuple(enumerate(nested_item))))
        else:
            yield path, json.dumps(nested_item, sort_keys=True, separators=(",", ":"))


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        if os.name == "posix":
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        else:
            with suppress(OSError):
                process.kill()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired as error:
        with suppress(OSError):
            process.kill()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired as final_error:
            raise ViewerExportError("ffmpeg process could not be reaped") from final_error
        raise ViewerExportError("ffmpeg process required a second forced termination") from error


def _join_workers(writer: threading.Thread, stderr: threading.Thread) -> None:
    writer.join(timeout=5.0)
    stderr.join(timeout=5.0)
    if writer.is_alive() or stderr.is_alive():
        raise ViewerExportError("ffmpeg worker threads did not stop")


__all__ = ("export_csv", "export_jsonl", "export_mp4", "export_png")
