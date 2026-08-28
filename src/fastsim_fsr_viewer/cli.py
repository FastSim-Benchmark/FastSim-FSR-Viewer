"""Command-line entry point for inspect, serve, export and desktop integration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

from . import __version__
from .cache import PreparedFrameCache
from .document import FSRDocument
from .errors import ViewerError, ViewerStateError
from .exporter import export_csv, export_jsonl, export_mp4, export_png
from .model import RangeQuery, ViewerLimits
from .server import ViewerService
from .training.export import export_training_archive, preflight_training_export, write_training_dataset
from .training.registry import TrainingExportOptions, training_format_catalog, training_format_descriptors


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0].lower().endswith(".fsr"):
        arguments.insert(0, "serve")
    parser = _parser(_invoked_program() if argv is None else "fsr_viewer")
    parsed = parser.parse_args(arguments)
    if parsed.command is None:
        parser.print_help()
        return 0
    try:
        return int(parsed.handler(parsed))
    except (ViewerError, KeyError, ValueError, FileExistsError) as error:
        print(f"fsr-view: {error}", file=sys.stderr)
        return 2


def _parser(prog: str = "fsr_viewer") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Validate and inspect a FastSim .fsr recording without a simulator.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    inspect = commands.add_parser("inspect", help="validate a recording and print its manifest, streams and integrity")
    inspect.add_argument("file", type=Path)
    inspect.add_argument("--json", action="store_true", help="emit the complete machine-readable summary")
    inspect.add_argument("--gap-limit", type=int, default=100)
    _file_limit(inspect)
    inspect.set_defaults(handler=_inspect)

    serve = commands.add_parser("serve", help="open the independent local Web viewer")
    serve.add_argument("file", type=Path)
    serve.add_argument("--host", default="127.0.0.1", help="loopback address only")
    serve.add_argument("--port", type=int, default=0, help="0 chooses an available port")
    serve.add_argument("--no-browser", action="store_true")
    serve.add_argument("--cache-dir", type=Path, help="prepared-frame cache directory (defaults to XDG cache)")
    serve.add_argument("--rebuild-cache", action="store_true", help="discard and rebuild this FSR's prepared frames")
    serve.add_argument(
        "--no-prepare-cache",
        action="store_true",
        help="skip startup preparation (advanced; interactive frame reads may be slower)",
    )
    serve.add_argument("--cache-workers", type=int, default=4, help="PNG preparation workers, from 1 to 32")
    serve.add_argument(
        "--cache-max-bytes",
        type=int,
        default=32 << 30,
        help="hard maximum for the current prepared namespace and retained cache",
    )
    _file_limit(serve)
    serve.set_defaults(handler=_serve)

    export = commands.add_parser("export", help="export a bounded stream range or camera frame")
    export.add_argument("file", type=Path)
    export.add_argument("--format", required=True, choices=("jsonl", "csv", "png", "mp4"))
    export.add_argument("--stream", help="stream ID for JSONL or CSV")
    export.add_argument("--camera", help="camera alias for PNG or MP4")
    export.add_argument("--output", required=True, type=Path)
    export.add_argument("--force", action="store_true", help="replace an existing explicitly named output")
    export.add_argument("--generation", type=int)
    export.add_argument("--start-tick", type=int)
    export.add_argument("--end-tick", type=int)
    export.add_argument("--start-time", type=float)
    export.add_argument("--end-time", type=float)
    export.add_argument("--tick", type=int, help="single frame tick for PNG")
    export.add_argument("--time", type=float, help="single frame simulation time for PNG")
    export.add_argument("--limit", type=int)
    export.add_argument("--fps", type=float, default=30.0, help="MP4 output frame rate")
    export.add_argument("--timeout", type=float, default=120.0, help="MP4 encoder timeout in seconds")
    _file_limit(export)
    export.set_defaults(handler=_export)

    training = commands.add_parser(
        "export-training",
        help="export aligned episodes in a standard robot-learning dataset format",
    )
    training.add_argument("file", type=Path)
    training.add_argument(
        "--format",
        required=True,
        choices=tuple(descriptor.id for descriptor in training_format_descriptors()),
    )
    training.add_argument("--output", type=Path, help="native directory, or a .zip archive")
    training.add_argument("--dataset-name", default="fastsim_dataset")
    training.add_argument(
        "--camera",
        action="append",
        default=[],
        help="RGB camera to include; repeat to select several",
    )
    training.add_argument(
        "--no-cameras",
        action="store_true",
        help="export only numeric state/action data even when the FSR contains cameras",
    )
    training.add_argument("--task", help="optional language task supplied by the dataset author")
    training.add_argument("--robot-type", help="optional robot type metadata")
    training.add_argument(
        "--action-encoding",
        choices=("format-default", "physical", "minmax"),
        default="format-default",
        help="preserve physical units or explicitly normalize actions",
    )
    training.add_argument(
        "--invalid-action-policy",
        choices=("bootstrap-hold", "reject"),
        default="bootstrap-hold",
        help="retain reconstructed bootstrap/hold actions with validity bits, or reject them",
    )
    training.add_argument("--generation", type=int)
    training.add_argument("--start-tick", type=int)
    training.add_argument("--end-tick", type=int)
    training.add_argument("--start-time", type=float)
    training.add_argument("--end-time", type=float)
    training.add_argument("--limit", type=int)
    training.add_argument("--preflight-only", action="store_true", help="report available semantics without writing")
    training.add_argument("--force", action="store_true", help="replace the explicitly named output")
    _file_limit(training)
    training.set_defaults(handler=_export_training)

    formats = commands.add_parser("training-formats", help="list robot-learning export formats and dependencies")
    formats.add_argument("--json", action="store_true")
    formats.set_defaults(handler=_training_formats)

    desktop = commands.add_parser("desktop", help="install the Linux .fsr desktop association for the current user")
    desktop.add_argument("action", choices=("install",))
    desktop.set_defaults(handler=_desktop)
    return parser


def _invoked_program() -> str:
    name = Path(sys.argv[0]).name
    if name in {"fsr_viewer", "fsr-view", "fastsim-fsr-view"}:
        return name
    return "fsr_viewer"


def _file_limit(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-file-bytes", type=int, default=1 << 40)


def _limits(parsed: argparse.Namespace) -> ViewerLimits:
    return ViewerLimits(max_file_bytes=parsed.max_file_bytes)


def _inspect(parsed: argparse.Namespace) -> int:
    with FSRDocument.open(parsed.file, limits=_limits(parsed)) as document:
        result = document.inspect(gap_detail_limit=parsed.gap_limit)
    if parsed.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    integrity = result["integrity"]
    counts = result["counts"]
    print(f"{result['file']['name']}  {result['file']['size_bytes']} bytes")
    print(
        f"integrity={integrity['primary_integrity']}  profile={integrity['integrity_profile']}  "
        f"binary={'.'.join(str(part) for part in integrity['binary_version'])}  "
        "validated=true  "
        f"command_replayable={str(integrity['command_replayable']).lower()}"
    )
    print(
        f"records={counts['records']}  streams={counts['streams']}  gaps={counts['gaps']}  "
        f"completion={integrity['completion']}"
    )
    for stream in result["streams"]:
        print(
            f"{stream['stream_id']}  kind={stream['kind']}  records={stream['record_count']}  "
            f"gaps={stream['gap_count']}  codec={stream['payload_codec']}"
        )
    return 0


def _serve(parsed: argparse.Namespace) -> int:
    if not 1 <= parsed.cache_workers <= 32:
        raise ValueError("--cache-workers must be in [1,32]")
    if parsed.cache_max_bytes < 0:
        raise ValueError("--cache-max-bytes must be non-negative")
    print(f"Validating FSR: {parsed.file}", flush=True)
    validation_started = time.perf_counter()
    document = FSRDocument.open(parsed.file, limits=_limits(parsed))
    validation_s = time.perf_counter() - validation_started
    service: ViewerService | None = None
    try:
        print(f"Validated FSR in {validation_s:.2f}s", flush=True)
        if not parsed.no_prepare_cache:
            cache = PreparedFrameCache(parsed.cache_dir)
            preparation_started = time.perf_counter()
            last_percent = -5

            def progress(completed: int, total: int, stage: str) -> None:
                nonlocal last_percent
                percent = 100 if total == 0 else int(completed * 100 / total)
                if stage in {"reused", "complete"} or percent >= last_percent + 5:
                    print(f"Preparing camera cache: {completed}/{total} ({percent}%)", flush=True)
                    last_percent = percent

            report = document.prepare_frame_cache(
                cache,
                rebuild=parsed.rebuild_cache,
                workers=parsed.cache_workers,
                max_namespace_bytes=parsed.cache_max_bytes,
                progress=progress,
            )
            preparation_s = time.perf_counter() - preparation_started
            cache.cleanup(parsed.cache_max_bytes, protected_file_sha256=document.file_sha256)
            disposition = "reused" if report["reused"] else f"generated {report['generated_entries']} frames"
            print(
                f"Camera cache {disposition} in {preparation_s:.2f}s: {report['cache_root']}",
                flush=True,
            )
        service = ViewerService(document, host=parsed.host, port=parsed.port)
        print(f"FSR Viewer: {service.url}", flush=True)
        if not parsed.no_browser:
            webbrowser.open(service.url, new=2, autoraise=True)
        service.serve_forever()
    except BaseException:
        if service is None:
            document.close()
        else:
            service.close()
        raise
    return 0


def _export(parsed: argparse.Namespace) -> int:
    query = RangeQuery(
        generation=parsed.generation,
        start_tick=parsed.start_tick,
        end_tick=parsed.end_tick,
        start_sim_time_s=parsed.start_time,
        end_sim_time_s=parsed.end_time,
    )
    with FSRDocument.open(parsed.file, limits=_limits(parsed)) as document:
        if parsed.format == "jsonl":
            result = export_jsonl(
                document,
                _needed(parsed.stream, "--stream is required for JSONL export"),
                parsed.output,
                query=query,
                limit=parsed.limit,
                force=parsed.force,
            )
        elif parsed.format == "csv":
            result = export_csv(
                document,
                _needed(parsed.stream, "--stream is required for CSV export"),
                parsed.output,
                query=query,
                limit=parsed.limit,
                force=parsed.force,
            )
        elif parsed.format == "png":
            if parsed.generation is None:
                raise ValueError("--generation is required for PNG export")
            result = export_png(
                document,
                _needed(parsed.camera, "--camera is required for PNG export"),
                parsed.output,
                generation=parsed.generation,
                tick=parsed.tick,
                sim_time_s=parsed.time,
                force=parsed.force,
            )
        else:
            result = export_mp4(
                document,
                _needed(parsed.camera, "--camera is required for MP4 export"),
                parsed.output,
                fps=parsed.fps,
                query=query,
                limit=parsed.limit,
                force=parsed.force,
                timeout_s=parsed.timeout,
            )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _export_training(parsed: argparse.Namespace) -> int:
    query = RangeQuery(
        generation=parsed.generation,
        start_tick=parsed.start_tick,
        end_tick=parsed.end_tick,
        start_sim_time_s=parsed.start_time,
        end_sim_time_s=parsed.end_time,
    )
    options = TrainingExportOptions(
        dataset_name=parsed.dataset_name,
        cameras=tuple(parsed.camera),
        task=parsed.task,
        robot_type=parsed.robot_type,
        action_encoding=parsed.action_encoding,
        invalid_action_policy=parsed.invalid_action_policy,
        include_cameras=not parsed.no_cameras,
    )
    with FSRDocument.open(parsed.file, limits=_limits(parsed)) as document:
        if parsed.preflight_only:
            preflight = preflight_training_export(
                document,
                parsed.format,
                query=query,
                limit=parsed.limit,
                options=options,
            )
            print(json.dumps(preflight, indent=2, sort_keys=True))
            return 0
        if parsed.output is None:
            raise ValueError("--output is required unless --preflight-only is used")
        if parsed.output.suffix.lower() == ".zip":
            result = export_training_archive(
                document,
                parsed.format,
                parsed.output,
                query=query,
                limit=parsed.limit,
                options=options,
                force=parsed.force,
                max_bytes=document.limits.max_export_bytes,
            )
        else:
            result = write_training_dataset(
                document,
                parsed.format,
                parsed.output,
                query=query,
                limit=parsed.limit,
                options=options,
                force=parsed.force,
                max_bytes=document.limits.max_export_bytes,
            )
    result_payload = dict(result)
    export_preflight = result_payload.pop("preflight")
    print(json.dumps({"preflight": export_preflight, "result": result_payload}, indent=2, sort_keys=True))
    return 0


def _training_formats(parsed: argparse.Namespace) -> int:
    catalog = training_format_catalog()
    if parsed.json:
        print(json.dumps({"schema": "fastsim-fsr-viewer-export-formats/1", "training": catalog}, indent=2))
        return 0
    for item in catalog:
        status = "ready" if item["available"] else "optional dependencies missing"
        print(f"{item['id']:<26} {status:<30} {item['label']}")
    return 0


def _desktop(parsed: argparse.Namespace) -> int:
    del parsed
    if not sys.platform.startswith("linux"):
        raise ViewerStateError("desktop association installation is currently supported on Linux")
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    application = data_home / "applications" / "org.fastsim.FSRViewer.desktop"
    mime = data_home / "mime" / "packages" / "org.fastsim.fsr.xml"
    icon = data_home / "icons" / "hicolor" / "scalable" / "apps" / "org.fastsim.FSRViewer.svg"
    root = files("fastsim_fsr_viewer").joinpath("resources")
    executable_path = Path(sys.executable).absolute()
    if not executable_path.is_file():
        raise ViewerStateError("current Python executable does not exist")
    executable = str(executable_path)
    _run_checked((executable, "-m", "fastsim_fsr_viewer", "--version"), "installed Viewer launcher")
    desktop_template = root.joinpath("org.fastsim.FSRViewer.desktop").read_text(encoding="utf-8")
    desktop_payload = desktop_template.replace("@EXEC@", f"{_desktop_quote(executable)} -m fastsim_fsr_viewer serve %f")
    if "@EXEC@" in desktop_payload:
        raise ViewerStateError("desktop launcher template was not rendered")
    _atomic_install(application, desktop_payload.encode("utf-8"))
    _atomic_install(mime, root.joinpath("org.fastsim.fsr.xml").read_bytes())
    icon_payload = files("fastsim_fsr_viewer").joinpath("static", "favicon.svg").read_bytes()
    _atomic_install(icon, icon_payload)
    command_environment = os.environ.copy()
    command_environment["XDG_DATA_HOME"] = str(data_home)
    _run_checked(("update-mime-database", str(data_home / "mime")), "MIME database refresh", command_environment)
    _run_checked(
        ("update-desktop-database", str(data_home / "applications")),
        "desktop database refresh",
        command_environment,
    )
    _run_checked(
        ("xdg-mime", "default", "org.fastsim.FSRViewer.desktop", "application/x-fastsim-recording"),
        "MIME default registration",
        command_environment,
    )
    query = _run_checked(
        ("xdg-mime", "query", "default", "application/x-fastsim-recording"),
        "MIME default verification",
        command_environment,
    )
    if query.stdout.strip() != "org.fastsim.FSRViewer.desktop":
        raise ViewerStateError("desktop MIME association verification returned a different application")
    print(f"Installed: {application}")
    print(f"Installed: {mime}")
    print(f"Installed: {icon}")
    print("Verified: application/x-fastsim-recording -> org.fastsim.FSRViewer.desktop")
    return 0


def _desktop_quote(value: str) -> str:
    if any(character in value for character in "\r\n"):
        raise ViewerStateError("Python executable path cannot be represented in a desktop launcher")
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$")
    return f'"{escaped}"'


def _run_checked(
    command: tuple[str, ...],
    purpose: str,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    executable = command[0]
    if os.path.sep not in executable and shutil.which(executable, path=(environment or os.environ).get("PATH")) is None:
        raise ViewerStateError(f"{purpose} requires {executable!r} on PATH")
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=15.0,
            env=environment,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ViewerStateError(f"{purpose} could not run") from error
    if result.returncode != 0:
        detail = result.stderr.strip()[-1_000:]
        raise ViewerStateError(f"{purpose} failed with exit {result.returncode}: {detail}")
    return result


def _atomic_install(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.{os.getpid()}.part")
    descriptor = os.open(staging, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as port:
            descriptor = -1
            port.write(payload)
            port.flush()
            os.fsync(port.fileno())
        os.replace(staging, target)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if staging.exists():
            staging.unlink()


def _needed(value: str | None, message: str) -> str:
    if value is None:
        raise ValueError(message)
    return value


__all__ = ("main",)
