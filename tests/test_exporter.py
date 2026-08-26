from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument, RangeQuery, ViewerExportError, ViewerLimits
from fastsim_fsr_viewer import exporter as exporter_module
from fastsim_fsr_viewer.exporter import export_csv, export_jsonl, export_mp4, export_png

from ._fixture import write_fixture


def test_jsonl_csv_and_png_exports_are_bounded_and_atomic(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    with FSRDocument.open(source) as document:
        json_result = export_jsonl(
            document,
            "observations.numeric",
            tmp_path / "joints.jsonl",
            query=RangeQuery(generation=1),
        )
        csv_result = export_csv(document, "observations.numeric", tmp_path / "joints.csv")
        png_result = export_png(document, "overview", tmp_path / "frame.png", generation=1, tick=2)
    assert json_result["record_count"] == 1
    line = json.loads((tmp_path / "joints.jsonl").read_text().strip())
    assert line["value"]["values"]["robot.joint_position"] == [0.1, 0.2, 0.3]
    assert csv_result["row_count"] >= 3
    assert "value.values.robot.joint_position.0" in (tmp_path / "joints.csv").read_text()
    assert png_result["frame"]["tick"] == 2
    assert (tmp_path / "frame.png").read_bytes().startswith(b"\x89PNG")
    assert not list(tmp_path.glob(".*.part"))


def test_export_does_not_replace_existing_target_without_force(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    output = tmp_path / "existing.jsonl"
    output.write_text("keep")
    with FSRDocument.open(source) as document, pytest.raises(ViewerExportError, match="already exists"):
        export_jsonl(document, "control.authored", output)
    assert output.read_text() == "keep"


@pytest.mark.parametrize("alias_kind", ("same", "hardlink", "symlink"))
def test_force_export_never_overwrites_the_input_fsr_or_an_inode_alias(tmp_path: Path, alias_kind: str) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    before = source.read_bytes()
    if alias_kind == "same":
        output = source
    elif alias_kind == "hardlink":
        output = tmp_path / "hardlink.fsr"
        output.hardlink_to(source)
    else:
        output = tmp_path / "symlink.fsr"
        output.symlink_to(source)
    with FSRDocument.open(source) as document, pytest.raises(ViewerExportError, match="input FSR"):
        export_jsonl(document, "control.authored", output, force=True)
    assert source.read_bytes() == before
    assert not list(tmp_path.glob(".*.part"))


def test_export_byte_limit_fails_without_publishing_partial_file(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    output = tmp_path / "too-small.jsonl"
    limits = ViewerLimits(max_export_bytes=32)
    with FSRDocument.open(source, limits=limits) as document, pytest.raises(Exception, match="exceeds"):
        export_jsonl(document, "control.authored", output)
    assert not output.exists()
    assert not list(tmp_path.glob(".*.part"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_mp4_export_uses_typed_rgb_frames(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    output = tmp_path / "camera.mp4"
    with FSRDocument.open(source) as document:
        result = export_mp4(document, "overview", output, fps=30, query=RangeQuery(generation=1))
    assert result["frame_count"] == 2
    assert result["width"] == 320 and result["height"] == 180
    assert output.stat().st_size > 0


def test_mp4_export_drains_large_stderr_and_cleans_up_after_early_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = tmp_path / "ffmpeg-early"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stderr.write('encoder-error-' * 100000)\n"
        "sys.stderr.flush()\n"
        "raise SystemExit(7)\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(exporter_module.shutil, "which", lambda name: str(fake) if name == "ffmpeg" else None)
    source = write_fixture(tmp_path / "run.fsr")
    baseline_threads = set(threading.enumerate())
    output = tmp_path / "failed.mp4"
    started = time.monotonic()
    with FSRDocument.open(source) as document, pytest.raises(ViewerExportError, match="exit 7"):
        export_mp4(document, "overview", output, fps=30, timeout_s=3)
    assert time.monotonic() - started < 3
    assert not output.exists() and not list(tmp_path.glob(".*.part"))
    assert not [thread for thread in threading.enumerate() if thread not in baseline_threads and thread.is_alive()]


def test_mp4_export_timeout_kills_encoder_and_leaves_no_threads_fds_or_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = tmp_path / "ffmpeg-hang"
    pid_file = tmp_path / "ffmpeg.pid"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import os, signal, time\n"
        "open(os.environ['FAKE_FFMPEG_PID'], 'w').write(str(os.getpid()))\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "while True: time.sleep(1)\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_FFMPEG_PID", str(pid_file))
    monkeypatch.setattr(exporter_module.shutil, "which", lambda name: str(fake) if name == "ffmpeg" else None)
    source = write_fixture(tmp_path / "run.fsr")
    baseline_threads = set(threading.enumerate())
    baseline_fds = len(tuple(Path("/proc/self/fd").iterdir()))
    output = tmp_path / "timeout.mp4"
    started = time.monotonic()
    with FSRDocument.open(source) as document, pytest.raises(ViewerExportError, match="timeout"):
        export_mp4(document, "overview", output, fps=30, timeout_s=0.2)
    elapsed = time.monotonic() - started
    assert elapsed < 3
    assert pid_file.exists()
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not output.exists() and not list(tmp_path.glob(".*.part"))
    assert not [thread for thread in threading.enumerate() if thread not in baseline_threads and thread.is_alive()]
    assert len(tuple(Path("/proc/self/fd").iterdir())) <= baseline_fds
