from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer.jobs import ExportJobs, ExportRequest
from fastsim_fsr_viewer.model import ViewerLimits

from ._fixture import write_fixture


def test_cancelled_slow_job_removes_partial_output_and_is_not_downloadable(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document)
    started = threading.Event()

    def slow_write(job, output: Path) -> None:
        output.write_bytes(b"partial")
        started.set()
        assert job.cancel.wait(timeout=2)

    monkeypatch.setattr(jobs, "_write", slow_write)
    try:
        submitted = jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
        assert started.wait(timeout=2)
        jobs.cancel(submitted["id"])
        for _ in range(50):
            state = jobs.status(submitted["id"])
            if state["status"] != "running":
                break
            time.sleep(0.01)
        assert state["status"] == "cancelled"
        with pytest.raises(ValueError, match="not completed"), jobs.completed_file(submitted["id"]):
            pass
        assert not list(jobs._root.rglob("*.part.*"))  # noqa: SLF001 - proves private staging cleanup
    finally:
        jobs.close()
        document.close()


def test_training_job_does_not_require_record_stream_selection(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document)
    captured = {}

    def fake_write(job, output: Path) -> None:
        captured["request"] = job.request
        output.write_bytes(b"training-zip")

    monkeypatch.setattr(jobs, "_write", fake_write)
    monkeypatch.setattr(
        jobs,
        "_validate",
        lambda request: {"ready": True, "format": {"id": request.format}, "issues": []},
    )
    try:
        submitted = jobs.submit(
            ExportRequest(
                format="lerobot-v3",
                cameras=("overview",),
                dataset_name="demo",
                task="move the arm",
            )
        )
        for _ in range(50):
            state = jobs.status(submitted["id"])
            if state["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert state["status"] == "completed"
        assert state["format"] == "lerobot-v3"
        assert captured["request"].streams == ()
        with jobs.completed_file(submitted["id"]) as (payload, size, content_type, filename):
            assert payload.read() == b"training-zip"
            assert size == len(b"training-zip")
            assert content_type == "application/zip"
            assert filename == "result.zip"
    finally:
        jobs.close()
        document.close()


def test_close_cancels_and_joins_worker_before_removing_private_root(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document, close_timeout_s=1.0)
    started = threading.Event()
    observed_root: list[bool] = []

    def cancellable_write(job, output: Path) -> None:
        output.write_bytes(b"partial")
        started.set()
        assert job.cancel.wait(timeout=1)
        observed_root.append(jobs._root.exists())  # noqa: SLF001 - verifies shutdown ordering

    monkeypatch.setattr(jobs, "_write", cancellable_write)
    jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
    assert started.wait(timeout=1)
    root = jobs._root  # noqa: SLF001 - verifies private-root lifecycle
    jobs.close()
    assert observed_root == [True]
    assert not root.exists()
    document.close()


def test_close_timeout_retains_root_and_reports_live_worker(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document, close_timeout_s=0.02)
    started = threading.Event()
    release = threading.Event()

    def uncooperative_write(job, output: Path) -> None:
        del job
        output.write_bytes(b"partial")
        started.set()
        release.wait(timeout=2)

    monkeypatch.setattr(jobs, "_write", uncooperative_write)
    jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
    assert started.wait(timeout=1)
    root = jobs._root  # noqa: SLF001 - verifies retained evidence on timeout
    try:
        with pytest.raises(RuntimeError, match="did not stop within"):
            jobs.close()
        assert root.exists()
        assert document.closed is False
    finally:
        release.set()
        jobs._close_timeout_s = 1.0  # noqa: SLF001 - bounded retry after releasing test worker
        jobs.close()
        document.close()


def test_training_preflight_failure_is_reported_by_the_async_worker(tmp_path: Path, monkeypatch) -> None:
    import fastsim_fsr_viewer.jobs as jobs_module
    from fastsim_fsr_viewer.errors import ViewerExportError

    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document)
    monkeypatch.setattr(
        jobs_module,
        "prepare_training_export",
        lambda *args, **kwargs: (_ for _ in ()).throw(ViewerExportError("camera coverage is incomplete")),
    )
    try:
        submitted = jobs.submit(ExportRequest(format="lerobot-v3", include_cameras=False))
        for _ in range(100):
            state = jobs.status(submitted["id"])
            if state["status"] == "failed":
                break
            time.sleep(0.01)
        assert state["status"] == "failed"
        assert state["error"] == "camera coverage is incomplete"
    finally:
        jobs.close()
        document.close()


def test_training_projection_is_cancellable_after_submit(tmp_path: Path, monkeypatch) -> None:
    import fastsim_fsr_viewer.jobs as jobs_module
    from fastsim_fsr_viewer.errors import ViewerExportError

    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document)
    started = threading.Event()

    def cancellable_prepare(*args, cancelled=None, **kwargs):
        del args, kwargs
        started.set()
        assert cancelled is not None
        while not cancelled():
            time.sleep(0.005)
        raise ViewerExportError("training export was cancelled")

    monkeypatch.setattr(jobs_module, "prepare_training_export", cancellable_prepare)
    try:
        submitted = jobs.submit(ExportRequest(format="lerobot-v3", include_cameras=False))
        assert started.wait(timeout=1)
        jobs.cancel(submitted["id"])
        for _ in range(100):
            state = jobs.status(submitted["id"])
            if state["status"] == "cancelled":
                break
            time.sleep(0.01)
        assert state["status"] == "cancelled"
    finally:
        jobs.close()
        document.close()


def test_job_ttl_starts_when_terminal_work_finishes(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document, ttl_s=10.0)

    def write(job, output: Path) -> None:
        del job
        output.write_bytes(b"complete")

    monkeypatch.setattr(jobs, "_write", write)
    try:
        submitted = jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
        for _ in range(100):
            state = jobs.status(submitted["id"])
            if state["status"] == "completed":
                break
            time.sleep(0.01)
        assert state["status"] == "completed"
        with jobs._lock:  # noqa: SLF001 - deterministic TTL boundary
            job = jobs._jobs[submitted["id"]]  # noqa: SLF001
            job.created_at = time.time() - 100.0
            job.finished_at = time.time()
        state = jobs.status(submitted["id"])
        assert state["status"] == "completed"
        assert state["expires_at"] > time.time()
    finally:
        jobs.close()
        document.close()


def test_completed_file_descriptor_survives_concurrent_ttl_cleanup(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document, ttl_s=10.0)

    def write(job, output: Path) -> None:
        del job
        output.write_bytes(b"leased-download")

    monkeypatch.setattr(jobs, "_write", write)
    try:
        submitted = jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
        for _ in range(100):
            state = jobs.status(submitted["id"])
            if state["status"] == "completed":
                break
            time.sleep(0.01)
        assert state["status"] == "completed"
        with jobs.completed_file(submitted["id"]) as (payload, size, _content_type, _filename):
            with jobs._lock:  # noqa: SLF001 - force the TTL boundary after the descriptor is open
                jobs._jobs[submitted["id"]].finished_at = time.time() - 100.0  # noqa: SLF001
            with pytest.raises(KeyError):
                jobs.status(submitted["id"])
            assert size == len(b"leased-download")
            assert payload.read() == b"leased-download"
    finally:
        jobs.close()
        document.close()


def test_http_job_fails_before_publication_when_artifact_is_not_downloadable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    document = FSRDocument.open(
        write_fixture(tmp_path / "source.fsr"),
        limits=ViewerLimits(max_export_bytes=1_024, max_http_response_bytes=8),
    )
    jobs = ExportJobs(document)

    def write(job, output: Path) -> None:
        del job
        output.write_bytes(b"too-large")

    monkeypatch.setattr(jobs, "_write", write)
    try:
        submitted = jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
        for _ in range(100):
            state = jobs.status(submitted["id"])
            if state["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert state["status"] == "failed"
        assert state["download_ready"] is False
        assert "HTTP-download byte limit" in state["error"]
        with pytest.raises(ValueError, match="not completed"), jobs.completed_file(submitted["id"]):
            pass
    finally:
        jobs.close()
        document.close()


def test_expired_failed_job_removes_its_private_partial_directory(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "source.fsr"))
    jobs = ExportJobs(document, ttl_s=10.0)

    def fail(job, output: Path) -> None:
        del job
        output.write_bytes(b"partial")
        raise RuntimeError("writer failed")

    monkeypatch.setattr(jobs, "_write", fail)
    try:
        submitted = jobs.submit(ExportRequest(format="fsr", streams=("observations.numeric",)))
        for _ in range(100):
            state = jobs.status(submitted["id"])
            if state["status"] == "failed":
                break
            time.sleep(0.01)
        assert state["status"] == "failed"
        job_directory = jobs._root / submitted["id"]  # noqa: SLF001
        assert job_directory.exists()
        with jobs._lock:  # noqa: SLF001 - deterministic TTL boundary
            jobs._jobs[submitted["id"]].finished_at = time.time() - 100.0  # noqa: SLF001
        with pytest.raises(KeyError):
            jobs.status(submitted["id"])
        assert not job_directory.exists()
    finally:
        jobs.close()
        document.close()
