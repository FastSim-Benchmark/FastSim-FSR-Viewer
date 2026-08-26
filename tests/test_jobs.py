from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer.jobs import ExportJobs, ExportRequest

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
        with pytest.raises(ValueError, match="not completed"):
            jobs.completed_file(submitted["id"])
        assert not list(jobs._root.rglob("*.part.*"))  # noqa: SLF001 - proves private staging cleanup
    finally:
        jobs.close()
        document.close()
