from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer.server import ViewerService

from ._fixture import write_fixture, write_gap_only_fixture

TOKEN = "b" * 43
CHROME = shutil.which("google-chrome") or shutil.which("chromium")


@pytest.mark.skipif(CHROME is None, reason="Chrome or Chromium is not installed")
@pytest.mark.parametrize(
    ("fixture", "expected_axis"),
    ((write_fixture, "simulation-time"), (write_gap_only_fixture, "record-sequence")),
)
def test_real_browser_executes_the_packaged_ui_and_renders_a_screenshot(
    tmp_path: Path,
    fixture,
    expected_axis: str,
) -> None:
    source = fixture(tmp_path / f"{expected_axis}.fsr")
    service = ViewerService(FSRDocument.open(source), token=TOKEN)
    service.start()
    screenshot = tmp_path / f"{expected_axis}.png"
    try:
        result = subprocess.run(
            [
                str(CHROME),
                "--headless=new",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--window-size=1920,1080",
                f"--screenshot={screenshot}",
                "--virtual-time-budget=4000",
                "--dump-dom",
                service.url,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=25,
        )
    finally:
        service.close()
    assert result.returncode == 0, result.stderr[-2_000:]
    assert "Verified offline session" in result.stdout
    assert f'data-axis="{expected_axis}"' in result.stdout
    assert 'class="track-header-row"' in result.stdout
    assert 'data-track="' in result.stdout
    assert "Current cursor value" in result.stdout
    assert "Open failed" not in result.stdout
    assert screenshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert screenshot.stat().st_size > 10_000
