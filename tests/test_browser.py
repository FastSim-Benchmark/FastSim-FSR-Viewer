from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer.server import ViewerService

from ._fixture import write_fixture, write_gap_only_fixture

TOKEN = "b" * 43
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")
REAL_DROID_FSR = Path(
    os.environ.get(
        "FASTSIM_REAL_DROID_FSR",
        "/home/ubuntu/workspace/jdy/platform/integration/20260825-fastsim-official-record-replay/evidence/"
        "final-a11-statefix-record031-isaac-source-r2/droid-isaac-source.fsr",
    )
)


@pytest.mark.skipif(CHROME is None, reason="Chrome or Chromium is not installed")
@pytest.mark.parametrize(
    ("fixture", "expected_axis"),
    ((write_fixture, "sim_time"), (write_gap_only_fixture, "frame_id")),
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
    assert ">Verified</span>" in result.stdout
    assert f'data-axis="{expected_axis}"' in result.stdout
    assert 'class="track-header-row"' in result.stdout
    assert 'data-track="' in result.stdout
    assert "Current cursor value" in result.stdout
    assert "Open failed" not in result.stdout
    zoom_tag = result.stdout.split('id="timeline-zoom"', 1)[1].split(">", 1)[0]
    assert 'max="1"' in zoom_tag
    assert "disabled" in zoom_tag
    assert screenshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert screenshot.stat().st_size > 10_000


@pytest.mark.skipif(
    CHROME is None or NODE is None or not REAL_DROID_FSR.is_file(),
    reason="Chrome, Node, and the named real DROID FSR are required",
)
def test_real_droid_browser_cdp_keeps_frames_and_timeline_rows_synchronized(tmp_path: Path) -> None:
    """Regression for playback coalescing, layout persistence, and timeline scroll alignment."""
    service = ViewerService(FSRDocument.open(REAL_DROID_FSR), token=TOKEN)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    service.start()
    try:
        result = subprocess.run(
            [
                str(NODE),
                str(Path(__file__).with_name("browser_cdp_regression.mjs")),
                service.url,
                str(CHROME),
                str(port),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=75,
        )
    finally:
        service.close()
    assert result.returncode == 0, result.stderr[-4_000:]
    report = json.loads(result.stdout)
    assert report["initialLoaded"] >= 1
    assert report["aborts"] == 0
    assert report["maxInflight"] <= 2
    assert report["canvasPersistent"] is True
    assert report["latestDesired"] is True
    assert report["playbackMonotonic"] is True
    assert report["playbackMaxTickStep"] <= 4
    assert report["playbackStartLatencyMs"] <= 500
    assert report["playbackSteadyMaxPresentationIntervalMs"] <= 100
    assert report["playbackRestartedAtEnd"] is True
    assert report["scrubUpdatedWhileHeld"] is True
    assert report["defaultRange"]["playEnabled"] is True
    assert report["stackedInspector"]["sceneVisible"] is True
    assert report["stackedInspector"]["stateVisible"] is True
    assert report["stackedInspector"]["ordered"] is True
    assert report["stackedInspector"]["selected"] is True
    assert report["viewModes"]["curvesOnly"] is True
    assert report["viewModes"]["both"] is True
    assert report["viewModes"]["modeKeptCanvas"] is True
    assert report["viewModes"]["cameraSelection"] is True
    assert report["viewModes"]["curveSelection"] is True
    assert report["timelineLod"]["limit"] == 100
    assert report["timelineLod"]["maximumCount"] <= 100
    assert 100 <= report["timelineLod"]["visibleFrameEstimate"] <= 101
    assert report["groupToggle"]["styleChanged"] is True
    assert report["rangeEditing"]["setInUpdated"] is True
    assert report["rangeEditing"]["setOutUpdated"] is True
    assert report["rangeEditing"]["buttonRangeMatches"] is True
    assert report["rangeEditing"]["shortcutInUpdated"] is True
    assert report["rangeEditing"]["shortcutOutUpdated"] is True
    assert report["rangeEditing"]["inputProtected"] is True
    assert report["curve"]["legendCount"] == 3
    assert report["curve"]["hoverDidNotRequestFrame"] is True
    assert report["dataFilter"]["streamStillListed"] is True
    assert report["dataFilter"]["tracksRemoved"] is True
