from __future__ import annotations

import http.client
import io
import json
import socket
import threading
import time
import tracemalloc
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer import server as server_module
from fastsim_fsr_viewer.server import ViewerService

from ._fixture import COMPRESSED_RGB_FAILURES, DIGEST_B, write_bulk_observation_fixture, write_fixture

TOKEN = "t" * 43


def request(service: ViewerService, path: str, *, token: str | None = TOKEN) -> urllib.response.addinfourl:
    host, port = service.address
    request = urllib.request.Request(f"http://{host}:{port}{path}")
    if token is not None:
        request.add_header("X-FSR-Viewer-Token", token)
    return urllib.request.urlopen(request, timeout=5)


def post_json(service: ViewerService, path: str, payload: object) -> urllib.response.addinfourl:
    host, port = service.address
    request = urllib.request.Request(f"http://{host}:{port}{path}", data=json.dumps(payload).encode(), method="POST")
    request.add_header("X-FSR-Viewer-Token", TOKEN)
    request.add_header("Content-Type", "application/json")
    return urllib.request.urlopen(request, timeout=5)


def test_loopback_service_static_api_frame_calibration_and_download(tmp_path: Path) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    service = ViewerService(document, token=TOKEN)
    service.start()
    try:
        with request(service, "/") as response:
            html = response.read().decode()
            assert "FSR Viewer" in html
            assert "https://" not in html
            assert "default-src 'self'" in response.headers["Content-Security-Policy"]
        with request(service, "/api/v1/inspect") as response:
            inspect = json.load(response)
            assert inspect["integrity"]["validated"] is True
            assert response.headers.get("Access-Control-Allow-Origin") is None
        with request(service, "/api/v1/workspace") as response:
            workspace = json.load(response)
            assert workspace["schema"] == "fastsim-fsr-viewer-workspace/1"
            assert workspace["cameras"][0]["camera"] == "overview"
        with request(service, "/api/v1/timeline?generation=1&start_tick=1&end_tick=2&limit=50") as response:
            timeline = json.load(response)
            assert timeline["items"]
        with request(service, "/api/v1/timeline?start_sequence=6&end_sequence=10&limit=50") as response:
            timeline = json.load(response)
            assert [item["record_sequence"] for item in timeline["items"]] == [6, 7, 8, 9, 10]
        with request(
            service,
            "/api/v1/timeline-overview?stream=observations.numeric&points_per_stream=2&include_gaps=false",
        ) as response:
            overview = json.load(response)
            assert overview["schema"] == "fastsim-fsr-viewer-timeline-overview/1"
            assert overview["domain"]["first_record_sequence"] == 1
            assert overview["domain"]["last_record_sequence"] == 16
        with request(service, "/api/v1/frame?camera=overview&generation=1&tick=2&mode=exact") as response:
            assert response.headers["Content-Type"] == "image/png"
            assert response.headers.get_all("Cache-Control") == ["private, max-age=31536000, immutable"]
            assert response.headers["ETag"] == '"fsr-frame-10"'
            assert response.headers["X-FSR-Record-Sequence"] == "10"
            assert response.headers["X-FSR-Generation"] == "1"
            assert response.headers["X-FSR-Tick"] == "2"
            assert float(response.headers["X-FSR-Sim-Time"]) == pytest.approx(2 / 60)
            assert response.read().startswith(b"\x89PNG")
        with request(service, "/api/v1/calibration?camera=overview&generation=1&tick=2") as response:
            assert json.load(response)["calibration_digest"] == DIGEST_B
        with request(
            service,
            "/api/v1/export?format=jsonl&stream=observations.numeric&generation=1&limit=10",
        ) as response:
            assert response.headers["Content-Disposition"].endswith('"observations_numeric.jsonl"')
            assert b"robot.joint_position" in response.read()
        with request(service, "/api/v1/series?stream=observations.numeric&limit=20&pixels=16") as response:
            series = json.load(response)
            assert series["lod_pixels"] == 16
        with request(
            service,
            "/api/v1/current-values?stream=observations.numeric&generation=1&start_tick=1&end_tick=1",
        ) as response:
            values = json.load(response)
            assert values["values"]["observations.numeric"] is not None
    finally:
        service.close()
    assert document.closed is True


def test_geometry_http_api_reports_absence_and_serves_recorded_assets(tmp_path: Path) -> None:
    absent_document = FSRDocument.open(write_fixture(tmp_path / "absent.fsr"))
    absent = ViewerService(absent_document, token=TOKEN)
    absent.start()
    try:
        with request(absent, "/api/v1/geometry") as response:
            value = json.load(response)
            assert value["available"] is False
            assert value["configuration_path"] == "plugins.record.config.streams.geometry.enabled"
    finally:
        absent.close()

    document = FSRDocument.open(write_fixture(tmp_path / "geometry.fsr", geometry=True))
    service = ViewerService(document, token=TOKEN)
    service.start()
    try:
        with request(service, "/api/v1/geometry") as response:
            assert json.load(response)["entry_count"] == 2
        with request(service, "/api/v1/geometry/index") as response:
            index = json.load(response)
        triangle = next(item for item in index["entries"] if item["geometry_id"] == "geometry.triangle")
        asset_id = triangle["resource"]["chunks"][0]["asset_id"]
        with request(service, f"/api/v1/geometry/assets/{asset_id}") as response:
            assert response.headers["Content-Type"] == "application/vnd.fastsim.geometry-resource"
            assert len(response.read()) == triangle["resource"]["byte_size"]
        with request(service, "/api/v1/geometry/frame?generation=1&tick=2") as response:
            assert len(json.load(response)["transforms"]) == 2
    finally:
        service.close()


@pytest.mark.parametrize("encoding", ("jpeg", "png"))
@pytest.mark.parametrize("sized", (False, True))
@pytest.mark.parametrize(("defect", "codec_detail"), COMPRESSED_RGB_FAILURES)
def test_compressed_camera_decode_failure_is_a_structured_http_response_and_service_stays_connected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    encoding: str,
    defect: str,
    codec_detail: str,
    sized: bool,
) -> None:
    source = write_fixture(
        tmp_path / f"{encoding}-{defect}.fsr",
        rgb_encoding=encoding,
        rgb_defect=defect,
    )
    service = ViewerService(FSRDocument.open(source), token=TOKEN)
    service.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            request(service, "/api/v1/frame?camera=overview&generation=1&tick=2&mode=exact"
                    + ("&max_width=2" if sized else ""))
        error = caught.value
        try:
            assert error.code == 422
            payload = json.load(error)
        finally:
            error.close()
        assert payload["error"]["code"] == "VIEWER_ERROR"
        assert "typed payload could not be decoded safely" in payload["error"]["message"]
        assert codec_detail in payload["error"]["message"]

        with request(service, "/api/v1/health") as response:
            assert response.status == 200
            assert json.load(response)["status"] == "ok"
    finally:
        service.close()

    assert "Traceback" not in capsys.readouterr().err


def test_http_mp4_export_uses_atomic_exporter_before_streaming(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_export(document, camera, output, **kwargs):
        del document
        calls.append({"camera": camera, **kwargs})
        Path(output).write_bytes(b"fake-mp4")
        return {"output": str(output)}

    monkeypatch.setattr(server_module, "export_mp4", fake_export)
    service = ViewerService(FSRDocument.open(write_fixture(tmp_path / "run.fsr")), token=TOKEN)
    service.start()
    try:
        with request(service, "/api/v1/export?format=mp4&camera=overview&generation=1&limit=2") as response:
            assert response.headers["Content-Type"] == "video/mp4"
            assert response.headers["Content-Disposition"].endswith('"overview.mp4"')
            assert response.read() == b"fake-mp4"
    finally:
        service.close()
    assert calls == [
        {
            "camera": "overview",
            "fps": 30.0,
            "query": server_module.RangeQuery(generation=1),
            "limit": 2,
            "timeout_s": 120.0,
        }
    ]


def test_async_export_job_publishes_a_reopenable_fsr_subset(tmp_path: Path) -> None:
    service = ViewerService(FSRDocument.open(write_fixture(tmp_path / "run.fsr")), token=TOKEN)
    service.start()
    try:
        with post_json(
            service,
            "/api/v1/export-jobs",
            {"format": "fsr", "streams": ["observations.numeric"], "generation": 1, "limit": 10},
        ) as response:
            job = json.load(response)
        for _ in range(50):
            with request(service, f"/api/v1/export-jobs/{job['id']}") as response:
                job = json.load(response)
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.02)
        assert job["status"] == "completed", job
        with request(service, f"/api/v1/export-jobs/{job['id']}/download") as response:
            target = tmp_path / "subset.fsr"
            target.write_bytes(response.read())
        with FSRDocument.open(target) as subset:
            assert subset.inspect()["counts"]["records"] == 1
    finally:
        service.close()


def test_async_export_download_honors_export_byte_limit(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    service = ViewerService(document, token=TOKEN)

    @contextmanager
    def oversized_completed_file(job_id: str):
        assert job_id == "complete"
        yield (
            io.BytesIO(b"not-streamed"),
            document.limits.max_export_bytes + 1,
            "application/zip",
            "result.zip",
        )

    monkeypatch.setattr(service._jobs, "completed_file", oversized_completed_file)  # noqa: SLF001
    service.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            request(service, "/api/v1/export-jobs/complete/download")
        error = caught.value
        try:
            assert error.code == 400
            payload = json.load(error)
        finally:
            error.close()
        assert payload["error"]["code"] == "INVALID_REQUEST"
        assert "export byte limit" in payload["error"]["message"]
    finally:
        service.close()


def test_training_format_catalog_and_preflight_are_machine_readable(tmp_path: Path) -> None:
    from .test_training_projection import _write_training_fixture

    service = ViewerService(FSRDocument.open(_write_training_fixture(tmp_path / "training.fsr")), token=TOKEN)
    service.start()
    try:
        with request(service, "/api/v1/export-formats") as response:
            catalog = json.load(response)
        assert catalog["schema"] == "fastsim-fsr-viewer-export-formats/1"
        assert {item["id"] for item in catalog["training"]} == {
            "lerobot-v3",
            "rlds-tfds",
            "robomimic-hdf5",
            "diffusion-policy-zarr",
        }
        robomimic = next(item for item in catalog["training"] if item["id"] == "robomimic-hdf5")
        assert robomimic["compatibility"] == "compatibility-profile"
        lerobot = next(item for item in catalog["training"] if item["id"] == "lerobot-v3")
        assert lerobot["conditional_requirements"][0]["required_executables"] == ["ffmpeg"]
        with post_json(
            service,
            "/api/v1/training-preflight",
            {
                "format": "rlds-tfds",
                "limit": 3,
                "cameras": ["front"],
                "task": "move the arm",
                "invalid_action_policy": "bootstrap-hold",
            },
        ) as response:
            preflight = json.load(response)
        assert preflight["schema"] == "fastsim-fsr-training-preflight/1"
        assert preflight["steps"] == 3
        assert preflight["format"]["id"] == "rlds-tfds"
        assert preflight["cameras"] == ["front"]
        assert preflight["semantics"]["task"] == "provided"
        assert preflight["semantics"]["reward"] == "unavailable"
        assert "ready" in preflight
    finally:
        service.close()


def test_service_close_waits_for_export_worker_before_document_close(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    service = ViewerService(document, token=TOKEN)
    started = threading.Event()
    observed_document_state: list[bool] = []

    def cancellable_write(job, output: Path) -> None:
        output.write_bytes(b"partial")
        started.set()
        assert job.cancel.wait(timeout=2)
        observed_document_state.append(document.closed)

    monkeypatch.setattr(service._jobs, "_write", cancellable_write)  # noqa: SLF001 - shutdown contract
    service._jobs.submit(  # noqa: SLF001 - shutdown contract
        server_module.ExportRequest(format="fsr", streams=("observations.numeric",))
    )
    assert started.wait(timeout=1)
    service.close()
    assert observed_document_state == [False]
    assert document.closed is True


def test_service_close_can_retry_after_an_export_worker_timeout(tmp_path: Path, monkeypatch) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    service = ViewerService(document, token=TOKEN)
    service._jobs._close_timeout_s = 0.02  # noqa: SLF001 - exercises bounded cleanup retry
    started = threading.Event()
    release = threading.Event()

    def uncooperative_write(job, output: Path) -> None:
        del job
        output.write_bytes(b"partial")
        started.set()
        release.wait(timeout=2)

    monkeypatch.setattr(service._jobs, "_write", uncooperative_write)  # noqa: SLF001
    service._jobs.submit(  # noqa: SLF001
        server_module.ExportRequest(format="fsr", streams=("observations.numeric",))
    )
    assert started.wait(timeout=1)
    root = service._jobs._root  # noqa: SLF001 - verifies retained cleanup ownership
    with pytest.raises(RuntimeError, match="did not stop within"):
        service.close()
    assert document.closed is False
    assert service._closed is False  # noqa: SLF001 - close remains retriable
    assert root.exists()

    release.set()
    service._jobs._close_timeout_s = 1.0  # noqa: SLF001
    service.close()
    assert document.closed is True
    assert service._closed is True  # noqa: SLF001
    assert not root.exists()


def test_api_requires_token_and_rejects_dns_rebinding_host(tmp_path: Path) -> None:
    service = ViewerService(FSRDocument.open(write_fixture(tmp_path / "run.fsr")), token=TOKEN)
    service.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as unauthorized:
            request(service, "/api/v1/inspect", token=None)
        assert unauthorized.value.code == 401
        host, port = service.address
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/api/v1/inspect", headers={"Host": "attacker.example", "X-FSR-Viewer-Token": TOKEN})
        response = connection.getresponse()
        assert response.status == 400
        response.read()
        connection.close()
    finally:
        service.close()


def test_non_loopback_bind_is_rejected_and_close_releases_port(tmp_path: Path) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    with pytest.raises(ValueError, match="loopback"):
        ViewerService(document, host="0.0.0.0", token=TOKEN)
    document.close()

    service = ViewerService(FSRDocument.open(write_fixture(tmp_path / "run2.fsr")), token=TOKEN)
    service.start()
    host, port = service.address
    service.close()
    probe = socket.socket()
    try:
        probe.bind((host, port))
    finally:
        probe.close()


def test_close_drains_an_inflight_document_request_before_closing_ports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    original = document.camera_frame
    entered = threading.Event()
    release = threading.Event()
    outcome: list[bytes | BaseException] = []

    def blocked_camera_frame(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=5):
            raise AssertionError("test did not release camera read")
        return original(*args, **kwargs)

    monkeypatch.setattr(document, "camera_frame", blocked_camera_frame)
    baseline_threads = set(threading.enumerate())
    service = ViewerService(document, token=TOKEN)
    service.start()
    host, port = service.address

    def fetch() -> None:
        try:
            with request(service, "/api/v1/frame?camera=overview&generation=1&tick=2&mode=exact") as response:
                outcome.append(response.read())
        except BaseException as error:
            outcome.append(error)

    client = threading.Thread(target=fetch, name="viewer-test-inflight-client")
    client.start()
    assert entered.wait(timeout=3)
    closer = threading.Thread(target=service.close, name="viewer-test-closer")
    closer.start()
    time.sleep(0.1)
    assert closer.is_alive()
    assert document.closed is False
    release.set()
    client.join(timeout=5)
    closer.join(timeout=5)
    assert not client.is_alive() and not closer.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], bytes) and outcome[0].startswith(b"\x89PNG")
    assert document.closed is True
    assert not [thread for thread in threading.enumerate() if thread not in baseline_threads and thread.is_alive()]
    with pytest.raises(OSError), socket.create_connection((host, port), timeout=0.2):
        pass


def test_partial_request_body_shutdown_is_bounded_and_silent(tmp_path: Path, capsys) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    baseline_threads = set(threading.enumerate())
    service = ViewerService(document, token=TOKEN)
    service.start()
    host, port = service.address
    client = socket.create_connection((host, port), timeout=2)
    request_head = (
        f"POST /api/v1/shutdown HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"X-FSR-Viewer-Token: {TOKEN}\r\nContent-Length: 100\r\n\r\nx"
    ).encode("ascii")
    client.sendall(request_head)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        with service._server._request_state:  # noqa: SLF001 - deterministic concurrency gate
            if service._server._active_requests:  # noqa: SLF001
                break
        time.sleep(0.01)
    closer = threading.Thread(target=service.close, name="viewer-test-partial-close")
    started = time.monotonic()
    closer.start()
    closer.join(timeout=3)
    elapsed = time.monotonic() - started
    client.close()
    assert not closer.is_alive()
    assert elapsed < 2.5
    assert document.closed is True
    assert "Traceback" not in capsys.readouterr().err
    assert not [thread for thread in threading.enumerate() if thread not in baseline_threads and thread.is_alive()]


def test_many_stream_query_is_structured_and_does_not_disconnect(tmp_path: Path) -> None:
    service = ViewerService(FSRDocument.open(write_fixture(tmp_path / "run.fsr")), token=TOKEN)
    service.start()
    try:
        streams = "&".join("stream=control.authored" for _ in range(65))
        with request(service, f"/api/v1/timeline?{streams}&limit=10") as response:
            payload = json.load(response)
            assert response.status == 200
            assert payload["items"]
    finally:
        service.close()


def test_http_export_spools_to_disk_and_peak_memory_is_below_payload(tmp_path: Path, monkeypatch) -> None:
    source = write_bulk_observation_fixture(tmp_path / "bulk.fsr", count=96, value_bytes=128 << 10)
    document = FSRDocument.open(source)
    created = []
    original_spool = server_module.tempfile.SpooledTemporaryFile

    def tracked_spool(*args, **kwargs):
        port = original_spool(*args, **kwargs)
        created.append(port)
        return port

    monkeypatch.setattr(server_module.tempfile, "SpooledTemporaryFile", tracked_spool)
    service = ViewerService(document, token=TOKEN)
    service.start()
    total = 0
    tracemalloc.start()
    try:
        with request(
            service,
            "/api/v1/export?format=jsonl&stream=observations.bulk&generation=1&limit=96",
        ) as response:
            while True:
                chunk = response.read(64 << 10)
                if not chunk:
                    break
                total += len(chunk)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        service.close()
    assert total > 12 << 20
    assert created and created[0]._rolled is True  # noqa: SLF001 - proves the standard spool crossed to disk
    assert peak < total


def test_listener_host_validation_uses_the_actual_loopback_address(tmp_path: Path) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    try:
        service = ViewerService(document, host="127.0.0.2", token=TOKEN)
    except OSError:
        document.close()
        pytest.skip("secondary IPv4 loopback is unavailable")
    service.start()
    try:
        host, port = service.address
        connection = http.client.HTTPConnection(host, port, timeout=3)
        connection.request("GET", "/api/v1/health", headers={"X-FSR-Viewer-Token": TOKEN})
        response = connection.getresponse()
        assert response.status == 200
        response.read()
        connection.close()
    finally:
        service.close()


def test_ipv6_loopback_listener_and_own_url_are_consistent(tmp_path: Path) -> None:
    document = FSRDocument.open(write_fixture(tmp_path / "run.fsr"))
    try:
        service = ViewerService(document, host="::1", token=TOKEN)
    except OSError:
        document.close()
        pytest.skip("IPv6 loopback is unavailable")
    service.start()
    try:
        host, port = service.address
        connection = http.client.HTTPConnection(host, port, timeout=3)
        connection.request(
            "GET",
            "/api/v1/health",
            headers={"Host": f"[{host}]:{port}", "X-FSR-Viewer-Token": TOKEN},
        )
        response = connection.getresponse()
        assert response.status == 200
        response.read()
        connection.close()
        assert service.url.startswith("http://[::1]:")
    finally:
        service.close()


@pytest.mark.parametrize("size, expected", [(8192, "completed"), (32769, "failed")])
def test_disk_export_uses_export_cap_independently_of_http_cap(tmp_path: Path, monkeypatch, size, expected) -> None:
    from fastsim_fsr_viewer import ViewerLimits
    limits = ViewerLimits(max_http_response_bytes=4096, max_export_bytes=32768)
    document = FSRDocument.open(write_fixture(tmp_path / "limits.fsr"), limits=limits)
    service = ViewerService(document, token=TOKEN)
    payload = b"x" * size
    monkeypatch.setattr(service._jobs, "_write", lambda job, output: output.write_bytes(payload))
    service.start()
    try:
        with post_json(service, "/api/v1/export-jobs", {"format": "fsr", "streams": ["observations.numeric"], "limit": 10}) as response:
            job = json.load(response)
        for _ in range(100):
            with request(service, f"/api/v1/export-jobs/{job['id']}") as response:
                job = json.load(response)
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(.01)
        assert job["status"] == expected
        if expected == "completed":
            with request(service, f"/api/v1/export-jobs/{job['id']}/download") as response:
                assert response.read() == payload
        else:
            assert "export byte limit" in job["error"]
        assert document.limits.max_http_response_bytes == 4096
        assert document.limits.max_training_input_bytes == 256 << 20
    finally:
        service.close()


def test_jpeg_playback_preserves_source_bytes_and_explicit_png(tmp_path: Path) -> None:
    source = write_fixture(tmp_path / 'jpeg.fsr', rgb_encoding='jpeg')
    document = FSRDocument.open(source)
    ref = document.record_refs('cameras.overview.rgb', query=server_module.RangeQuery(generation=1, start_tick=2, end_tick=2), limit=1)[0]
    original = document._reader.read_payload(ref)
    service = ViewerService(document, token=TOKEN)
    service.start()
    try:
        route = '/api/v1/frame?camera=overview&generation=1&tick=2&mode=exact'
        with request(service, route) as response:
            assert response.headers['Content-Type'] == 'image/jpeg'
            assert response.read() == original
            jpeg_etag = response.headers['ETag']
        with request(service, route + '&format=png') as response:
            assert response.headers['Content-Type'] == 'image/png'
            assert response.read().startswith(b'\x89PNG')
            assert response.headers['ETag'] != jpeg_etag
    finally:
        service.close()


def test_sized_jpeg_preview_is_cached_bounded_and_keeps_native_output(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image
    source = write_fixture(tmp_path / 'preview.fsr', rgb_encoding='jpeg')
    document = FSRDocument.open(source)
    calls = []
    original_read = document._reader.read_payload
    def read(ref):
        calls.append(ref)
        return original_read(ref)
    monkeypatch.setattr(document._reader, 'read_payload', read)
    def forbidden_decode(ref):
        raise AssertionError('sized JPEG must not decode full RGB under the document lock')
    monkeypatch.setattr(document, '_decode_ref', forbidden_decode)
    def forbidden_hash(self):
        raise AssertionError('preview must not hash the full recording')
    monkeypatch.setattr(FSRDocument, 'file_sha256', property(forbidden_hash))
    service = ViewerService(document, token=TOKEN)
    service.start()
    try:
        route = '/api/v1/frame?camera=overview&generation=1&tick=2&mode=exact&max_width=2'
        with request(service, route) as response:
            first = response.read();etag = response.headers['ETag']
            assert response.headers['X-FSR-Image-Width'] == '2'
            assert response.headers['Content-Type'] == 'image/jpeg'
        with Image.open(io.BytesIO(first)) as image:
            assert image.width == 2
        with request(service, route) as response:
            assert response.read() == first
        assert len(calls) == 1
        with request(service, route + '&jpeg_quality=60') as response:
            assert response.headers['ETag'] != etag
        assert len(calls) == 2
        for width in range(1, 260):
            document.camera_frame('overview', generation=1, tick=2, mode='exact', max_width=width)
        assert len(document._preview_cache) <= 256
        assert document._preview_cache_bytes <= 16 << 20
        with pytest.raises(urllib.error.HTTPError) as caught:
            request(service, route + '&jpeg_quality=100')
        assert caught.value.code == 400
        caught.value.close()
    finally:
        service.close()
