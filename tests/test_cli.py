from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from fastsim_fsr_viewer import cli as cli_module
from fastsim_fsr_viewer.cache import PreparedFrameCache
from fastsim_fsr_viewer.cli import main

from ._fixture import COMPRESSED_RGB_FAILURES, write_fixture


def test_cli_version_help_and_json_inspect(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as version_exit:
        main(["--version"])
    assert version_exit.value.code == 0
    assert capsys.readouterr().out.strip() == "fsr_viewer 0.2.0a6"
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert help_text.startswith("usage: fsr_viewer")
    assert "serve" in help_text and "desktop" in help_text
    parsed = cli_module._parser().parse_args(["serve", "run.fsr", "--cache-workers", "3"])
    assert parsed.cache_workers == 3
    assert parsed.no_prepare_cache is False

    source = write_fixture(tmp_path / "run.fsr")
    assert main(["inspect", str(source), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["file"]["name"] == "run.fsr"
    assert payload["integrity"]["validated"] is True
    assert payload["integrity"]["binary_version"] == [1, 2]
    assert payload["integrity"]["integrity_profile"] == "structural-validation"


def test_direct_fsr_argument_is_the_serve_shortcut(tmp_path: Path, monkeypatch) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    observed: dict[str, object] = {}

    def fake_serve(parsed) -> int:
        observed["file"] = parsed.file
        observed["no_browser"] = parsed.no_browser
        return 0

    monkeypatch.setattr(cli_module, "_serve", fake_serve)
    assert main([str(source)]) == 0
    assert observed == {"file": source, "no_browser": False}


def test_cli_bounded_export_and_error_are_beginner_readable(tmp_path: Path, capsys) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    output = tmp_path / "controls.jsonl"
    assert (
        main(
            [
                "export",
                str(source),
                "--format",
                "jsonl",
                "--stream",
                "control.authored",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.exists()
    assert main(["inspect", str(tmp_path / "missing.fsr")]) == 2
    assert "cannot open FSR input" in capsys.readouterr().err


def test_cli_lists_training_formats_and_preflights_without_an_output(tmp_path: Path, capsys) -> None:
    from .test_training_projection import _write_training_fixture

    assert main(["training-formats", "--json"]) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert {item["id"] for item in catalog["training"]} == {
        "lerobot-v3",
        "rlds-tfds",
        "robomimic-hdf5",
        "diffusion-policy-zarr",
    }
    source = _write_training_fixture(tmp_path / "training.fsr")
    assert (
        main(
            [
                "export-training",
                str(source),
                "--format",
                "rlds-tfds",
                "--limit",
                "2",
                "--preflight-only",
                "--no-cameras",
                "--invalid-action-policy",
                "bootstrap-hold",
            ]
        )
        == 0
    )
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["steps"] == 2
    assert preflight["format"]["id"] == "rlds-tfds"
    assert preflight["cameras"] == []
    assert "ready" in preflight


def test_training_existing_output_is_exit_two_without_traceback(tmp_path: Path, monkeypatch, capsys) -> None:
    from .test_training_projection import _write_training_fixture

    source = _write_training_fixture(tmp_path / "training.fsr")
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(
        cli_module,
        "preflight_training_export",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("non-preflight export must not project twice")),
    )
    monkeypatch.setattr(
        cli_module,
        "write_training_dataset",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileExistsError(f"output already exists: {output}")),
    )

    assert (
        main(
            [
                "export-training",
                str(source),
                "--format",
                "rlds-tfds",
                "--output",
                str(output),
                "--no-cameras",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "output already exists" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("encoding", ("jpeg", "png"))
@pytest.mark.parametrize(("defect", "codec_detail"), COMPRESSED_RGB_FAILURES)
def test_cli_reports_compressed_camera_decode_failures_without_a_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    encoding: str,
    defect: str,
    codec_detail: str,
) -> None:
    source = write_fixture(
        tmp_path / f"{encoding}-{defect}.fsr",
        rgb_encoding=encoding,
        rgb_defect=defect,
    )
    output = tmp_path / f"{encoding}-{defect}.png"

    assert (
        main(
            [
                "export",
                str(source),
                "--format",
                "png",
                "--camera",
                "overview",
                "--output",
                str(output),
                "--generation",
                "1",
                "--tick",
                "2",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "typed payload could not be decoded safely" in captured.err
    assert codec_detail in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


def test_serve_cache_budget_fails_before_inventory_writes_or_listener_start(tmp_path: Path, capsys) -> None:
    source = write_fixture(tmp_path / "run.fsr")
    cache_root = tmp_path / "cache"

    assert (
        main(
            [
                "serve",
                str(source),
                "--no-browser",
                "--cache-dir",
                str(cache_root),
                "--cache-max-bytes",
                "127",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "FSR Viewer:" not in captured.out
    assert "inventory cannot fit" in captured.err
    assert "Traceback" not in captured.err
    assert PreparedFrameCache(cache_root).stats().namespace_count == 0


def test_linux_desktop_integration_installs_only_under_explicit_xdg_root(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    assert main(["desktop", "install"]) == 0
    desktop = tmp_path / "xdg" / "applications" / "org.fastsim.FSRViewer.desktop"
    mime = tmp_path / "xdg" / "mime" / "packages" / "org.fastsim.fsr.xml"
    icon = tmp_path / "xdg" / "icons" / "hicolor" / "scalable" / "apps" / "org.fastsim.FSRViewer.svg"
    launcher = desktop.read_text()
    assert f'Exec="{Path(sys.executable).absolute()}" -m fastsim_fsr_viewer serve %f' in launcher
    assert "@EXEC@" not in launcher
    assert "*.fsr" in mime.read_text()
    assert icon.read_text().startswith("<svg")
    assert "Verified" in capsys.readouterr().out
