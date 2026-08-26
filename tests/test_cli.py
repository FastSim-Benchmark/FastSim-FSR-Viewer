from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from fastsim_fsr_viewer import cli as cli_module
from fastsim_fsr_viewer.cli import main

from ._fixture import write_fixture


def test_cli_version_help_and_json_inspect(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as version_exit:
        main(["--version"])
    assert version_exit.value.code == 0
    assert capsys.readouterr().out.strip() == "fsr_viewer 0.1.0a7"
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert help_text.startswith("usage: fsr_viewer")
    assert "serve" in help_text and "desktop" in help_text

    source = write_fixture(tmp_path / "run.fsr")
    assert main(["inspect", str(source), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["file"]["name"] == "run.fsr"
    assert payload["integrity"]["validated"] is True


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
