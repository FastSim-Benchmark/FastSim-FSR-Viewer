from __future__ import annotations

import ast
import tomllib
from pathlib import Path


def test_product_has_no_runtime_simulator_backend_or_remote_frontend_dependency() -> None:
    root = Path(__file__).parents[1]
    forbidden = ("fastsim.", "fastsim_runtime", "unirobosim", "isaaclab", "omni", "mujoco", "pybullet")
    for path in (root / "src" / "fastsim_fsr_viewer").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        assert not [name for name in imports if name.startswith(forbidden)], (path, imports)
    static = "\n".join(
        path.read_text()
        for path in (root / "src" / "fastsim_fsr_viewer" / "static").glob("*.*")
        if path.suffix != ".svg"
    )
    assert "http://" not in static
    assert "https://" not in static


def test_runtime_dependencies_are_exactly_the_two_sdk_free_public_packages() -> None:
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    dependency_block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert dependency_block.count('"') == 4
    assert "fastsim-recording-format==0.2.0" in dependency_block
    assert "fastsim-plugin-replay==0.2.10" in dependency_block


def test_public_console_script_and_compatibility_aliases_share_one_entrypoint() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    scripts = pyproject["project"]["scripts"]
    assert scripts == {
        "fastsim-fsr-view": "fastsim_fsr_viewer.cli:main",
        "fsr-view": "fastsim_fsr_viewer.cli:main",
        "fsr_viewer": "fastsim_fsr_viewer.cli:main",
    }


def test_workbench_splitters_have_live_aria_targets_and_persistent_layout_contract() -> None:
    root = Path(__file__).parents[1]
    page = (root / "src" / "fastsim_fsr_viewer" / "static" / "index.html").read_text()
    app = (root / "src" / "fastsim_fsr_viewer" / "static" / "app.js").read_text()
    for splitter, target in {
        "rail-splitter": "left-rail workbench",
        "inspector-splitter": "viewport-stack scene-panel",
        "scene-state-splitter": "inspect-pane-scene inspect-pane-state",
        "timeline-splitter": "workbench timeline-dock",
    }.items():
        assert f'id="{splitter}"' in page
        assert f'aria-controls="{target}"' in page
        for target_id in target.split():
            assert f'id="{target_id}"' in page
    assert 'id="camera-splitter"' not in page
    assert "fastsim-fsr-viewer.layout.v1" in app
    assert "installTimelineScrollSync" in app
    assert "A → B → A" in app


def test_scene_and_state_are_simultaneously_visible_stacked_inspector_sections() -> None:
    root = Path(__file__).parents[1]
    page = (root / "src" / "fastsim_fsr_viewer" / "static" / "index.html").read_text()
    app = (root / "src" / "fastsim_fsr_viewer" / "static" / "app.js").read_text()
    assert 'id="inspect-pane-scene" class="inspect-pane inspector-section"' in page
    assert 'id="inspect-pane-state" class="inspect-pane state-pane inspector-section"' in page
    state_opening_tag = page.split('<section id="inspect-pane-state"', 1)[1].split(">", 1)[0]
    assert "hidden" not in state_opening_tag
    assert 'id="inspect-tab-scene"' not in page
    assert 'id="inspect-tab-state"' not in page
    assert 'activateTab($("inspect-tab-state"))' not in app


def test_timeline_workflow_has_stable_data_axis_play_range_and_export_ids() -> None:
    root = Path(__file__).parents[1]
    page = (root / "src" / "fastsim_fsr_viewer" / "static" / "index.html").read_text()
    app = (root / "src" / "fastsim_fsr_viewer" / "static" / "app.js").read_text()
    ids = {
        "rail-tab-streams",
        "rail-pane-streams",
        "stream-filter",
        "select-all",
        "select-none",
        "stream-list",
        "axis-mode",
        "timeline-dock",
        "jump-in",
        "prev-frame",
        "play",
        "play-selection",
        "next-frame",
        "jump-out",
        "play-mode",
        "play-rate",
        "timeline-status",
        "track-groups",
        "set-in",
        "set-out",
        "select-range",
        "clear-range",
        "zoom-fit",
        "zoom-out",
        "timeline-zoom",
        "zoom-in",
        "timeline-wrap",
        "track-header-scroll",
        "track-headers",
        "timeline-scroll",
        "timeline-ruler",
        "timeline-stage",
        "timeline",
        "timeline-overlay",
        "in-out-readout",
        "export-open",
        "export-dialog",
        "export-form",
        "export-format",
        "export-range",
        "export-limit",
        "export-stream",
        "export-streams",
        "export-camera",
        "export-fps",
        "export-cancel",
        "export-submit",
    }
    for element_id in ids:
        assert f'id="{element_id}"' in page
    assert ">Data</button>" in page
    assert '<option value="sim_time">' in page
    assert '<option value="frame_id">' in page
    assert '<option value="selection">' in page
    for interactive_id in {
        "stream-filter",
        "axis-mode",
        "play-selection",
        "export-open",
        "export-dialog",
        "export-form",
    }:
        assert f'$("{interactive_id}")' in app
    assert '<div class="range-tools" aria-label="Range controls">' in page
    transport = page.split('<div class="transport">', 1)[1].split('</div>\n\n      <div class="timeline-toolbar">', 1)[
        0
    ]
    for range_control in ("set-in", "set-out", "select-range", "clear-range"):
        assert f'id="{range_control}"' in transport
