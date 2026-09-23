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


def test_runtime_dependency_is_exactly_the_simulator_free_recording_format() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == "0.2.0a8"
    assert pyproject["project"]["dependencies"] == ["fastsim-recording-format[images]==0.3.4"]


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
        "camera-curve-splitter": "camera-panel curve-panel",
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


def test_scene_entities_offer_a_native_context_menu_and_detailed_current_state_dialog() -> None:
    root = Path(__file__).parents[1]
    page = (root / "src" / "fastsim_fsr_viewer" / "static" / "index.html").read_text()
    app = (root / "src" / "fastsim_fsr_viewer" / "static" / "app.js").read_text()
    geometry = (root / "src" / "fastsim_fsr_viewer" / "static" / "geometry.js").read_text()
    assert 'id="entity-context-menu"' in page
    assert 'id="entity-details-dialog"' in page
    for action in ("focus", "details", "isolate", "hide", "show-all", "copy-id", "copy-state"):
        assert f'data-entity-action="{action}"' in page
    assert "button.oncontextmenu" in app
    assert "openEntityContextMenu(entity" in app
    assert "entityDetailsPayload()" in app
    assert "renderEntityDetails()" in app
    assert 'setViewMode("geometry")' in app
    for method in (
        "focusEntity(entityId)",
        "isolateEntity(entityId)",
        "hideEntity(entityId)",
        "showEntity(entityId)",
        "showAllEntities()",
        "visibilityState(entityId)",
    ):
        assert method in geometry


def test_workspace_supports_camera_curve_geometry_and_combined_modes_with_real_multi_pickers() -> None:
    root = Path(__file__).parents[1]
    page = (root / "src" / "fastsim_fsr_viewer" / "static" / "index.html").read_text()
    app = (root / "src" / "fastsim_fsr_viewer" / "static" / "app.js").read_text()
    geometry = (root / "src" / "fastsim_fsr_viewer" / "static" / "geometry.js").read_text()
    document = (root / "src" / "fastsim_fsr_viewer" / "document.py").read_text()
    for mode in ("cameras", "curves", "geometry", "both"):
        assert f'id="view-mode-{mode}"' in page
        assert f'setViewMode("{mode}")' in app
    assert '<details id="camera-picker"' in page
    assert '<details id="curve-picker"' in page
    assert 'id="camera-picker-options"' in page
    assert 'id="curve-picker-options"' in page
    assert 'id="geometry-canvas"' in page
    assert "plugins.record.config.streams.geometry.enabled" in page
    assert "PICK_FRAGMENT_SHADER" in geometry
    assert "pickAt(clientX, clientY)" in geometry
    assert "gl.readPixels" in geometry
    assert "mapLimited([...resources.values()], 16" in geometry
    assert "_GEOMETRY_JSON_NODE_LIMIT = 2_000_000" in document
    assert "max_nodes=_GEOMETRY_JSON_NODE_LIMIT" in document
    assert "onSelect(this.selectionState())" in geometry
    assert "selectEntity(entityId)" in geometry
    assert "state.selectedGeometry = geometryWorkspace.selectEntity(entityId);" in app
    assert "current_world_pose" in geometry
    assert "onSelect: handleGeometryPick" in app
    assert 'channel: "3D geometry"' in app
    assert "mergeGeometryCatalog" in app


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
        "export-kind-recording",
        "export-kind-training",
        "export-format",
        "export-range",
        "export-limit",
        "export-stream",
        "export-streams",
        "export-camera",
        "export-cameras",
        "export-camera-mode",
        "export-fps",
        "export-dataset-name",
        "export-task",
        "export-robot-type",
        "export-action-encoding",
        "export-invalid-action-policy",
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
    assert (
        "#track-groups .tiny.ghost.active"
        in (root / "src" / "fastsim_fsr_viewer" / "static" / "styles.css").read_text()
    )
    transport = page.split('<div class="transport">', 1)[1].split('</div>\n\n      <div class="timeline-toolbar">', 1)[
        0
    ]
    for range_control in ("set-in", "set-out", "select-range", "clear-range"):
        assert f'id="{range_control}"' in transport
    assert "TIMELINE_POINTS_PER_STREAM = 100" in app
    assert "MIN_VISIBLE_TIMELINE_FRAMES = 100" in app
    assert "visibleTimelineRanges" in app
    assert 'query.set("generation"' in app
    for format_id in ("lerobot-v3", "rlds-tfds", "robomimic-hdf5", "diffusion-policy-zarr"):
        assert f'value="{format_id}"' in page
        assert f'"{format_id}"' in app
    assert ">Training datasets</strong>" in page
    assert 'setExportKind("training")' in app
    assert 'id="export-task" type="text" maxlength="4096"' in page
    assert "request.robot_type = robotType" in app
    assert "trainingFormatReady" in app
    assert "selectedCameraCount === 0" in app
    assert 'getJSON("/api/v1/export-formats")' in app
    assert "downloadTrainingJob" in app


def test_viewer_uses_the_shared_fastsim_workstation_visual_language() -> None:
    root = Path(__file__).parents[1]
    static = root / "src" / "fastsim_fsr_viewer" / "static"
    page = (static / "index.html").read_text()
    theme = (static / "studio.css").read_text()

    for token in (
        "--bg: #0f1215",
        "--workbench: #15191d",
        "--panel: #1b2025",
        "--input: #111519",
        "--canvas: #06080a",
        "--border: #30373e",
        "--border-strong: #48515a",
        "--accent: #69a7df",
    ):
        assert token in theme
    assert 'font-family: "Noto Sans CJK SC", "Segoe UI", Arial, sans-serif' in theme
    assert 'class="product-mark"' not in page
    assert 'id="recording-summary" class="recording-summary"' in page
    assert 'class="status-strip recording-metrics"' in page
    assert page.count('class="recording-metric') >= 4
    assert 'id="health" class="badge neutral"' in page
    assert 'id="button-tooltip" class="button-tooltip"' in page


def test_rich_camera_and_state_surfaces_preserve_safe_dynamic_dom_contracts() -> None:
    root = Path(__file__).parents[1]
    static = root / "src" / "fastsim_fsr_viewer" / "static"
    page = (static / "index.html").read_text()
    app = (static / "app.js").read_text()

    assert 'id="camera-selection-summary"' in page
    assert 'id="entity-state" class="entity-state"' in page
    for contract in (
        'tile.className = "camera-tile"',
        'surface.className = "camera-surface"',
        'name.className = "camera-tile-name"',
        'frame.className = "camera-frame-meta"',
        'status.className = "camera-status badge neutral"',
        "stream.kind || typeFor(stream, 1)",
        "frame.dataset.tooltip =",
        'frame.removeAttribute("title")',
        "function renderEntityState(values, root",
        "function stateValue(value, depth = 0)",
        "function installTooltips()",
    ):
        assert contract in app
    assert '$("entity-state").textContent = JSON.stringify' not in app
    assert 'document.createElement("script")' not in app
