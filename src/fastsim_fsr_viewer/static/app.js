"use strict";
import { api, getJSON, token } from "/assets/api.js";
import { createExportJob, waitForExportJob } from "/assets/export-jobs.js";
import { GeometryWorkspace } from "/assets/geometry.js";
const $ = (id) => document.getElementById(id);
const COLORS = [
  "#59d6b0",
  "#60a5fa",
  "#a78bfa",
  "#fbbf5c",
  "#fb7185",
  "#34d399",
];
const ROW_H = 38,
  RULER_H = 25,
  PLOT_PAD = 12,
  MAX_ROWS = 128,
  FRAME_CACHE_BYTES = 64 * 1024 * 1024,
  BLOB_CACHE_BYTES = 32 * 1024 * 1024,
  FRAME_PREFETCH_COUNT = 8,
  FRAME_PREFETCH_CONCURRENCY = 6,
  PLAYBACK_PREBUFFER_FRAMES = 4,
  TIMELINE_POINTS_PER_STREAM = 100,
  MIN_VISIBLE_TIMELINE_FRAMES = 100,
  LAYOUT_STORAGE_KEY = "fastsim-fsr-viewer.layout.v1";
const TRAINING_FORMAT_IDS = new Set([
  "lerobot-v3",
  "rlds-tfds",
  "robomimic-hdf5",
  "diffusion-policy-zarr",
]);
const RECORDING_FORMAT_IDS = ["fsr", "bundle", "jsonl", "csv", "mp4"];
const EXPORT_FORMAT_LABELS = new Map([
  ["fsr", "FSR subset"],
  ["bundle", "JSONL + CSV bundle"],
  ["jsonl", "JSONL"],
  ["csv", "CSV"],
  ["mp4", "MP4"],
  ["lerobot-v3", "LeRobotDataset v3"],
  ["rlds-tfds", "RLDS / TFDS"],
  ["robomimic-hdf5", "robomimic HDF5"],
  ["diffusion-policy-zarr", "Diffusion Policy Zarr"],
]);
const state = {
  streams: [],
  cameras: [],
  workspace: null,
  trainingFormats: [],
  timeline: [],
  timelineByStream: new Map(),
  timelineRequestSerial: 0,
  timelineAbort: null,
  timelineRefreshTimer: null,
  frameClocks: [],
  frameIndex: new Map(),
  clockDomain: null,
  frameDomains: [],
  simDomains: [],
  rows: [],
  selected: new Set(),
  hidden: new Set(),
  locked: new Set(),
  solo: null,
  collapsed: new Set(),
  cursor: null,
  range: null,
  axisMode: "sim_time",
  selectedPoint: null,
  dragging: null,
  zoom: 1,
  viewStart: null,
  viewMode: "cameras",
  visibleCameras: new Set(),
  cache: new Map(),
  cacheBytes: 0,
  blobCache: new Map(),
  blobCacheBytes: 0,
  framePromises: new Map(),
  frameFetchQueue: [],
  frameFetchActive: 0,
  cameraClocks: new Map(),
  cameraClockPages: new Map(),
  cameraClockPromises: new Map(),
  prefetchQueue: [],
  prefetchQueued: new Set(),
  prefetchActive: 0,
  presentedFrames: 0,
  cacheHits: 0,
  presentationStats: new Map(),
  frameScheduler: {
    running: false,
    pending: null,
    activeSignature: null,
    renderedSignature: null,
    promise: Promise.resolve(),
  },
  curveAbort: null,
  curveData: [],
  curveHover: null,
  curveHoverFrame: null,
  curveLayout: null,
  selectedEntity: null,
  selectedGeometry: null,
  selectedEntityValues: [],
  contextEntity: null,
  selectedAxis: null,
  selectedAxes: new Set(),
  currentValuesLast: 0,
  currentValuesTimer: null,
  currentValuesRunning: false,
  currentValuesPending: false,
  playing: false,
  playTimer: null,
  playbackToken: 0,
  groupOpen: new Set([
    "Robots",
    "Objects",
    "Cameras",
    "Control",
    "Events",
    "Other",
  ]),
  exportKind: "recording",
  geometry: null,
};

const geometryWorkspace = new GeometryWorkspace({
  available: $("geometry-available"),
  canvas: $("geometry-canvas"),
  status: $("geometry-status"),
  unavailable: $("geometry-unavailable"),
  onCatalog: mergeGeometryCatalog,
  onSelect: handleGeometryPick,
  onSelectionState: updateGeometrySelectionState,
});

async function boot() {
  if (!token) throw new Error("Viewer session token is missing from the URL.");
  const [health, inspect, streams, cameras, workspace, exportFormats, geometry] = await Promise.all([
    getJSON("/api/v1/health"),
    getJSON("/api/v1/inspect?gap_limit=20"),
    getJSON("/api/v1/streams"),
    getJSON("/api/v1/cameras"),
    getJSON("/api/v1/workspace"),
    getJSON("/api/v1/export-formats"),
    getJSON("/api/v1/geometry"),
  ]);
  state.streams = streams.streams;
  state.cameras = cameras.cameras;
  state.workspace = workspace;
  state.trainingFormats = exportFormats.training || [];
  state.geometry = geometry;
  geometryWorkspace.configure(geometry);
  state.streams.forEach((stream) => state.selected.add(stream.stream_id));
  state.cameras.forEach((camera) => state.visibleCameras.add(camera.camera));
  $("health").className = "badge online";
  $("health").textContent = "Verified";
  $("recording-summary").dataset.state = "ready";
  $("file-name").textContent = inspect.file.name;
  $("file-size").textContent = formatBytes(inspect.file.size_bytes);
  const integrity = String(inspect.integrity.primary_integrity || "unknown");
  $("metric-integrity").textContent = titleCase(integrity);
  $("metric-integrity").className = "";
  $("metric-integrity").dataset.tone =
    integrity === "complete" ? "online" : integrity === "degraded" ? "warning" : "neutral";
  $("metric-records").textContent = inspect.counts.records.toLocaleString();
  $("metric-records").className = "";
  $("metric-cameras").textContent = String(state.cameras.length);
  $("metric-cameras").className = "";
  $("stream-count").textContent = `${state.streams.length.toLocaleString()} available`;
  $("manifest").textContent = JSON.stringify(
    { manifest: inspect.manifest, integrity: inspect.integrity },
    null,
    2,
  );
  state.rows = buildRows();
  renderStreams();
  renderCameraPicker();
  renderHierarchy();
  renderCurvePicker();
  populateExportOptions();
  await refreshTimeline();
  await loadInitialCameraClocks();
  await requestFrames();
}

function buildRows() {
  const rows = [],
    represented = new Set(),
    semantic =
      state.workspace?.series?.filter((item) => item.kind === "observation") ||
      [];
  semantic.forEach((item, index) => {
    represented.add(item.stream_id);
    rows.push({
      id: item.field || `${item.stream_id}:${item.component || 0}`,
      stream: state.streams.find(
        (stream) => stream.stream_id === item.stream_id,
      ) || { stream_id: item.stream_id, attributes: {} },
      group: item.entity_id?.startsWith("robots.")
        ? "Robots"
        : item.entity_id?.startsWith("objects.")
          ? "Objects"
          : item.entity_id?.startsWith("sensors.")
            ? "Cameras"
            : "Other",
      component: item.component || 0,
      count: 1,
      color: COLORS[index % COLORS.length],
      name: item.label,
      path: item.path || item.stream_id,
      entityId: item.entity_id,
      type: "observation",
      unit: item.unit || "—",
      current: "—",
    });
  });

  const groupPriority = {
    Control: 0,
    Robots: 1,
    Objects: 2,
    Events: 3,
    Cameras: 4,
    Other: 5,
  };
  const remaining = state.streams
    .filter((stream) => !represented.has(stream.stream_id))
    .sort(
      (left, right) =>
        groupPriority[groupFor(left)] - groupPriority[groupFor(right)] ||
        left.stream_id.localeCompare(right.stream_id),
    );
  remaining.forEach((stream, streamIndex) => {
    const group = groupFor(stream),
      shape = stream.attributes?.shape,
      values =
        Array.isArray(shape) &&
        shape.length === 1 &&
        shape[0] > 1 &&
        shape[0] <= 8
          ? shape[0]
          : 1;
    for (let component = 0; component < values; component += 1) {
      rows.push({
        id: `${stream.stream_id}:${component}`,
        stream,
        group,
        component,
        count: values,
        color: COLORS[(semantic.length + streamIndex + component) % COLORS.length],
        name: readable(stream, component, values),
        path: component
          ? `${stream.stream_id}.value.${component}`
          : stream.stream_id,
        type: typeFor(stream, values),
        unit: stream.attributes?.unit || stream.attributes?.units || "—",
        current: "—",
      });
    }
  });
  return rows.slice(0, MAX_ROWS);
}
function groupFor(stream) {
  const id = stream.stream_id;
  if (id.startsWith("robots.")) return "Robots";
  if (id.startsWith("objects.")) return "Objects";
  if (id.startsWith("cameras.")) return "Cameras";
  if (id.startsWith("control.")) return "Control";
  if (id.includes("event") || id.startsWith("run.")) return "Events";
  return "Other";
}
function readable(stream, component, count) {
  const tail = stream.stream_id.split(".").slice(-2).join(" · ");
  if (count === 1) return tail;
  const labels = stream.stream_id.includes("joint")
    ? [
        "joint 1",
        "joint 2",
        "joint 3",
        "joint 4",
        "joint 5",
        "joint 6",
        "joint 7",
        "joint 8",
      ]
    : ["x", "y", "z", "w", "value 4", "value 5", "value 6", "value 7"];
  return `${tail}.${labels[component]}`;
}
function typeFor(stream, count) {
  if (stream.media_type === "image/rgb") return "image";
  if (stream.kind?.includes("control")) return "control";
  if (stream.kind?.includes("event") || stream.kind === "lifecycle")
    return "event";
  return count > 1 ? "vector" : "scalar";
}
function renderStreams() {
  const root = $("stream-list");
  root.replaceChildren();
  const filter = $("stream-filter").value.toLowerCase();
  state.streams
    .filter((stream) => stream.stream_id.toLowerCase().includes(filter))
    .forEach((stream) => {
      const row = document.createElement("label");
      row.className = "stream-item";
      row.title = `${stream.stream_id}\nChecked: visible on Timeline and Curves. Hidden channels remain in the FSR file.`;
      const check = document.createElement("input");
      check.type = "checkbox";
      check.checked = state.selected.has(stream.stream_id);
      check.setAttribute("aria-label", `Show ${stream.stream_id} on timeline`);
      check.onchange = () => {
        check.checked
          ? state.selected.add(stream.stream_id)
          : state.selected.delete(stream.stream_id);
        renderCurvePicker();
        refreshTimeline().then(refreshCurves).catch(showError);
      };
      const copy = document.createElement("span"),
        name = document.createElement("strong"),
        kind = document.createElement("span");
      copy.className = "stream-copy";
      name.className = "stream-name";
      name.textContent = stream.stream_id;
      kind.className = "stream-kind";
      kind.dataset.kind = groupFor(stream).toLowerCase();
      kind.textContent = `${titleCase(stream.kind || typeFor(stream, 1))} / ${Number(stream.record_count || 0).toLocaleString()} records`;
      copy.append(name, kind);
      row.append(check, copy);
      root.append(row);
    });
}
function renderCameraPicker() {
  const options = $("camera-picker-options"),
    count = state.visibleCameras.size;
  options.replaceChildren();
  state.cameras.forEach((camera) => {
    const option = document.createElement("label"),
      check = document.createElement("input"),
      text = document.createElement("span");
    option.className = "multi-picker-option";
    check.type = "checkbox";
    check.checked = state.visibleCameras.has(camera.camera);
    check.setAttribute("aria-label", `Show camera ${camera.camera}`);
    check.onchange = () => {
      check.checked
        ? state.visibleCameras.add(camera.camera)
        : state.visibleCameras.delete(camera.camera);
      renderCameraPicker();
      requestFrames();
    };
    text.textContent = `${camera.camera} · ${camera.frame_count} frames`;
    text.title = camera.camera;
    option.append(check, text);
    options.append(option);
  });
  $("camera-picker-label").textContent =
    count === state.cameras.length && count
      ? `All cameras (${count})`
      : count
        ? `${count} camera${count === 1 ? "" : "s"}`
        : "No cameras";
  $("camera-selection-summary").textContent = state.cameras.length
    ? `${count} of ${state.cameras.length} visible`
    : "No RGB streams in this recording";
}

function titleCase(value) {
  return String(value || "")
    .replace(/[._-]+/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

function entityKindLabel(kind) {
  return {
    robots: "Robot",
    objects: "Object",
    entities: "Entity",
    scenes: "Scene",
    sensors: "Sensor",
    recording: "FSR",
  }[kind] || titleCase(kind || "Entity");
}

function stateScalar(value) {
  const node = document.createElement("code");
  node.className = "state-value";
  node.dataset.type = value === null ? "null" : typeof value;
  node.textContent = value === null ? "null" : typeof value === "string" ? value : String(value);
  return node;
}

function stateValue(value, depth = 0) {
  if (value === null || typeof value !== "object") return stateScalar(value);
  if (depth >= 3) {
    const serialized = JSON.stringify(value),
      bounded = serialized.length > 2_048 ? `${serialized.slice(0, 2_048)}…` : serialized,
      fallback = stateScalar(bounded);
    fallback.dataset.type = "summary";
    return fallback;
  }
  if (Array.isArray(value)) {
    const simple = value.every((item) => item === null || typeof item !== "object"),
      root = document.createElement(simple ? "div" : "ol");
    root.className = simple ? "state-array" : "state-list";
    value.slice(0, simple ? 48 : 16).forEach((item, index) => {
      if (simple) {
        const token = stateScalar(item);
        token.title = `Index ${index}`;
        root.append(token);
      } else {
        const row = document.createElement("li");
        row.append(stateValue(item, depth + 1));
        root.append(row);
      }
    });
    if (value.length > (simple ? 48 : 16)) {
      const omitted = document.createElement(simple ? "span" : "li");
      omitted.className = "state-omitted";
      omitted.textContent = `+${value.length - (simple ? 48 : 16)} more`;
      root.append(omitted);
    }
    return root;
  }
  const fields = document.createElement("dl"),
    entries = Object.entries(value);
  fields.className = "state-fields";
  entries
    .slice(0, 32)
    .forEach(([key, nested]) => {
      const row = document.createElement("div"),
        term = document.createElement("dt"),
        detail = document.createElement("dd");
      term.textContent = key;
      detail.append(stateValue(nested, depth + 1));
      row.append(term, detail);
      fields.append(row);
    });
  if (entries.length > 32) {
    const row = document.createElement("div"),
      term = document.createElement("dt"),
      detail = document.createElement("dd");
    term.textContent = "More";
    detail.append(stateScalar(`${entries.length - 32} fields omitted`));
    row.append(term, detail);
    fields.append(row);
  }
  return fields;
}

function renderStateMessage(title, detail, tone = "neutral", root = $("entity-state")) {
  const message = document.createElement("div"),
    heading = document.createElement("strong"),
    copy = document.createElement("span");
  message.className = `empty-state compact ${tone}`;
  heading.textContent = title;
  copy.textContent = detail;
  message.append(heading, copy);
  root.replaceChildren(message);
}

function renderEntityState(values, root = $("entity-state")) {
  root.replaceChildren();
  if (!Array.isArray(values) || !values.length) {
    renderStateMessage("No recorded state", "No value was committed for this entity at the current position.");
    return;
  }
  values.forEach((item, index) => {
    const card = document.createElement("article"),
      header = document.createElement("header"),
      title = document.createElement("strong"),
      meta = document.createElement("span"),
      body = document.createElement("div"),
      label = item?.channel || item?.stream_id || item?.track?.name || `Record ${index + 1}`,
      unit = item?.unit,
      shape = Array.isArray(item?.shape) ? item.shape.join(" × ") : null,
      value = Object.hasOwn(item || {}, "value")
        ? item.value
        : Object.hasOwn(item || {}, "record")
          ? item.record
          : item;
    card.className = "state-card";
    title.textContent = label;
    meta.textContent = [shape ? `${shape} values` : null, unit && unit !== "—" ? unit : null]
      .filter(Boolean)
      .join(" · ");
    body.className = "state-card-body";
    body.append(stateValue(value));
    header.append(title, meta);
    card.append(header, body);
    root.append(card);
  });
}

function mergeGeometryCatalog(entries) {
  if (!state.workspace || !Array.isArray(entries)) return;
  const hierarchy = Array.isArray(state.workspace.hierarchy) ? state.workspace.hierarchy : [],
    known = new Set(hierarchy.map((item) => item.id));
  entries.forEach((entry) => {
    const id = entry?.entity_id;
    if (typeof id !== "string" || !id || known.has(id)) return;
    const parts = id.split("."),
      label = parts.at(-1) || id,
      kind = parts.length > 1 ? parts[0] : "entities";
    hierarchy.push({ id, label, kind, children: [] });
    known.add(id);
  });
  hierarchy.sort((left, right) => left.id.localeCompare(right.id));
  state.workspace.hierarchy = hierarchy;
  renderHierarchy();
}

function geometryStateRecord(selection) {
  if (!selection) return null;
  return {
    channel: "3D geometry",
    value: {
      entity_id: selection.entity_id,
      geometry_id: selection.geometry_id,
      link_id: selection.link_id,
      representation: selection.representation,
      purpose: selection.purpose,
      motion_class: selection.motion_class,
      scale_xyz: selection.scale_xyz,
      current_world_pose: selection.current_world_pose,
      initial_world_pose: selection.initial_world_pose,
      local_pose: selection.local_pose,
      generation: selection.generation,
      sim_tick: selection.sim_tick,
      sim_time_s: selection.sim_time_s,
    },
  };
}

function renderSelectedState() {
  const geometry = geometryStateRecord(state.selectedGeometry),
    values = geometry ? [geometry, ...state.selectedEntityValues] : state.selectedEntityValues;
  if (values.length) renderEntityState(values);
  else if (state.selectedEntity)
    renderStateMessage("No recorded state", "No value was committed for this entity at the current position.");
  else renderStateMessage("No entity selected", "Select an object in the 3D scene or Scene hierarchy to inspect it.");
  if ($("entity-details-dialog").open) renderEntityDetails();
}

async function loadSelectedEntityState() {
  const item = semanticClock(),
    entity = state.selectedEntity;
  if (!item || !entity) {
    state.selectedEntityValues = [];
    renderSelectedState();
    return;
  }
  const query = new URLSearchParams({
    entity,
    generation: String(item.generation),
    tick: String(item.tick),
    limit: "32",
  });
  const data = await getJSON(`/api/v1/entity-state?${query}`);
  if (state.selectedEntity !== entity) return;
  state.selectedEntityValues = Array.isArray(data.values) ? data.values : [];
  renderSelectedState();
}

async function handleGeometryPick(selection) {
  state.selectedGeometry = selection;
  state.selectedEntity = selection?.entity_id || null;
  state.selectedEntityValues = [];
  renderHierarchy();
  state.selectedAxis = null;
  state.selectedAxes.clear();
  renderCurvePicker();
  refreshCurves().catch(showError);
  renderSelectedState();
  if (!selection) return;
  try {
    await loadSelectedEntityState();
  } catch (error) {
    renderSelectedState();
    showError(error);
  }
}

function updateGeometrySelectionState(selection) {
  if (!selection || selection.geometry_id !== state.selectedGeometry?.geometry_id) return;
  state.selectedGeometry = selection;
  renderSelectedState();
}

async function selectHierarchyEntity(entityId) {
  state.selectedEntity = entityId;
  state.selectedGeometry = geometryWorkspace.selectEntity(entityId);
  state.selectedEntityValues = [];
  renderHierarchy();
  state.selectedAxis = null;
  state.selectedAxes.clear();
  renderCurvePicker();
  refreshCurves().catch(showError);
  renderStateMessage("Loading state", "Reading the selected entity at the current recording position.");
  try {
    await loadSelectedEntityState();
  } catch (error) {
    renderStateMessage("State unavailable", error.message || String(error), "error");
    showError(error);
  }
}

function renderHierarchy() {
  const root = $("hierarchy");
  root.replaceChildren();
  const values = state.workspace.hierarchy.length
    ? state.workspace.hierarchy
    : [{ id: "recording", label: "Recording", kind: "FSR" }];
  $("entity-count").textContent = `${values.length} ${values.length === 1 ? "entity" : "entities"}`;
  values.forEach((entity) => {
    const button = document.createElement("button");
    button.className = `entity-row${state.selectedEntity === entity.id ? " selected" : ""}`;
    button.dataset.kind = entity.kind || "entities";
    button.setAttribute("aria-pressed", String(state.selectedEntity === entity.id));
    const kind = document.createElement("span"),
      copy = document.createElement("span"),
      label = document.createElement("strong"),
      path = document.createElement("span");
    kind.className = "entity-kind";
    kind.textContent = entityKindLabel(entity.kind);
    copy.className = "entity-copy";
    label.textContent = entity.label;
    path.textContent = entity.id;
    copy.append(label, path);
    button.append(kind, copy);
    button.onclick = () => selectHierarchyEntity(entity.id);
    button.oncontextmenu = (event) => {
      event.preventDefault();
      event.stopPropagation();
      selectHierarchyEntity(entity.id).catch(showError);
      openEntityContextMenu(entity, event.clientX, event.clientY, button);
    };
    button.classList.toggle("context-target", state.contextEntity?.id === entity.id);
    root.append(button);
  });
}

function hierarchyEntity(entityId) {
  return state.workspace?.hierarchy?.find((entity) => entity.id === entityId) || {
    id: entityId,
    label: entityId?.split(".").at(-1) || entityId || "Entity",
    kind: "entities",
  };
}

function selectedStateRecords() {
  const geometry = geometryStateRecord(state.selectedGeometry);
  return geometry ? [geometry, ...state.selectedEntityValues] : [...state.selectedEntityValues];
}

function entityDetailsPayload() {
  const entity = hierarchyEntity(state.selectedEntity),
    clock = semanticClock();
  return {
    entity: {
      id: entity.id,
      label: entity.label,
      kind: entity.kind || "entities",
      metadata: entity,
    },
    cursor: clock
      ? {
          generation: clock.generation,
          sim_tick: clock.tick,
          sim_time_s: clock.sim_time_s,
          record_sequence: clock.record_sequence,
        }
      : null,
    values: selectedStateRecords(),
  };
}

function renderEntityDetails() {
  if (!state.selectedEntity) return;
  const payload = entityDetailsPayload(),
    entity = payload.entity,
    cursor = payload.cursor,
    root = $("entity-details-state");
  $("entity-details-title").textContent = `${entity.label} details`;
  $("entity-details-name").textContent = entity.label;
  $("entity-details-id").textContent = entity.id;
  $("entity-details-kind").textContent = entityKindLabel(entity.kind);
  $("entity-details-generation").textContent = cursor?.generation ?? "—";
  $("entity-details-tick").textContent = cursor?.sim_tick ?? "—";
  $("entity-details-time").textContent = Number.isFinite(cursor?.sim_time_s)
    ? `${cursor.sim_time_s.toFixed(4)} s`
    : "—";
  if (payload.values.length) renderEntityState(payload.values, root);
  else renderStateMessage("No recorded state", "No value was committed for this entity at the current position.", "neutral", root);
  $("entity-details-json").textContent = JSON.stringify(payload, null, 2);
}

function openEntityDetails() {
  if (!state.selectedEntity) return;
  renderEntityDetails();
  const dialog = $("entity-details-dialog");
  if (!dialog.open) dialog.showModal();
}

function closeEntityDetails() {
  const dialog = $("entity-details-dialog");
  if (dialog.open) dialog.close();
}

function closeEntityContextMenu() {
  const menu = $("entity-context-menu");
  if (menu.hidden) return;
  menu.hidden = true;
  state.contextEntity = null;
  renderHierarchy();
}

function openEntityContextMenu(entity, clientX, clientY, anchor) {
  const menu = $("entity-context-menu"),
    rect = anchor.getBoundingClientRect(),
    x = clientX || rect.left + Math.min(40, rect.width / 2),
    y = clientY || rect.top + Math.min(30, rect.height / 2),
    geometryAvailable = Boolean(state.geometry?.available),
    visibility = geometryWorkspace.visibilityState(entity.id);
  state.contextEntity = entity;
  $("entity-context-name").textContent = entity.label;
  $("entity-context-id").textContent = entity.id;
  menu.querySelector('[data-entity-action="focus"]').disabled = !geometryAvailable;
  menu.querySelector('[data-entity-action="isolate"]').disabled = !geometryAvailable;
  menu.querySelector('[data-entity-action="hide"]').disabled = !geometryAvailable;
  menu.querySelector('[data-entity-action="show-all"]').disabled = !visibility.filtered;
  menu.querySelector('[data-entity-action="isolate"]').textContent = visibility.isolated
    ? "Exit isolation"
    : "Isolate in 3D";
  menu.querySelector('[data-entity-action="hide"]').textContent = visibility.hidden
    ? "Show in 3D"
    : "Hide in 3D";
  menu.hidden = false;
  menu.style.left = "0px";
  menu.style.top = "0px";
  const bounds = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(6, Math.min(window.innerWidth - bounds.width - 6, x))}px`;
  menu.style.top = `${Math.max(6, Math.min(window.innerHeight - bounds.height - 6, y))}px`;
  renderHierarchy();
  menu.querySelector('button:not(:disabled)')?.focus({ preventScroll: true });
}

async function activateGeometryEntity(entityId) {
  if (!state.geometry?.available) {
    toast("This recording does not contain 3D geometry.");
    return false;
  }
  setViewMode("geometry");
  await geometryWorkspace.activate();
  await updateGeometryAtCursor();
  state.selectedGeometry = geometryWorkspace.selectEntity(entityId);
  renderSelectedState();
  return geometryWorkspace.visibilityState(entityId).available;
}

async function copyText(text, message) {
  let copied = false;
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch (_) {
      copied = false;
    }
  }
  if (!copied) {
    const input = document.createElement("textarea");
    input.value = text;
    input.setAttribute("readonly", "");
    input.style.position = "fixed";
    input.style.opacity = "0";
    document.body.append(input);
    input.select();
    try {
      copied = document.execCommand("copy");
    } finally {
      input.remove();
    }
  }
  if (!copied) throw new Error("The browser did not allow clipboard access.");
  toast(message);
}

async function runEntityAction(action, entity) {
  const entityId = entity.id;
  if (action === "details") {
    openEntityDetails();
    return;
  }
  if (action === "copy-id") {
    await copyText(entityId, "Entity ID copied.");
    return;
  }
  if (action === "copy-state") {
    await copyText(JSON.stringify(entityDetailsPayload(), null, 2), "Current entity state copied.");
    return;
  }
  if (!(await activateGeometryEntity(entityId))) {
    toast("This entity has no recorded 3D geometry.");
    return;
  }
  const visibility = geometryWorkspace.visibilityState(entityId);
  if (action === "focus") {
    geometryWorkspace.focusEntity(entityId);
    toast(`Focused ${entity.label}.`);
  } else if (action === "isolate") {
    if (visibility.isolated) {
      geometryWorkspace.showAllEntities();
      toast("All entities are visible.");
    } else {
      geometryWorkspace.isolateEntity(entityId);
      toast(`Isolated ${entity.label}.`);
    }
  } else if (action === "hide") {
    if (visibility.hidden) {
      geometryWorkspace.showEntity(entityId);
      toast(`${entity.label} is visible.`);
    } else {
      geometryWorkspace.hideEntity(entityId);
      toast(`${entity.label} is hidden in the 3D view.`);
    }
  } else if (action === "show-all") {
    geometryWorkspace.showAllEntities();
    toast("All entities are visible.");
  }
}

async function refreshTimeline() {
  const serial = ++state.timelineRequestSerial;
  state.timelineAbort?.abort();
  const controller = new AbortController();
  state.timelineAbort = controller;
  if (!state.selected.size) {
    state.timeline = [];
    state.timelineByStream = new Map();
    state.frameClocks = [];
    state.frameIndex = new Map();
    state.rows = buildRows();
    $("timeline-status").textContent = "0 records / 0 tracks";
    renderTrackHeaders();
    drawTimeline();
    syncCursor();
    return;
  }
  const ranges = state.clockDomain && state.zoom > 1 ? visibleTimelineRanges() : [],
    queries = (ranges.length ? ranges : [null]).map((range) => {
      const query = new URLSearchParams({
        points_per_stream: String(TIMELINE_POINTS_PER_STREAM),
        include_gaps: "true",
      });
      if (state.selected.size !== state.streams.length)
        state.selected.forEach((id) => query.append("stream", id));
      if (range) {
        query.set("generation", String(range.generation));
        if (state.axisMode === "frame_id") {
          query.set("start_tick", String(range.start));
          query.set("end_tick", String(range.end));
        } else {
          query.set("start_time", String(range.start));
          query.set("end_time", String(range.end));
        }
      }
      return query;
    });
  let pages;
  try {
    pages = await Promise.all(
      queries.map((query) =>
        api(`/api/v1/timeline-overview?${query}`, {
          signal: controller.signal,
        }).then((response) => response.json()),
      ),
    );
  } catch (error) {
    if (error?.name === "AbortError") return;
    throw error;
  }
  if (serial !== state.timelineRequestSerial) return;
  const merged = pages.flatMap((page) => page.items),
    items = limitTimelinePoints(merged, TIMELINE_POINTS_PER_STREAM),
    data = {
      items,
      source_record_count: pages.reduce(
        (total, page) =>
          total + (page.source_record_count ?? page.items.length),
        0,
      ),
      sampled: pages.some((page) => page.sampled) || items.length < merged.length,
      domain: pages[0]?.domain || state.clockDomain,
    };
  state.timeline = data.items;
  state.timelineByStream = new Map();
  state.timeline.forEach((item) => {
    const values = state.timelineByStream.get(item.stream_id) || [];
    values.push(item);
    state.timelineByStream.set(item.stream_id, values);
  });
  state.clockDomain = data.domain || null;
  state.frameDomains = data.domain?.generations || [];
  state.simDomains = data.domain?.generations || [];
  buildFrameClockIndex();
  updateTimelineZoomControls();
  if (
    state.axisMode === "sim_time" &&
    !state.timeline.some((item) => Number.isFinite(item.sim_time_s))
  ) {
    state.axisMode = "frame_id";
    $("axis-mode").value = "frame_id";
  }
  if (state.cursor === null) {
    const first = state.cameras[0]?.first;
    state.cursor = Number.isFinite(first?.sim_time_s)
      ? itemValue(first)
      : axis().min;
    const full = axis();
    state.range = { in: full.min, out: full.max };
  }
  $("timeline-status").textContent =
    `${(data.source_record_count ?? data.items.length).toLocaleString()} records / ${visibleRows().length} tracks${data.sampled ? " / overview" : ""}`;
  renderTrackHeaders();
  drawTimeline();
  syncCursor();
}

function visibleTimelineRanges() {
  const a = axis(),
    domains = state.axisMode === "frame_id" ? state.frameDomains : state.simDomains,
    ranges = [];
  domains.forEach((domain) => {
    const domainStart =
        state.axisMode === "frame_id" ? domain.offset : domain.time_offset_s,
      domainLength =
        state.axisMode === "frame_id"
          ? domain.max_tick - domain.min_tick
          : domain.max_sim_time_s - domain.min_sim_time_s,
      domainEnd = domainStart + domainLength;
    if (
      !Number.isFinite(domainStart) ||
      !Number.isFinite(domainLength) ||
      domainEnd < a.start ||
      domainStart > a.end
    )
      return;
    const localMinimum =
        state.axisMode === "frame_id" ? domain.min_tick : domain.min_sim_time_s,
      localStart = localMinimum + Math.max(0, a.start - domainStart),
      localEnd = localMinimum + Math.min(domainLength, a.end - domainStart);
    ranges.push({
      generation: domain.generation,
      start:
        state.axisMode === "frame_id" ? Math.floor(localStart) : localStart,
      end: state.axisMode === "frame_id" ? Math.ceil(localEnd) : localEnd,
    });
  });
  return ranges;
}

function evenlySample(items, limit) {
  if (items.length <= limit) return items;
  const sampled = [];
  for (let index = 0; index < limit; index += 1)
    sampled.push(
      items[Math.round((index * (items.length - 1)) / (limit - 1))],
    );
  return sampled;
}

function limitTimelinePoints(items, limit) {
  const grouped = new Map();
  items.forEach((item) => {
    const stream = grouped.get(item.stream_id) || [];
    stream.push(item);
    grouped.set(item.stream_id, stream);
  });
  return [...grouped.values()]
    .flatMap((stream) => evenlySample(stream, limit))
    .sort((left, right) => left.record_sequence - right.record_sequence);
}

function scheduleTimelineRefresh(delay = 90) {
  clearTimeout(state.timelineRefreshTimer);
  state.timelineRefreshTimer = setTimeout(() => {
    state.timelineRefreshTimer = null;
    refreshTimeline().catch(showError);
  }, delay);
}
function buildFrameClockIndex() {
  const clocks = new Map();
  state.timeline.forEach((item) => {
    if (!Number.isFinite(item.generation) || !Number.isFinite(item.tick)) return;
    const key = `${item.generation}:${item.tick}`;
    if (!clocks.has(key))
      clocks.set(key, {
        key,
        generation: item.generation,
        tick: item.tick,
        sim_time_s: item.sim_time_s,
        record_sequence: item.record_sequence,
      });
  });
  state.frameClocks = [...clocks.values()].sort(
    (left, right) => left.record_sequence - right.record_sequence,
  );
  state.frameIndex = new Map(
    state.frameClocks.map((clock, index) => [clock.key, index]),
  );
}
function visibleRows() {
  return state.rows.filter(
    (row) =>
      state.selected.has(row.stream.stream_id) &&
      !state.hidden.has(row.id) &&
      (!state.solo || state.solo === row.id) &&
      state.groupOpen.has(row.group),
  );
}
function axis() {
  const values = state.timeline.map(itemValue).filter(Number.isFinite);
  const domainMin =
      state.axisMode === "frame_id"
        ? state.clockDomain?.frame_count
          ? 0
          : null
        : Number.isFinite(state.clockDomain?.simulation_duration_s)
          ? 0
          : null,
    domainMax =
      state.axisMode === "frame_id"
        ? state.clockDomain?.frame_count
          ? state.clockDomain.frame_count - 1
          : null
        : state.clockDomain?.simulation_duration_s,
    min = Number.isFinite(domainMin)
      ? domainMin
      : values.length
        ? Math.min(...values)
        : 0,
    max = Number.isFinite(domainMax)
      ? domainMax
      : values.length
        ? Math.max(...values)
        : 1,
    span = Math.max(max - min, 0.0001),
    shown = span / state.zoom,
    latestStart = Math.max(min, max - shown),
    start = Math.max(min, Math.min(latestStart, state.viewStart ?? min));
  state.viewStart = start;
  return { min, max, start, end: start + shown, span, shown };
}
function xFor(value, width, a) {
  return (
    PLOT_PAD + ((value - a.start) / (a.end - a.start)) * (width - PLOT_PAD * 2)
  );
}
function valueFor(x, width, a) {
  return (
    a.start +
    Math.max(0, Math.min(1, (x - PLOT_PAD) / (width - PLOT_PAD * 2))) *
      (a.end - a.start)
  );
}
function itemValue(item, mode = state.axisMode) {
  if (mode === "frame_id") {
    const domain = state.frameDomains.find(
      (candidate) => candidate.generation === item.generation,
    );
    if (domain && Number.isFinite(item.tick))
      return domain.offset + item.tick - domain.min_tick;
    const ordinal = state.frameIndex.get(`${item.generation}:${item.tick}`);
    return Number.isFinite(ordinal) ? ordinal : Number.NaN;
  }
  if (!Number.isFinite(item.sim_time_s)) return Number.NaN;
  const domain = state.simDomains.find(
    (candidate) => candidate.generation === item.generation,
  );
  return domain && Number.isFinite(domain.min_sim_time_s)
    ? domain.time_offset_s + item.sim_time_s - domain.min_sim_time_s
    : item.sim_time_s;
}
function niceScaleStep(span, targetCount, integer) {
  const raw = Math.max(span / Math.max(1, targetCount), Number.EPSILON),
    magnitude = 10 ** Math.floor(Math.log10(raw)),
    normalized = raw / magnitude,
    multiple = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10,
    step = multiple * magnitude;
  return integer ? Math.max(1, Math.ceil(step)) : step;
}
function scaleTicks(a, width) {
  const step = niceScaleStep(
      a.end - a.start,
      Math.max(2, Math.floor(width / 105)),
      state.axisMode === "frame_id",
    ),
    values = [],
    first = Math.ceil(a.start / step) * step;
  for (let value = first; value <= a.end + step * 0.0001; value += step)
    values.push(value);
  return { step, values };
}
function axisText(value, compact = false) {
  if (!Number.isFinite(value)) return "—";
  if (state.axisMode === "frame_id") {
    const domain =
      state.frameDomains.find(
        (candidate) =>
          value >= candidate.offset &&
          value <= candidate.offset + candidate.max_tick - candidate.min_tick,
      ) || state.frameDomains.at(-1);
    if (!domain) return "Frame —";
    const tick = domain.min_tick + Math.round(value - domain.offset);
    return state.frameDomains.length > 1
      ? `G${domain.generation}/F${tick}`
      : `#${tick}`;
  }
  const decimals = compact ? (Math.abs(value) < 10 ? 2 : 1) : 3;
  return `${value.toFixed(decimals)} s`;
}
function axisTickText(value, step) {
  if (state.axisMode === "frame_id") return axisText(value, true);
  const decimals = Math.max(
    0,
    Math.min(6, Math.ceil(-Math.log10(Math.max(step, 0.000001))) + 1),
  );
  return `${value.toFixed(decimals)} s`;
}
function setTimelineZoom(value, anchor = state.cursor) {
  const before = axis(),
    ratio = Math.max(
      0,
      Math.min(1, (anchor - before.start) / Math.max(before.shown, Number.EPSILON)),
    );
  state.zoom = Math.max(
    1,
    Math.min(maxTimelineZoom(), Number(value) || 1),
  );
  const shown = before.span / state.zoom,
    latestStart = Math.max(before.min, before.max - shown);
  state.viewStart = Math.max(
    before.min,
    Math.min(latestStart, anchor - shown * ratio),
  );
  updateTimelineZoomControls();
  drawTimeline();
  drawCurves();
  scheduleTimelineRefresh();
}
function panTimeline(fraction) {
  const a = axis(),
    latestStart = Math.max(a.min, a.max - a.shown);
  state.viewStart = Math.max(
    a.min,
    Math.min(latestStart, a.start + a.shown * fraction),
  );
  drawTimeline();
  drawCurves();
  scheduleTimelineRefresh();
}
function maxTimelineZoom() {
  const count = state.clockDomain?.frame_count || state.frameClocks.length;
  return count > MIN_VISIBLE_TIMELINE_FRAMES
    ? (count - 1) / (MIN_VISIBLE_TIMELINE_FRAMES - 1)
    : 1;
}
function updateTimelineZoomControls() {
  const maximum = maxTimelineZoom(),
    input = $("timeline-zoom");
  if (state.zoom > maximum) state.zoom = maximum;
  input.max = String(maximum);
  input.value = String(state.zoom);
  $("zoom-in").disabled = state.zoom >= maximum - Number.EPSILON;
  $("zoom-out").disabled = state.zoom <= 1 + Number.EPSILON;
  input.disabled = maximum <= 1;
  input.title =
    maximum <= 1
      ? "The complete recording already contains at most 100 frames"
      : "Zoom stops when approximately 100 simulation frames remain visible";
}
function ensureCursorVisible() {
  const a = axis();
  if (state.cursor < a.start)
    state.viewStart = Math.max(a.min, state.cursor - a.shown * 0.08);
  else if (state.cursor > a.end)
    state.viewStart = Math.min(
      Math.max(a.min, a.max - a.shown),
      state.cursor - a.shown * 0.92,
    );
}
function drawRuler(width, a, ticks) {
  const canvas = $("timeline-ruler"),
    ratio = devicePixelRatio || 1;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${RULER_H}px`;
  if (canvas.width !== width * ratio) canvas.width = width * ratio;
  if (canvas.height !== RULER_H * ratio) canvas.height = RULER_H * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = "#1b2025";
  ctx.fillRect(0, 0, width, RULER_H);
  ctx.strokeStyle = "#48515a";
  ctx.beginPath();
  ctx.moveTo(0, RULER_H - 0.5);
  ctx.lineTo(width, RULER_H - 0.5);
  ctx.stroke();
  ctx.font = '10px "DejaVu Sans Mono", monospace';
  ctx.textBaseline = "top";
  ticks.values.forEach((value) => {
    const x = xFor(value, width, a);
    ctx.strokeStyle = "#66717a";
    ctx.beginPath();
    ctx.moveTo(x + 0.5, RULER_H - 7);
    ctx.lineTo(x + 0.5, RULER_H);
    ctx.stroke();
    ctx.fillStyle = "#b9c1c8";
    ctx.fillText(
      axisTickText(value, ticks.step),
      Math.min(width - 70, x + 4),
      4,
    );
  });
  if (state.range) {
    const left = xFor(state.range.in, width, a),
      right = xFor(state.range.out, width, a);
    ctx.fillStyle = "#60a5fa";
    ctx.beginPath();
    ctx.moveTo(left, RULER_H - 13);
    ctx.lineTo(left - 7, RULER_H - 2);
    ctx.lineTo(left + 7, RULER_H - 2);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(right, 13);
    ctx.lineTo(right - 7, 2);
    ctx.lineTo(right + 7, 2);
    ctx.closePath();
    ctx.fill();
  }
  const playhead = xFor(state.cursor, width, a);
  ctx.strokeStyle = "#ff4d4f";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(playhead, 0);
  ctx.lineTo(playhead, RULER_H);
  ctx.stroke();
  canvas.dataset.axis = state.axisMode;
  canvas.dataset.playheadColor = "#ff4d4f";
}
function drawTimeline() {
  const canvas = $("timeline"),
    scroll = $("timeline-scroll"),
    rows = visibleRows(),
    a = axis(),
    width = Math.max(scroll.clientWidth, 1100),
    height = Math.max(210, rows.length * ROW_H),
    ratio = devicePixelRatio || 1,
    ticks = scaleTicks(a, width);
  drawRuler(width, a, ticks);
  const stage = $("timeline-stage");
  stage.style.width = `${width}px`;
  stage.style.height = `${height}px`;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  if (canvas.width !== width * ratio) canvas.width = width * ratio;
  if (canvas.height !== height * ratio) canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = "#111519";
  ctx.fillRect(0, 0, width, height);
  if (state.range) {
    const left = xFor(state.range.in, width, a),
      right = xFor(state.range.out, width, a);
    ctx.fillStyle = "#60a5fa18";
    ctx.fillRect(left, 0, right - left, height);
  }
  ctx.strokeStyle = "#30373e";
  ctx.lineWidth = 1;
  ticks.values.forEach((value) => {
    const x = xFor(value, width, a);
    ctx.beginPath();
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, height);
    ctx.stroke();
  });
  rows.forEach((row, index) => {
    const y = index * ROW_H + ROW_H / 2;
    ctx.strokeStyle = "#293138";
    ctx.beginPath();
    ctx.moveTo(0, (index + 1) * ROW_H - 0.5);
    ctx.lineTo(width, (index + 1) * ROW_H - 0.5);
    ctx.stroke();
    (state.timelineByStream.get(row.stream.stream_id) || []).forEach((item) => {
      if (item.stream_id !== row.stream.stream_id) return;
      const x = xFor(itemValue(item), width, a);
      if (x < 0 || x > width) return;
      ctx.fillStyle = row.color;
      ctx.beginPath();
      ctx.arc(x, y, row.type === "image" ? 3.5 : 2.1, 0, Math.PI * 2);
      ctx.fill();
      if (
        state.selectedPoint?.stream_id === item.stream_id &&
        state.selectedPoint?.record_sequence === item.record_sequence &&
        state.selectedPoint?.row_id === row.id
      ) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
    });
  });
  if (state.range) {
    const left = xFor(state.range.in, width, a),
      right = xFor(state.range.out, width, a);
    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 2;
    [left, right].forEach((x) => {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    });
  }
  canvas.dataset.axis = state.axisMode;
  canvas.dataset.playheadColor = "#ff4d4f";
  canvas.dataset.lodLimit = String(TIMELINE_POINTS_PER_STREAM);
  canvas.dataset.lodViewStart = String(a.start);
  canvas.dataset.lodViewEnd = String(a.end);
  canvas.dataset.visibleFrameEstimate = String(
    Math.ceil((state.clockDomain?.frame_count || state.frameClocks.length) / state.zoom),
  );
  canvas.dataset.visiblePointCounts = JSON.stringify(
    Object.fromEntries(
      [...state.timelineByStream].map(([stream, items]) => [
        stream,
        items.filter((item) => {
          const value = itemValue(item);
          return value >= a.start && value <= a.end;
        }).length,
      ]),
    ),
  );
  drawTimelineOverlay(width, height, a);
}
function drawTimelineOverlay(
  width = $("timeline").clientWidth,
  height = $("timeline").clientHeight,
  a = axis(),
) {
  const canvas = $("timeline-overlay"),
    ratio = devicePixelRatio || 1;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  if (canvas.width !== width * ratio) canvas.width = width * ratio;
  if (canvas.height !== height * ratio) canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const cursor = xFor(state.cursor, width, a);
  $("timeline-playhead").style.transform = `translateX(${cursor}px)`;
  canvas.dataset.axis = state.axisMode;
  canvas.dataset.playheadColor = "#ff4d4f";
}
function drawTimelineCursor() {
  const width = $("timeline").clientWidth,
    height = $("timeline").clientHeight,
    a = axis();
  drawRuler(width, a, scaleTicks(a, width));
  drawTimelineOverlay(width, height, a);
}
function renderTrackHeaders() {
  const root = $("track-headers"),
    rows = visibleRows();
  root.replaceChildren();
  root.style.height = `${Math.max(210, rows.length * ROW_H)}px`;
  rows.forEach((row, index) => {
    const line = document.createElement("div");
    line.className = "track-header-row";
    line.style.height = `${ROW_H}px`;
    line.dataset.track = row.id;
    line.innerHTML = `<button class="track-eye" title="Hide track" aria-label="Hide ${escapeText(row.name)}">×</button><i style="--track-color:${row.color}"></i><div class="track-copy" title="${escapeText(row.path)} | ${row.type} | ${escapeText(String(row.unit))}"><strong>${escapeText(row.name)}</strong><span>${escapeText(row.path)}</span></div><output>${escapeText(row.current)}</output><button class="track-lock" title="Lock" aria-label="Lock ${escapeText(row.name)}">${state.locked.has(row.id) ? "L" : ""}</button><button class="track-solo" title="Solo" aria-label="Solo ${escapeText(row.name)}">S</button>`;
    const [eye, , copy, value, lock, solo] = line.children;
    eye.onclick = () => {
      state.hidden.add(row.id);
      renderTrackHeaders();
      drawTimeline();
    };
    copy.onclick = () => setCursor(state.cursor);
    value.title = "Current cursor value";
    lock.onclick = () => {
      state.locked.has(row.id)
        ? state.locked.delete(row.id)
        : state.locked.add(row.id);
      renderTrackHeaders();
    };
    solo.onclick = () => {
      state.solo = state.solo === row.id ? null : row.id;
      renderTrackHeaders();
      drawTimeline();
    };
    root.append(line);
  });
  updateCurrentValues();
}
async function updateCurrentValues() {
  const item = semanticClock(),
    rows = visibleRows();
  if (!item || !rows.length) return;
  if (rows.some((row) => row.type === "observation")) {
    try {
      const data = await getJSON(
          `/api/v1/entity-state?${new URLSearchParams({ entity: state.selectedEntity || rows.find((row) => row.entityId)?.entityId || "recording", generation: String(item.generation), tick: String(item.tick), limit: "32" })}`,
        ),
        position = data.values.find(
          (value) => value.channel === "robot.joint_position",
        )?.value;
      if (state.selectedEntity) {
        state.selectedEntityValues = Array.isArray(data.values) ? data.values : [];
        renderSelectedState();
      }
      rows.forEach((row) => {
        const value =
          row.type === "observation" ? position?.[row.component] : null;
        row.current = Number.isFinite(value) ? Number(value).toFixed(4) : "—";
        const output = document.querySelector(
          `[data-track="${CSS.escape(row.id)}"] output`,
        );
        if (output) output.textContent = row.current;
      });
      return;
    } catch (_) {}
  }
  const query = new URLSearchParams({
    generation: String(item.generation),
    start_tick: String(item.tick),
    end_tick: String(item.tick),
  });
  [...new Set(rows.map((row) => row.stream.stream_id))].forEach((stream) =>
    query.append("stream", stream),
  );
  try {
    const data = await getJSON(`/api/v1/current-values?${query}`);
    rows.forEach((row) => {
      let value = data.values[row.stream.stream_id];
      if (Array.isArray(value)) value = value[row.component];
      row.current = Number.isFinite(value)
        ? Number(value).toFixed(4)
        : value === undefined || value === null
          ? "—"
          : String(value).slice(0, 18);
      const output = document.querySelector(
        `[data-track="${CSS.escape(row.id)}"] output`,
      );
      if (output) output.textContent = row.current;
    });
  } catch (_) {}
}
function scheduleCurrentValues() {
  state.currentValuesPending = true;
  if (state.currentValuesRunning || state.currentValuesTimer) return;
  const delay = Math.max(0, 200 - (performance.now() - state.currentValuesLast));
  state.currentValuesTimer = setTimeout(async () => {
    state.currentValuesTimer = null;
    state.currentValuesRunning = true;
    state.currentValuesPending = false;
    try {
      await updateCurrentValues();
    } finally {
      state.currentValuesRunning = false;
      state.currentValuesLast = performance.now();
      if (state.currentValuesPending) scheduleCurrentValues();
    }
  }, delay);
}
function nearestItemFor(value, mode = state.axisMode) {
  let best = null,
    distance = Infinity;
  state.timeline.forEach((item) => {
    const d = Math.abs(itemValue(item, mode) - value);
    if (d < distance) {
      best = item;
      distance = d;
    }
  });
  return best;
}
function nearestItem() {
  return nearestItemFor(state.cursor);
}
function mergeCameraClocks(camera, items) {
  const merged = new Map(
    [...(state.cameraClocks.get(camera) || []), ...items]
      .filter((item) => item.kind !== "gap")
      .map((item) => [item.record_sequence, item]),
  );
  state.cameraClocks.set(
    camera,
    [...merged.values()].sort(
      (left, right) => left.record_sequence - right.record_sequence,
    ),
  );
}
async function loadCameraClockPage(camera, { generation, startTick, after } = {}) {
  const metadata = state.cameras.find((item) => item.camera === camera),
    stream = metadata?.roles?.rgb;
  if (!stream) return;
  const key = `${camera}/${generation ?? "-"}/${startTick ?? "-"}/${after ?? "-"}`;
  if (state.cameraClockPromises.has(key)) return state.cameraClockPromises.get(key);
  const operation = (async () => {
    const query = new URLSearchParams({
      stream,
      limit: "2000",
      include_gaps: "false",
    });
    if (Number.isFinite(generation)) query.set("generation", String(generation));
    if (Number.isFinite(startTick)) query.set("start_tick", String(startTick));
    if (Number.isFinite(after)) query.set("after", String(after));
    const page = await getJSON(`/api/v1/timeline?${query}`);
    mergeCameraClocks(camera, page.items);
    state.cameraClockPages.set(camera, {
      hasMore: page.has_more,
      next: page.next_after_record_sequence,
    });
  })();
  state.cameraClockPromises.set(key, operation);
  try {
    await operation;
  } finally {
    state.cameraClockPromises.delete(key);
  }
}
async function loadInitialCameraClocks() {
  await Promise.all(state.cameras.map((camera) => loadCameraClockPage(camera.camera)));
}
async function ensureCameraClocksAround(item) {
  if (!item) return;
  await Promise.all(
    [...state.visibleCameras].map(async (camera) => {
      const clocks = state.cameraClocks.get(camera) || [],
        sameGeneration = clocks.filter(
          (clock) => clock.generation === item.generation,
        ),
        first = sameGeneration[0],
        last = sameGeneration.at(-1);
      if (!first || item.tick < first.tick || item.tick > last.tick)
        await loadCameraClockPage(camera, {
          generation: item.generation,
          startTick: item.tick,
        });
      else if (last && item.tick >= last.tick - 32) {
        const page = state.cameraClockPages.get(camera);
        if (page?.hasMore && Number.isFinite(page.next))
          await loadCameraClockPage(camera, { after: page.next });
      }
    }),
  );
}
function cameraFrameClock(camera, item) {
  const clocks = state.cameraClocks.get(camera?.camera) || [];
  if (!clocks.length) return camera?.first || null;
  if (!item) return clocks[0];
  let best = null;
  for (const clock of clocks) {
    if (clock.generation > item.generation) break;
    if (
      clock.generation === item.generation &&
      clock.tick <= item.tick
    )
      best = clock;
    else if (clock.generation === item.generation && clock.tick > item.tick)
      break;
  }
  return best || clocks.find((clock) => clock.generation === item.generation) || clocks[0];
}
function nearestCameraClockForValue(camera, value) {
  const clocks = state.cameraClocks.get(camera) || [];
  if (!clocks.length) return null;
  let low = 0,
    high = clocks.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (itemValue(clocks[middle]) < value) low = middle + 1;
    else high = middle;
  }
  const after = clocks[Math.min(low, clocks.length - 1)],
    before = clocks[Math.max(0, low - 1)];
  return Math.abs(itemValue(before) - value) <= Math.abs(itemValue(after) - value)
    ? before
    : after;
}
function semanticClock() {
  return cameraFrameClock(state.cameras[0], nearestItem()) || nearestItem();
}
function setCursor(value) {
  state.cursor = snap(value);
  const previousViewStart = state.viewStart;
  ensureCursorVisible();
  $("cursor-readout").textContent = cursorText();
  $("state-clock").textContent = cursorText();
  if (state.viewStart !== previousViewStart) {
    drawTimeline();
    scheduleTimelineRefresh();
  } else drawTimelineCursor();
  drawCurves();
  scheduleCurrentValues();
  if (state.viewMode === "geometry") updateGeometryAtCursor().catch(showError);
  const immediate = requestFrames(),
    expanded = ensureCameraClocksAround(nearestItem())
      .then(requestFrames)
      .catch((error) => {
        showError(error);
      });
  return Promise.all([immediate, expanded]);
}
function changeAxisMode(mode) {
  if (mode === state.axisMode) return;
  const previous = state.axisMode,
    cursorItem = nearestItemFor(state.cursor, previous),
    inItem = state.range ? nearestItemFor(state.range.in, previous) : null,
    outItem = state.range ? nearestItemFor(state.range.out, previous) : null;
  state.axisMode = mode;
  state.zoom = 1;
  state.viewStart = null;
  updateTimelineZoomControls();
  state.cursor = cursorItem ? itemValue(cursorItem, mode) : axis().min;
  state.range =
    inItem && outItem
      ? {
          in: Math.min(itemValue(inItem, mode), itemValue(outItem, mode)),
          out: Math.max(itemValue(inItem, mode), itemValue(outItem, mode)),
        }
      : null;
  syncCursor();
  drawTimeline();
  drawCurves();
  scheduleTimelineRefresh(0);
}
function cursorText() {
  return axisText(state.cursor);
}
function snap(value) {
  const primary = [...state.visibleCameras][0],
    clock = primary ? nearestCameraClockForValue(primary, value) : null;
  if (clock) return itemValue(clock);
  let best = value,
    distance = Infinity;
  state.timeline.forEach((item) => {
    const d = Math.abs(itemValue(item) - value);
    if (d < distance) {
      best = itemValue(item);
      distance = d;
    }
  });
  return best;
}
function renderGroupControls() {
  const root = $("track-groups");
  root.replaceChildren();
  [...new Set(state.rows.map((row) => row.group))].forEach((group) => {
    const button = document.createElement("button");
    button.className = `tiny ghost${state.groupOpen.has(group) ? " active" : ""}`;
    button.textContent = group;
    button.setAttribute("aria-pressed", String(state.groupOpen.has(group)));
    button.onclick = () => {
      state.groupOpen.has(group)
        ? state.groupOpen.delete(group)
        : state.groupOpen.add(group);
      renderGroupControls();
      renderTrackHeaders();
      drawTimeline();
    };
    root.append(button);
  });
  const restore = document.createElement("button");
  restore.className = "tiny ghost";
  restore.textContent = "Reset";
  restore.onclick = () => {
    state.hidden.clear();
    state.solo = null;
    renderTrackHeaders();
    drawTimeline();
  };
  root.append(restore);
}
function syncCursor() {
  $("timeline").dataset.axis = state.axisMode;
  $("cursor-readout").textContent = cursorText();
  $("state-clock").textContent = cursorText();
  updateSelectionReadouts();
  renderGroupControls();
  requestFrames();
}
function updateSelectionReadouts() {
  $("selection-readout").textContent = state.range
    ? `${axisText(state.range.in, true)}–${axisText(state.range.out, true)}`
    : "Full recording";
  $("selection-readout").dataset.tone = state.range ? "online" : "neutral";
  $("in-out-readout").textContent = state.range
    ? `${axisText(state.range.in, true)}  →  ${axisText(state.range.out, true)}`
    : "Full recording";
  $("play-selection").disabled = !state.range;
}
function setRangeBoundary(boundary) {
  const a = axis(),
    cursor = snap(state.cursor);
  if (boundary === "in") {
    const other = state.range?.out ?? a.max;
    state.range = { in: Math.min(cursor, other), out: Math.max(cursor, other) };
  } else {
    const other = state.range?.in ?? a.min;
    state.range = { in: Math.min(other, cursor), out: Math.max(other, cursor) };
  }
  updateSelectionReadouts();
  drawTimeline();
}
function timelinePointAt(x, y, width, a) {
  const rows = visibleRows(),
    row = rows[Math.floor(y / ROW_H)];
  if (!row) return null;
  let best = null,
    distance = 8;
  (state.timelineByStream.get(row.stream.stream_id) || []).forEach((item) => {
    if (item.kind === "gap" || item.stream_id !== row.stream.stream_id) return;
    const candidate = Math.abs(xFor(itemValue(item), width, a) - x);
    if (candidate <= distance) {
      best = item;
      distance = candidate;
    }
  });
  return best ? { item: best, row } : null;
}
async function showTimelinePoint(item, row) {
  const selected = {
    stream_id: item.stream_id,
    record_sequence: item.record_sequence,
    row_id: row.id,
  };
  state.selectedPoint = selected;
  drawTimeline();
  $("state-clock").textContent =
    `${Number.isFinite(item.sim_time_s) ? `${item.sim_time_s.toFixed(3)} s` : "time —"} / Frame ${item.tick} / Record ${item.record_sequence}`;
  renderStateMessage("Loading sample", "Reading the selected timeline record.");
  const query = new URLSearchParams({
    stream: item.stream_id,
    sequence: String(item.record_sequence),
  });
  const record = await getJSON(`/api/v1/record?${query}`);
  if (
    state.selectedPoint?.stream_id !== selected.stream_id ||
    state.selectedPoint?.record_sequence !== selected.record_sequence ||
    state.selectedPoint?.row_id !== selected.row_id
  )
    return;
  renderEntityState([
    {
      channel: row.name,
      unit: row.unit,
      value: {
        track: {
          path: row.path,
          type: row.type,
        },
        record,
      },
    },
  ]);
}
function pointerDown(event) {
  const canvas = event.currentTarget,
    timeline = $("timeline"),
    rect = canvas.getBoundingClientRect(),
    a = axis(),
    x = event.clientX - rect.left,
    y = event.clientY - rect.top,
    width = timeline.clientWidth,
    value = valueFor(x, width, a),
    point = canvas !== $("timeline-ruler") ? timelinePointAt(x, y, width, a) : null,
    cursorX = xFor(state.cursor, width, a),
    inX = state.range ? xFor(state.range.in, width, a) : Infinity,
    outX = state.range ? xFor(state.range.out, width, a) : Infinity;
  if (point) {
    showTimelinePoint(point.item, point.row).catch(showError);
    return;
  }
  let mode = null;
  if (Math.abs(cursorX - x) <= 8) mode = "cursor";
  else if (Math.abs(inX - x) <= 8) mode = "in";
  else if (Math.abs(outX - x) <= 8) mode = "out";
  if (!mode) return;
  try {
    canvas.setPointerCapture?.(event.pointerId);
  } catch (_) {
    // Synthetic browser regressions have no active device pointer. Real pointer
    // input captures normally; keeping the drag state here also supports assistive input.
  }
  state.dragging = {
    mode,
    target: canvas,
    pointerId: event.pointerId,
    original: state.range && { ...state.range },
  };
  if (mode === "cursor") setCursor(value);
}
function pointerMove(event) {
  if (!state.dragging || state.dragging.target !== event.currentTarget) return;
  const canvas = event.currentTarget,
    timeline = $("timeline"),
    rect = canvas.getBoundingClientRect(),
    a = axis(),
    value = snap(
      valueFor(
        event.clientX - rect.left,
        timeline.clientWidth,
        a,
      ),
    ),
    drag = state.dragging;
  if (drag.mode === "cursor") {
    setCursor(value);
    return;
  }
  if (drag.mode === "in")
    state.range = { ...drag.original, in: Math.min(value, drag.original.out) };
  else
    state.range = { ...drag.original, out: Math.max(value, drag.original.in) };
  updateSelectionReadouts();
  drawTimeline();
}
function pointerUp(event) {
  if (event && state.dragging?.target === event.currentTarget) {
    try {
      event.currentTarget.releasePointerCapture?.(state.dragging.pointerId);
    } catch (_) {}
  }
  state.dragging = null;
  updateSelectionReadouts();
  drawTimeline();
}
function previewMaxWidth(camera) {
  if (state.visibleCameras.size <= 1) return 0; // Single-camera view keeps original pixels.
  const root = $("camera-grid"),
    tile = [...root.querySelectorAll(".camera-tile")].find((item) => item.dataset.camera === camera),
    width = tile?.clientWidth || root.clientWidth / Math.min(3, state.visibleCameras.size);
  return width > 0 && width <= 320 ? 320 : 640;
}

function frameWorkForItem(item) {
  const cameras = [...state.visibleCameras]
    .slice(0, 9)
    .map((camera) => {
      const clock = cameraFrameClock(
        state.cameras.find((value) => value.camera === camera),
        item,
      );
      return clock ? { camera, ...clock, max_width: previewMaxWidth(camera) } : null;
    })
    .filter(Boolean);
  return {
    cameras,
    signature: cameras
      .map(frameKey)
      .join("|"),
  };
}

function frameWork() {
  const primary = [...state.visibleCameras][0],
    item = primary
      ? nearestCameraClockForValue(primary, state.cursor)
      : nearestItem();
  return frameWorkForItem(item);
}

function requestFrames() {
  if (state.dragging?.mode === "cursor") {
    state.prefetchQueue = [];
    state.prefetchQueued.clear();
  }
  const scheduler = state.frameScheduler,
    work = frameWork();
  // The pending slot is a value, not a queue. In particular A → B → A must
  // discard B while A is in flight rather than rendering an obsolete B next.
  if (work.signature === scheduler.activeSignature) {
    scheduler.pending = null;
    return scheduler.promise;
  }
  if (!scheduler.activeSignature && work.signature === scheduler.renderedSignature) {
    scheduler.pending = null;
    return scheduler.promise;
  }
  if (work.signature === scheduler.pending?.signature) return scheduler.promise;
  scheduler.pending = work;
  if (!scheduler.running) scheduler.promise = drainFrameRequests();
  return scheduler.promise;
}

async function drainFrameRequests() {
  const scheduler = state.frameScheduler;
  scheduler.running = true;
  try {
    while (scheduler.pending) {
      const work = scheduler.pending;
      scheduler.pending = null;
      scheduler.activeSignature = work.signature;
      const rendered = await renderFrameWork(work);
      if (rendered) scheduler.renderedSignature = work.signature;
      scheduler.activeSignature = null;
    }
  } finally {
    scheduler.running = false;
    scheduler.activeSignature = null;
  }
}

async function renderFrameWork(work) {
  ensureCameraLayout(work.cameras);
  const results = await Promise.all(
    work.cameras.map(async (clock) => {
      try {
        return { ...clock, bitmap: await loadFrameBitmap(clock) };
      } catch (error) {
        return { ...clock, bitmap: null, error };
      }
    }),
  );
  if (
    !state.playing &&
    state.frameScheduler.pending &&
    state.frameScheduler.pending.signature !== work.signature
  )
    return false;
  await new Promise((resolve) => requestAnimationFrame(resolve));
  if (
    !state.playing &&
    state.frameScheduler.pending &&
    state.frameScheduler.pending.signature !== work.signature
  )
    return false;
  results.forEach(presentCameraFrame);
  requestAnimationFrame(fitCameraCanvases);
  if (state.dragging?.mode !== "cursor") queueAdjacentFrames(results);
  return results.every((result) => result.bitmap);
}

function ensureCameraLayout(cameras) {
  const root = $("camera-grid"),
    wanted = new Set(cameras.map((item) => item.camera));
  root.querySelectorAll(".camera-tile").forEach((tile) => {
    if (!wanted.has(tile.dataset.camera)) tile.remove();
  });
  root.querySelectorAll(".empty, .empty-state").forEach((item) => item.remove());
  cameras.forEach(({ camera }) => {
    let tile = [...root.querySelectorAll(".camera-tile")].find(
      (candidate) => candidate.dataset.camera === camera,
    );
    if (!tile) {
      tile = document.createElement("article");
      const canvas = document.createElement("canvas"),
        header = document.createElement("header"),
        name = document.createElement("strong"),
        status = document.createElement("span"),
        surface = document.createElement("div"),
        footer = document.createElement("footer"),
        resolution = document.createElement("span"),
        frame = document.createElement("span");
      tile.className = "camera-tile";
      tile.dataset.camera = camera;
      name.className = "camera-tile-name";
      name.textContent = camera;
      status.className = "camera-status badge neutral";
      status.textContent = "Waiting";
      surface.className = "camera-surface";
      resolution.className = "camera-resolution";
      resolution.textContent = "Resolution waiting";
      frame.className = "camera-frame-meta";
      frame.textContent = "Frame waiting";
      header.append(name, status);
      surface.append(canvas);
      footer.append(resolution, frame);
      tile.append(header, surface, footer);
    }
    root.append(tile);
  });
  if (!cameras.length) {
    const message = document.createElement("div"),
      title = document.createElement("strong"),
      detail = document.createElement("span");
    message.className = "empty-state";
    title.textContent = state.cameras.length ? "No camera selected" : "No camera frames";
    detail.textContent = state.cameras.length
      ? "Choose one or more cameras from the selector above."
      : "This recording does not contain an RGB camera stream.";
    message.append(title, detail);
    root.append(message);
  }
  const count = Math.max(1, cameras.length),
    columns = count === 1 ? 1 : count <= 4 ? 2 : 3,
    rows = Math.max(1, Math.ceil(count / columns));
  root.style.setProperty("--camera-columns", String(columns));
  root.style.setProperty("--camera-rows", String(rows));
}

function frameKey({ camera, generation, tick, max_width = 0 }) {
  return `${camera}/${generation}/${tick}/${max_width}`;
}
function touchCache(cache, key) {
  const value = cache.get(key);
  if (!value) return null;
  cache.delete(key);
  cache.set(key, value);
  return value;
}
function trimBitmapCache() {
  const limit = Math.min(
    128 * 1024 * 1024,
    Math.max(FRAME_CACHE_BYTES, state.visibleCameras.size * 40 * 1024 * 1024),
  );
  while (state.cacheBytes > limit && state.cache.size > 1) {
    const [key, entry] = state.cache.entries().next().value;
    state.cache.delete(key);
    state.cacheBytes -= entry.bytes;
    entry.bitmap.close();
  }
}
function trimBlobCache() {
  while (state.blobCacheBytes > BLOB_CACHE_BYTES && state.blobCache.size > 1) {
    const [key, entry] = state.blobCache.entries().next().value;
    state.blobCache.delete(key);
    state.blobCacheBytes -= entry.bytes;
  }
}
function scheduleFrameFetch(task, priority, key) {
  return new Promise((resolve, reject) => {
    const job = { task, resolve, reject, key };
    priority ? state.frameFetchQueue.unshift(job) : state.frameFetchQueue.push(job);
    pumpFrameFetches();
  });
}
function pumpFrameFetches() {
  while (
    state.frameFetchActive < FRAME_PREFETCH_CONCURRENCY &&
    state.frameFetchQueue.length
  ) {
    const job = state.frameFetchQueue.shift();
    state.frameFetchActive += 1;
    Promise.resolve()
      .then(job.task)
      .then(job.resolve, job.reject)
      .finally(() => {
        state.frameFetchActive -= 1;
        $("camera-grid").dataset.fetchActive = String(state.frameFetchActive);
        pumpFrameFetches();
      });
  }
  $("camera-grid").dataset.fetchActive = String(state.frameFetchActive);
  $("camera-grid").dataset.fetchQueued = String(state.frameFetchQueue.length);
}
async function loadFrameBitmap(clock, priority = true) {
  const key = frameKey(clock),
    cached = touchCache(state.cache, key);
  if (cached) {
    state.cacheHits += 1;
    return cached.bitmap;
  }
  if (state.framePromises.has(key)) {
    // A displayed frame must not remain behind speculative fetches after a seek.
    if (priority) {
      const index = state.frameFetchQueue.findIndex((job) => job.key === key);
      if (index > 0) state.frameFetchQueue.unshift(state.frameFetchQueue.splice(index, 1)[0]);
    }
    return state.framePromises.get(key);
  }
  const operation = (async () => {
    let blobEntry = touchCache(state.blobCache, key);
    if (!blobEntry) {
      const query = new URLSearchParams({
        camera: clock.camera,
        generation: String(clock.generation),
        tick: String(clock.tick),
        mode: "exact",
      });
      if (clock.max_width) query.set("max_width", String(clock.max_width));
      const blob = await scheduleFrameFetch(
        () =>
          api(`/api/v1/frame?${query}`, { cache: "default" }).then((response) =>
            response.blob(),
          ),
        priority,
        key,
      );
      blobEntry = { blob, bytes: blob.size };
      state.blobCache.set(key, blobEntry);
      state.blobCacheBytes += blobEntry.bytes;
      trimBlobCache();
    }
    const bitmap = await createImageBitmap(blobEntry.blob),
      entry = { bitmap, bytes: bitmap.width * bitmap.height * 4 };
    state.cache.set(key, entry);
    state.cacheBytes += entry.bytes;
    trimBitmapCache();
    return bitmap;
  })();
  state.framePromises.set(key, operation);
  try {
    return await operation;
  } finally {
    state.framePromises.delete(key);
  }
}

function presentCameraFrame(result) {
  const tile = [...$("camera-grid").querySelectorAll(".camera-tile")].find(
    (candidate) => candidate.dataset.camera === result.camera,
  );
  if (!tile) return;
  const status = tile.querySelector(".camera-status"),
    frame = tile.querySelector(".camera-frame-meta"),
    resolution = tile.querySelector(".camera-resolution");
  if (!result.bitmap) {
    tile.dataset.loaded = "false";
    status.className = "camera-status badge offline";
    status.textContent = "Unavailable";
    frame.textContent = result.error?.message || "Frame could not be decoded";
    return;
  }
  const canvas = tile.querySelector("canvas"),
    bitmap = result.bitmap;
  if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    canvas.dataset.sourceWidth = String(bitmap.width);
    canvas.dataset.sourceHeight = String(bitmap.height);
    canvas.setAttribute(
      "aria-label",
      `${result.camera} frame, ${bitmap.width} by ${bitmap.height}`,
    );
  }
  canvas.getContext("2d", { alpha: false }).drawImage(bitmap, 0, 0);
  canvas.dataset.actualGeneration = String(result.generation);
  canvas.dataset.actualTick = String(result.tick);
  canvas.dataset.actualRecordSequence = String(result.record_sequence);
  tile.dataset.loaded = "true";
  status.className = "camera-status badge online";
  status.textContent = "Ready";
  resolution.textContent = `${bitmap.width} × ${bitmap.height}`;
  frame.textContent = `G${result.generation} / Frame ${result.tick} / Record ${result.record_sequence}`;
  frame.dataset.tooltip =
    `Generation ${result.generation}, frame ${result.tick}, record ${result.record_sequence}`;
  frame.removeAttribute("title");
  state.presentedFrames += 1;
  const root = $("camera-grid");
  root.dataset.presentedFrames = String(state.presentedFrames);
  root.dataset.frameCacheBytes = String(state.cacheBytes);
  root.dataset.blobCacheBytes = String(state.blobCacheBytes);
  root.dataset.cacheHits = String(state.cacheHits);
  const now = performance.now(),
    stats = state.presentationStats.get(result.camera) || {
      count: 0,
      last: null,
      intervals: [],
    };
  if (stats.last !== null) stats.intervals.push(now - stats.last);
  if (stats.intervals.length > 300) stats.intervals.shift();
  stats.last = now;
  stats.count += 1;
  state.presentationStats.set(result.camera, stats);
  if (result.camera === [...state.visibleCameras][0] && stats.intervals.length) {
    const recent = stats.intervals.slice(-120),
      average = recent.reduce((sum, value) => sum + value, 0) / recent.length,
      ordered = [...recent].sort((left, right) => left - right),
      p95 = ordered[Math.min(ordered.length - 1, Math.floor(ordered.length * 0.95))];
    root.dataset.presentFps = String(1000 / average);
    root.dataset.presentP95Ms = String(p95);
    root.dataset.primaryPresentedFrames = String(stats.count);
  }
}

function queueAdjacentFrames(results) {
  // Interleave cameras by distance so all views of the nearest frame precede
  // farther speculative frames. Keep decoded lookahead within the bitmap LRU.
  const valid = results.filter((result) => result.bitmap),
    bytesPerFrame = valid.reduce((sum, result) =>
      sum + result.bitmap.width * result.bitmap.height * 4, 0),
    budget = Math.min(128 * 1024 * 1024,
      Math.max(FRAME_CACHE_BYTES, state.visibleCameras.size * 40 * 1024 * 1024)),
    count = Math.min(FRAME_PREFETCH_COUNT,
      Math.max(1, Math.floor(budget / Math.max(1, bytesPerFrame)) - 2)),
    groups = valid.map((clock) => {
      const clocks = state.cameraClocks.get(clock.camera) || [],
        index = clocks.findIndex((item) => item.record_sequence === clock.record_sequence);
      return { camera: clock.camera, max_width: clock.max_width || 0, clocks: index < 0 ? [] : clocks.slice(index + 1, index + 1 + count) };
    });
  // Only the current cursor window remains queued after a seek. In-flight
  // requests finish normally and remain deduplicated by framePromises.
  state.prefetchQueue = [];
  state.prefetchQueued.clear();
  for (let offset = 0; offset < count; offset += 1) {
    for (const group of groups) {
      const item = group.clocks[offset];
      if (!item) continue;
      const candidate = { camera: group.camera, ...item, max_width: group.max_width }, key = frameKey(candidate);
      if (state.cache.has(key) || state.framePromises.has(key) || state.prefetchQueued.has(key)) continue;
      state.prefetchQueued.add(key);
      state.prefetchQueue.push(candidate);
    }
  }
  pumpFramePrefetch();
}

function pumpFramePrefetch() {
  while (
    state.prefetchActive < FRAME_PREFETCH_CONCURRENCY &&
    state.prefetchQueue.length
  ) {
    const clock = state.prefetchQueue.shift(),
      key = frameKey(clock);
    state.prefetchQueued.delete(key);
    state.prefetchActive += 1;
    loadFrameBitmap(clock, false)
      .catch(() => {})
      .finally(() => {
        state.prefetchActive -= 1;
        $("camera-grid").dataset.prefetchActive = String(state.prefetchActive);
        pumpFramePrefetch();
      });
  }
  $("camera-grid").dataset.prefetchActive = String(state.prefetchActive);
  $("camera-grid").dataset.prefetchQueued = String(state.prefetchQueue.length);
}

function fitCameraCanvases() {
  document.querySelectorAll("#camera-grid .camera-tile canvas").forEach((canvas) => {
    const tile = canvas.closest(".camera-tile"),
      surface = canvas.closest(".camera-surface"),
      sourceWidth = Number(canvas.dataset.sourceWidth),
      sourceHeight = Number(canvas.dataset.sourceHeight),
      availableWidth = surface?.clientWidth || tile?.clientWidth || 0,
      availableHeight = surface?.clientHeight || tile?.clientHeight || 0;
    if (!sourceWidth || !sourceHeight || !availableWidth || !availableHeight) return;
    const scale = Math.min(availableWidth / sourceWidth, availableHeight / sourceHeight);
    const width = Math.max(1, Math.floor(sourceWidth * scale));
    const height = Math.max(1, Math.floor(sourceHeight * scale));
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    canvas.dataset.fit = "contain";
    canvas.dataset.fitWidth = String(width);
    canvas.dataset.fitHeight = String(height);
    canvas.dataset.fitScale = String(scale);
  });
}

function renderCurvePicker() {
  const options = $("curve-picker-options"),
    entity =
      state.selectedEntity ||
      state.workspace?.series?.find((item) => item.kind === "observation")
        ?.entity_id,
    candidates = (state.workspace?.series || []).filter(
      (item) =>
        item.kind === "observation" &&
        item.entity_id === entity &&
        state.selected.has(item.stream_id) &&
        item.path?.endsWith("robot.joint_position"),
    );
  const available = new Set(candidates.map((item) => item.field));
  state.selectedAxes = new Set(
    [...state.selectedAxes].filter((field) => available.has(field)),
  );
  if (!state.selectedAxes.size && candidates[0])
    state.selectedAxes.add(candidates[0].field);
  options.replaceChildren();
  candidates.forEach((item) => {
    const option = document.createElement("label"),
      check = document.createElement("input"),
      text = document.createElement("span");
    option.className = "multi-picker-option";
    check.type = "checkbox";
    check.checked = state.selectedAxes.has(item.field);
    check.setAttribute("aria-label", `Show curve ${item.label}`);
    check.onchange = () => {
      check.checked
        ? state.selectedAxes.add(item.field)
        : state.selectedAxes.delete(item.field);
      state.selectedAxis = [...state.selectedAxes][0] || null;
      renderCurvePicker();
      refreshCurves().catch(showError);
    };
    text.textContent = item.label;
    text.title = `${item.label} · ${item.unit || "—"}`;
    option.append(check, text);
    options.append(option);
  });
  state.selectedAxis = [...state.selectedAxes][0] || null;
  const count = state.selectedAxes.size;
  $("curve-picker-label").textContent = count
    ? `${count} curve${count === 1 ? "" : "s"}`
    : candidates.length
      ? "No curves"
      : "No numeric curves";
}
function scalar(value) {
  if (Number.isFinite(value)) return Number(value);
  if (Array.isArray(value)) {
    for (const item of value) {
      const found = scalar(item);
      if (found !== null) return found;
    }
  }
  if (value && typeof value === "object") {
    for (const item of Object.values(value)) {
      const found = scalar(item);
      if (found !== null) return found;
    }
  }
  return null;
}
async function refreshCurves() {
  if (state.curveAbort) state.curveAbort.abort();
  state.curveAbort = new AbortController();
  const signal = state.curveAbort.signal,
    pixels = Math.max(16, Math.floor($("curve-canvas").clientWidth || 800)),
    selectedFields = [...state.selectedAxes],
    joints = selectedFields
      .map((field) =>
        state.workspace?.series?.find((item) => item.field === field),
      )
      .filter(Boolean);
  try {
    const results = await Promise.all(
      joints.map((joint) =>
        getJSON(
          `/api/v1/joint-comparison?${new URLSearchParams({ entity: joint.entity_id, axis: joint.label, limit: "100000", pixels: String(pixels) })}`,
        ),
      ),
    );
    if (!signal.aborted) {
      state.curveData = results;
      drawCurves();
    }
  } catch (error) {
    if (error.name !== "AbortError") {
      state.curveData = [];
      drawCurves();
      $("curve-legend").textContent =
        `Unavailable: ${error.message || "no compatible target/measured channel"}`;
    }
  }
}
function curveSeries() {
  return state.curveData
    .flatMap((series, seriesIndex) => {
      const definitions =
        series.schema === "fastsim-fsr-viewer-joint-comparison/1"
          ? [
              ["measured", "Measured"],
              ["target", "Target"],
              ["error", "Error"],
            ]
          : [["value", series.stream_id || "Value"]];
      return definitions.map(([key, suffix], offset) => ({
        id: `${series.axis || series.stream_id || "series"}:${key}`,
        label:
          series.schema === "fastsim-fsr-viewer-joint-comparison/1"
            ? `${series.axis} ${suffix}`
            : suffix,
        unit: series.unit || "—",
        color: COLORS[(seriesIndex * 3 + offset) % COLORS.length],
        points: series.samples
          .map((sample) => ({
            x: itemValue(sample),
            y: scalar(sample[key]),
            generation: sample.generation,
            tick: sample.tick,
            sim_time_s: sample.sim_time_s,
            record_sequence: sample.record_sequence,
          }))
          .filter((point) => Number.isFinite(point.x) && point.y !== null),
      }));
    })
    .filter((item) => item.points.length);
}
function closestCurvePoint(points, target) {
  let low = 0,
    high = points.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (points[middle].x < target) low = middle + 1;
    else high = middle;
  }
  const after = points[Math.min(points.length - 1, low)],
    before = points[Math.max(0, low - 1)];
  return Math.abs(after.x - target) < Math.abs(before.x - target)
    ? after
    : before;
}
function formatCurveValue(value, unit) {
  return `${Number(value).toFixed(Math.abs(value) >= 100 ? 2 : 4)}${unit && unit !== "—" ? ` ${unit}` : ""}`;
}
function renderCurveLegend(data, reference = state.cursor) {
  const root = $("curve-legend");
  root.replaceChildren();
  data.forEach((series) => {
    const point = closestCurvePoint(series.points, reference),
      item = document.createElement("span");
    item.style.setProperty("--swatch", series.color);
    item.textContent = `${series.label}  ${formatCurveValue(point.y, series.unit)}`;
    item.title = series.id;
    root.append(item);
  });
}
function updateCurveTooltip(data, hover) {
  const tooltip = $("curve-tooltip");
  if (!hover || !data.length) {
    tooltip.hidden = true;
    return;
  }
  const points = data.map((series) => ({
      series,
      point: closestCurvePoint(series.points, hover.axisValue),
    })),
    clock = points[0]?.point;
  tooltip.replaceChildren();
  const heading = document.createElement("strong");
  heading.textContent =
    `${Number.isFinite(clock?.sim_time_s) ? `${clock.sim_time_s.toFixed(3)} s` : "time —"} · G${clock?.generation ?? "—"}/F${clock?.tick ?? "—"}`;
  tooltip.append(heading);
  points.forEach(({ series, point }) => {
    const line = document.createElement("span");
    line.style.setProperty("--swatch", series.color);
    line.textContent = `${series.label}: ${formatCurveValue(point.y, series.unit)}`;
    tooltip.append(line);
  });
  const panel = $("curve-panel"),
    left = Math.max(8, Math.min(panel.clientWidth - 230, hover.panelX + 12)),
    top = Math.max(42, Math.min(panel.clientHeight - 120, hover.panelY + 12));
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
  tooltip.hidden = false;
}
function drawCurves() {
  const canvas = $("curve-canvas");
  if (!canvas) return;
  if ($("curve-panel").hidden) {
    $("curve-tooltip").hidden = true;
    return;
  }
  const width = Math.max(320, canvas.clientWidth || 800),
    height = Math.max(180, canvas.clientHeight || 260),
    ratio = devicePixelRatio || 1,
    margin = { left: 70, right: 16, top: 16, bottom: 40 },
    plotWidth = Math.max(1, width - margin.left - margin.right),
    plotHeight = Math.max(1, height - margin.top - margin.bottom),
    ctx = canvas.getContext("2d"),
    data = curveSeries(),
    a = axis();
  if (canvas.width !== width * ratio) canvas.width = width * ratio;
  if (canvas.height !== height * ratio) canvas.height = height * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = "#111519";
  ctx.fillRect(0, 0, width, height);
  if (!data.length) {
    $("curve-legend").textContent =
      "No compatible numeric samples are available at this selection.";
    $("curve-tooltip").hidden = true;
    state.curveLayout = null;
    return;
  }
  const visible = data
      .flatMap((series) => series.points)
      .filter((point) => point.x >= a.start && point.x <= a.end),
    values = (visible.length ? visible : data.flatMap((series) => series.points)).map(
      (point) => point.y,
    ),
    rawMinY = Math.min(...values),
    rawMaxY = Math.max(...values),
    paddingY = Math.max((rawMaxY - rawMinY) * 0.08, 0.001),
    minY = rawMinY - paddingY,
    maxY = rawMaxY + paddingY,
    spanY = Math.max(maxY - minY, 0.000001),
    mapX = (value) =>
      margin.left + ((value - a.start) / Math.max(a.shown, Number.EPSILON)) * plotWidth,
    mapY = (value) => margin.top + (1 - (value - minY) / spanY) * plotHeight,
    xTicks = scaleTicks(a, plotWidth),
    yStep = niceScaleStep(spanY, Math.max(2, Math.floor(plotHeight / 48)), false),
    yTicks = [];
  for (
    let value = Math.ceil(minY / yStep) * yStep;
    value <= maxY + yStep * 0.0001;
    value += yStep
  )
    yTicks.push(value);

  ctx.font = '10px "DejaVu Sans Mono", monospace';
  ctx.lineWidth = 1;
  xTicks.values.forEach((value) => {
    const x = mapX(value);
    ctx.strokeStyle = "#30373e";
    ctx.beginPath();
    ctx.moveTo(x, margin.top);
    ctx.lineTo(x, height - margin.bottom);
    ctx.stroke();
    ctx.fillStyle = "#aeb7bf";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(
      axisTickText(value, xTicks.step),
      x,
      height - margin.bottom + 7,
    );
  });
  yTicks.forEach((value) => {
    const y = mapY(value);
    ctx.strokeStyle = "#30373e";
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();
    ctx.fillStyle = "#aeb7bf";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(Number(value).toPrecision(4), margin.left - 7, y);
  });
  ctx.strokeStyle = "#5a5d64";
  ctx.strokeRect(margin.left + 0.5, margin.top + 0.5, plotWidth, plotHeight);
  data.forEach((series) => {
    ctx.strokeStyle = series.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    series.points.forEach((point) => {
      if (point.x < a.start || point.x > a.end) return;
      const x = mapX(point.x),
        y = mapY(point.y);
      started ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      started = true;
    });
    if (started) ctx.stroke();
  });
  const cursorX = mapX(state.cursor);
  if (cursorX >= margin.left && cursorX <= width - margin.right) {
    ctx.strokeStyle = "#ff4d4f";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cursorX, margin.top);
    ctx.lineTo(cursorX, height - margin.bottom);
    ctx.stroke();
  }
  if (state.curveHover) {
    const hoverX = mapX(state.curveHover.axisValue);
    ctx.strokeStyle = "#e5e7eb";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hoverX, margin.top);
    ctx.lineTo(hoverX, height - margin.bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    data.forEach((series) => {
      const point = closestCurvePoint(series.points, state.curveHover.axisValue);
      ctx.fillStyle = series.color;
      ctx.strokeStyle = "#fff";
      ctx.beginPath();
      ctx.arc(mapX(point.x), mapY(point.y), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }
  const units = [...new Set(data.map((series) => series.unit).filter((unit) => unit !== "—"))];
  ctx.fillStyle = "#c5c9d0";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    state.axisMode === "frame_id" ? "Frame ID" : "Simulation time (s)",
    margin.left + plotWidth / 2,
    height - 2,
  );
  ctx.save();
  ctx.translate(12, margin.top + plotHeight / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(units.length === 1 ? `Value (${units[0]})` : "Value", 0, 0);
  ctx.restore();
  canvas.dataset.axis = state.axisMode;
  canvas.dataset.xLabel =
    state.axisMode === "frame_id" ? "Frame ID" : "Simulation time (s)";
  canvas.dataset.yLabel =
    units.length === 1 ? `Value (${units[0]})` : "Value";
  canvas.dataset.series = JSON.stringify(data.map((series) => series.label));
  state.curveLayout = { margin, width, height, plotWidth, a };
  renderCurveLegend(data, state.curveHover?.axisValue ?? state.cursor);
  updateCurveTooltip(data, state.curveHover);
}
function scheduleCurveDraw() {
  if (state.curveHoverFrame) return;
  state.curveHoverFrame = requestAnimationFrame(() => {
    state.curveHoverFrame = null;
    drawCurves();
  });
}
function curvePointerMove(event) {
  const layout = state.curveLayout;
  if (!layout) return;
  const canvas = $("curve-canvas"),
    rect = canvas.getBoundingClientRect(),
    panelRect = $("curve-panel").getBoundingClientRect(),
    x = event.clientX - rect.left,
    y = event.clientY - rect.top,
    plotLeft = layout.margin.left,
    plotRight = layout.width - layout.margin.right,
    plotBottom = layout.height - layout.margin.bottom;
  if (
    x < plotLeft ||
    x > plotRight ||
    y < layout.margin.top ||
    y > plotBottom
  ) {
    state.curveHover = null;
  } else {
    state.curveHover = {
      axisValue:
        layout.a.start +
        ((x - plotLeft) / Math.max(1, layout.plotWidth)) * layout.a.shown,
      panelX: event.clientX - panelRect.left,
      panelY: event.clientY - panelRect.top,
    };
  }
  scheduleCurveDraw();
}
function clearCurveHover() {
  if (!state.curveHover) return;
  state.curveHover = null;
  scheduleCurveDraw();
}
function playbackBounds() {
  const a = axis(),
    mode = $("play-mode").value;
  if (mode === "all") return { in: a.min, out: a.max, loop: false };
  if (state.range)
    return { in: state.range.in, out: state.range.out, loop: mode === "loop" };
  return { in: a.min, out: a.max, loop: mode === "loop" };
}
function stopPlayback() {
  state.playing = false;
  state.playbackToken += 1;
  state.playTimer = null;
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "Play");
  $("camera-grid").dataset.playbackState = "idle";
}
function playbackUnitsPerSecond() {
  if (state.axisMode !== "frame_id") return 1;
  const primary = [...state.visibleCameras][0],
    timed = (primary ? state.cameraClocks.get(primary) || [] : state.timeline).filter(
    (item) => Number.isFinite(item.sim_time_s) && Number.isFinite(item.tick),
  );
  if (timed.length < 2) return 1;
  const first = timed[0],
    last = timed.at(-1),
    timeSpan = itemValue(last, "sim_time") - itemValue(first, "sim_time");
  return timeSpan > 0
    ? Math.max(
        1,
        (itemValue(last, "frame_id") - itemValue(first, "frame_id")) /
          timeSpan,
      )
    : 1;
}
function playbackStartIndex(values, origin) {
  let low = 0,
    high = values.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (values[middle] < origin) low = middle + 1;
    else high = middle;
  }
  return Math.min(low, values.length - 1);
}

function waitForPlaybackDeadline(deadline, token) {
  return new Promise((resolve) => {
    const poll = (now) => {
      if (!state.playing || token !== state.playbackToken) {
        resolve(false);
        return;
      }
      if (now >= deadline) {
        resolve(true);
        return;
      }
      state.playTimer = requestAnimationFrame(poll);
    };
    state.playTimer = requestAnimationFrame(poll);
  });
}

async function prebufferPlayback(values, startIndex) {
  const cameraCount = Math.max(1, state.visibleCameras.size),
    count =
      cameraCount > 4
        ? 2
        : cameraCount > 2
          ? 4
          : PLAYBACK_PREBUFFER_FRAMES,
    clocks = new Map();
  values.slice(startIndex, startIndex + count).forEach((value) => {
    const primary = [...state.visibleCameras][0],
      item = primary
        ? nearestCameraClockForValue(primary, value)
        : nearestItemFor(value);
    frameWorkForItem(item).cameras.forEach((clock) =>
      clocks.set(frameKey(clock), clock),
    );
  });
  await Promise.all(
    [...clocks.values()].map((clock) => loadFrameBitmap(clock, false)),
  );
}

async function runPlayback() {
  const bounds = playbackBounds(),
    rate = Number($("play-rate").value) || 1,
    unitsPerSecond = playbackUnitsPerSecond(),
    values = playbackValues().filter(
      (value) => value >= bounds.in && value <= bounds.out,
    );
  if (!values.length) return;
  const lastPlayable = values.at(-1),
    lastStep =
      values.length > 1 ? lastPlayable - values[values.length - 2] : 0,
    restartThreshold = Math.max(lastStep * 0.5, Number.EPSILON),
    cursorAtEnd = state.cursor >= lastPlayable - restartThreshold,
    origin = cursorAtEnd
      ? bounds.in
      : Math.max(bounds.in, Math.min(bounds.out, state.cursor)),
    token = ++state.playbackToken;
  let index = playbackStartIndex(values, origin);
  state.playing = true;
  $("play").textContent = "…";
  $("play").setAttribute("aria-label", "Buffering; press to stop");
  $("camera-grid").dataset.playbackState = "buffering";
  // First presentation never waits for all future cameras to download/decode.
  await setCursor(values[index]);
  prebufferPlayback(values, index + 1).catch(showError);
  if (!state.playing || token !== state.playbackToken) return;
  $("play").textContent = "❚❚";
  $("play").setAttribute("aria-label", "Pause");
  $("camera-grid").dataset.playbackState = "playing";
  const averageStep =
    values.length > 1
      ? (values.at(-1) - values[0]) / (values.length - 1)
      : unitsPerSecond;
  let deadline = performance.now();
  while (state.playing && token === state.playbackToken) {
    let nextIndex = index + 1;
    if (nextIndex >= values.length) {
      if (!bounds.loop) {
        stopPlayback();
        return;
      }
      nextIndex = 0;
    }
    const difference =
        nextIndex > index ? values[nextIndex] - values[index] : averageStep,
      interval = Math.max(
        1,
        (difference / unitsPerSecond / rate) * 1000,
      );
    deadline += interval;
    if (!(await waitForPlaybackDeadline(deadline, token))) return;
    await setCursor(values[nextIndex]);
    if (!state.playing || token !== state.playbackToken) return;
    index = nextIndex;
    const now = performance.now();
    if (now > deadline + interval) deadline = now;
  }
}

function togglePlayback() {
  if (state.playing) {
    stopPlayback();
    return;
  }
  runPlayback().catch((error) => {
    stopPlayback();
    showError(error);
  });
}
function triggerDownload(blob, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 0);
}

function applyExportRange(target, range) {
  if (range) Object.assign(target, canonicalExportRange(range));
  return target;
}

function canonicalExportRange(range) {
  const first = nearestItemFor(range.in),
    last = nearestItemFor(range.out);
  if (!first || !last) throw new Error("The selected range has no records.");
  return {
    start_sequence: Math.min(first.record_sequence, last.record_sequence),
    end_sequence: Math.max(first.record_sequence, last.record_sequence),
  };
}

async function downloadSelection(format, { stream, limit, range }) {
  const query = new URLSearchParams({ format, stream, limit: String(limit) });
  if (range)
    Object.entries(canonicalExportRange(range)).forEach(([key, value]) =>
      query.set(key, String(value)),
    );
  const blob = await api(`/api/v1/export?${query}`).then((response) => response.blob());
  triggerDownload(blob, `fsr-selection.${format}`);
  toast(`${format.toUpperCase()} downloaded.`);
}

async function downloadCameraMp4({ camera, fps, limit, range }) {
  const request = applyExportRange({ format: "mp4", camera, fps, limit }, range);
  toast("MP4 export queued");
  const completed = await createExportJob(api, request).then((job) =>
    waitForExportJob(api, job, {
      onProgress: (next) => toast(`MP4 ${Math.round(next.progress * 100)}%`),
    }),
  );
  const blob = await api(`/api/v1/export-jobs/${completed.id}/download`).then((response) => response.blob());
  triggerDownload(blob, `${camera}.mp4`);
  toast("MP4 downloaded.");
}

async function downloadJob(format, { streams, limit, range }) {
  const request = applyExportRange({ format, streams, limit }, range);
  toast(`${format.toUpperCase()} export queued`);
  const completed = await createExportJob(api, request).then((job) =>
    waitForExportJob(api, job, {
      onProgress: (next) => toast(`${format.toUpperCase()} ${Math.round(next.progress * 100)}%`),
    }),
  );
  const blob = await api(`/api/v1/export-jobs/${completed.id}/download`).then((response) => response.blob());
  triggerDownload(blob, `fsr-selection.${format === "fsr" ? "fsr" : "zip"}`);
  toast(`${format.toUpperCase()} downloaded.`);
}

async function downloadTrainingJob(
  format,
  { cameras, includeCameras, datasetName, task, robotType, actionEncoding, invalidActionPolicy, limit, range },
) {
  const request = applyExportRange(
    {
      format,
      cameras: includeCameras ? cameras : [],
      include_cameras: includeCameras,
      dataset_name: datasetName,
      action_encoding: actionEncoding,
      invalid_action_policy: invalidActionPolicy,
      limit,
    },
    range,
  );
  if (task) request.task = task;
  if (robotType) request.robot_type = robotType;
  const descriptor = state.trainingFormats.find((item) => item.id === format);
  const label = descriptor?.label || format;
  toast(`${label} export queued`);
  const completed = await createExportJob(api, request).then((job) =>
    waitForExportJob(api, job, {
      onProgress: (next) => toast(`${label} ${Math.round(next.progress * 100)}% — ${next.detail}`),
    }),
  );
  const blob = await api(`/api/v1/export-jobs/${completed.id}/download`).then((response) => response.blob());
  const safeName = datasetName.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[.-]+|[.-]+$/g, "") || "fastsim_dataset";
  triggerDownload(blob, `${safeName}.${format}.zip`);
  toast(`${label} downloaded.`);
}

function populateExportFormatOptions() {
  const format = $("export-format"),
    previousFormat = format.value,
    ids = state.exportKind === "training" ? [...TRAINING_FORMAT_IDS] : RECORDING_FORMAT_IDS;
  format.replaceChildren();
  ids.forEach((formatId) => {
    const descriptor = state.trainingFormats.find((item) => item.id === formatId),
      label = descriptor?.label || EXPORT_FORMAT_LABELS.get(formatId) || formatId,
      option = new Option(label, formatId);
    if (descriptor && !descriptor.available) {
      option.disabled = true;
      option.textContent = `${label} — install training extras`;
    }
    format.add(option);
  });
  const previousOption = ids.includes(previousFormat)
      ? format.querySelector(`option[value="${previousFormat}"]`)
      : null,
    selectedOption = previousOption && !previousOption.disabled
      ? previousOption
      : [...format.options].find((option) => !option.disabled);
  if (selectedOption) format.value = selectedOption.value;
  updateExportKindButtons();
}

function populateExportOptions() {
  const stream = $("export-stream"),
    streams = $("export-streams"),
    camera = $("export-camera"),
    cameras = $("export-cameras");
  populateExportFormatOptions();
  stream.replaceChildren();
  streams.replaceChildren();
  camera.replaceChildren();
  cameras.replaceChildren();
  state.streams.forEach((item, index) => {
    stream.add(new Option(item.stream_id, item.stream_id, index === 0, index === 0));
    streams.add(
      new Option(
        item.stream_id,
        item.stream_id,
        state.selected.has(item.stream_id),
        state.selected.has(item.stream_id),
      ),
    );
  });
  state.cameras.forEach((item, index) => {
    camera.add(new Option(item.camera, item.camera, index === 0, index === 0));
    cameras.add(new Option(item.camera, item.camera, true, true));
  });
}

function updateExportKindButtons() {
  for (const kind of ["recording", "training"]) {
    const button = $(`export-kind-${kind}`),
      active = state.exportKind === kind;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  }
}

function setExportKind(kind) {
  if (kind !== "recording" && kind !== "training") return;
  state.exportKind = kind;
  populateExportFormatOptions();
  updateExportForm();
}

function trainingFormatReady(descriptor, includeCameras, selectedCameraCount) {
  if (!descriptor?.available) return false;
  if (!includeCameras || selectedCameraCount === 0) return true;
  return !(descriptor.conditional_requirements || []).some(
    (requirement) => (requirement.missing_executables || []).length > 0,
  );
}

function updateExportForm() {
  const format = $("export-format").value,
    selection = $("export-range").querySelector('option[value="selection"]'),
    single = format === "jsonl" || format === "csv",
    multi = format === "fsr" || format === "bundle",
    video = format === "mp4",
    training = TRAINING_FORMAT_IDS.has(format),
    descriptor = state.trainingFormats.find((item) => item.id === format);
  selection.disabled = !state.range;
  if (!state.range && $("export-range").value === "selection") $("export-range").value = "all";
  $("export-single-field").hidden = !single;
  $("export-multi-field").hidden = !multi;
  $("export-camera-field").hidden = !video;
  $("export-fps-field").hidden = !video;
  $("export-cameras-field").hidden = !training;
  $("export-camera-mode-field").hidden = !training;
  $("export-dataset-name-field").hidden = !training;
  $("export-task-field").hidden = !training;
  $("export-robot-type-field").hidden = !training;
  $("export-action-field").hidden = !training;
  $("export-invalid-action-field").hidden = !training;
  const includeCameras = $("export-camera-mode").value === "include";
  $("export-cameras").disabled = training && !includeCameras;
  $("export-limit-label").textContent = training ? "Training step limit" : "Record limit";
  const selectedCameraCount = $("export-cameras").selectedOptions.length,
    formatReady = !training || trainingFormatReady(descriptor, includeCameras, selectedCameraCount);
  $("export-submit").disabled = !formatReady;
  const cameraDependency = (descriptor?.conditional_requirements || []).find(
    (requirement) => (requirement.missing_executables || []).length > 0,
  );
  $("export-note").textContent = training
    ? formatReady
      ? `${descriptor.summary} Reward, success and task semantics are never invented.`
      : descriptor?.available && includeCameras && selectedCameraCount > 0 && cameraDependency
        ? `Camera export requires: ${cameraDependency.missing_executables.join(", ")}. Select state and action only, or install the missing encoder.`
        : descriptor?.install || "Install the optional training dependencies to use this exporter."
    : video
      ? "MP4 exports one camera."
      : multi
        ? "Choose up to 64 streams."
        : "Choose one stream.";
}

function openExportDialog() {
  populateExportOptions();
  $("export-range").value = state.range ? "selection" : "all";
  updateExportForm();
  $("export-dialog").showModal();
}

function closeExportDialog() {
  if ($("export-dialog").open) $("export-dialog").close();
}

async function submitExport(event) {
  event.preventDefault();
  const format = $("export-format").value,
    limit = Number($("export-limit").value),
    range = $("export-range").value === "selection" ? state.range : null;
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100000)
    return toast("Record limit must be between 1 and 100000.");
  if ($("export-range").value === "selection" && !range)
    return toast("Create a timeline selection first.");
  closeExportDialog();
  try {
    if (format === "jsonl" || format === "csv") {
      const stream = $("export-stream").value;
      if (!stream) throw new Error("Select a stream.");
      await downloadSelection(format, { stream, limit, range });
      return;
    }
    if (format === "mp4") {
      const camera = $("export-camera").value,
        fps = Number($("export-fps").value);
      if (!camera) throw new Error("Select a camera.");
      if (!Number.isFinite(fps) || fps <= 0 || fps > 240)
        throw new Error("Frame rate must be in (0, 240].");
      await downloadCameraMp4({ camera, fps, limit, range });
      return;
    }
    if (TRAINING_FORMAT_IDS.has(format)) {
      const cameras = [...$("export-cameras").selectedOptions].map((option) => option.value),
        includeCameras = $("export-camera-mode").value === "include",
        datasetName = $("export-dataset-name").value.trim(),
        task = $("export-task").value.trim(),
        robotType = $("export-robot-type").value.trim(),
        actionEncoding = $("export-action-encoding").value,
        invalidActionPolicy = $("export-invalid-action-policy").value;
      if (!datasetName) throw new Error("Enter a dataset name.");
      if (includeCameras && state.cameras.length && !cameras.length)
        throw new Error("Select at least one RGB camera or choose state and action only.");
      await downloadTrainingJob(format, {
        cameras,
        includeCameras,
        datasetName,
        task,
        robotType,
        actionEncoding,
        invalidActionPolicy,
        limit,
        range,
      });
      return;
    }
    const streams = [...$("export-streams").selectedOptions].map((option) => option.value);
    if (!streams.length) throw new Error("Select at least one stream.");
    if (streams.length > 64) throw new Error("Select no more than 64 streams.");
    await downloadJob(format, { streams, limit, range });
  } catch (error) {
    showError(error);
  }
}

function activateTab(tab) {
  const list = tab.closest('[role="tablist"]');
  if (!list) return;
  list.querySelectorAll(':scope > [role="tab"]').forEach((candidate) => {
    const active = candidate === tab,
      panel = $(candidate.getAttribute("aria-controls"));
    candidate.setAttribute("aria-selected", String(active));
    candidate.tabIndex = active ? 0 : -1;
    if (panel) panel.hidden = !active;
  });
  requestAnimationFrame(() => {
    fitCameraCanvases();
    drawCurves();
  });
}

function installTabs() {
  document.querySelectorAll('[role="tablist"]').forEach((list) => {
    const tabs = [...list.querySelectorAll(':scope > [role="tab"]')];
    tabs.forEach((tab) => {
      tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
      tab.addEventListener("click", () => activateTab(tab));
      tab.addEventListener("keydown", (event) => {
        const index = tabs.indexOf(tab);
        let next = null;
        if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
        else if (event.key === "ArrowLeft") next = tabs[(index - 1 + tabs.length) % tabs.length];
        else if (event.key === "Home") next = tabs[0];
        else if (event.key === "End") next = tabs.at(-1);
        if (!next) return;
        event.preventDefault();
        activateTab(next);
        next.focus();
      });
    });
  });
}
function setViewMode(mode) {
  if (!["cameras", "curves", "geometry", "both"].includes(mode)) return;
  state.viewMode = mode;
  $("viewport-stack").dataset.viewMode = mode;
  $("camera-panel").hidden = !["cameras", "both"].includes(mode);
  $("curve-panel").hidden = !["curves", "both"].includes(mode);
  $("geometry-panel").hidden = mode !== "geometry";
  $("camera-curve-splitter").hidden = mode !== "both";
  ["cameras", "curves", "geometry", "both"].forEach((candidate) => {
    const button = $(`view-mode-${candidate}`),
      selected = candidate === mode;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
  if (mode !== "cameras" && !state.curveData.length)
    if (["curves", "both"].includes(mode)) refreshCurves().catch(showError);
  if (mode === "geometry")
    geometryWorkspace.activate().then(updateGeometryAtCursor).catch(showError);
  requestAnimationFrame(() => {
    refreshLayoutBounds();
    fitCameraCanvases();
    drawCurves();
    geometryWorkspace.resize();
  });
}

async function updateGeometryAtCursor() {
  if (state.viewMode !== "geometry" || !state.geometry?.available) return;
  const item = nearestItem();
  if (!item) return;
  await geometryWorkspace.update(item.generation, item.tick);
}
function frameStep(delta) {
  const values = playbackValues(),
    at = values.findIndex((value) => value >= state.cursor);
  if (values.length)
    setCursor(
      values[
        Math.max(
          0,
          Math.min(
            values.length - 1,
            (at < 0 ? values.length - 1 : at) + delta,
          ),
        )
      ],
    );
}
function playbackValues() {
  const primary = [...state.visibleCameras][0],
    clocks = primary ? state.cameraClocks.get(primary) || [] : state.timeline;
  return [...new Set(clocks.map(itemValue).filter(Number.isFinite))].sort(
    (a, b) => a - b,
  );
}
function formatBytes(bytes) {
  const units = ["B", "KiB", "MiB", "GiB"],
    index = Math.min(
      3,
      Math.floor(Math.log(Math.max(1, bytes)) / Math.log(1024)),
    );
  return `${(bytes / 1024 ** index).toFixed(index ? 2 : 0)} ${units[index]}`;
}
function escapeText(value) {
  const node = document.createElement("span");
  node.textContent = value;
  return node.innerHTML;
}
function toast(text) {
  const node = $("toast");
  node.textContent = text;
  node.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => node.classList.remove("show"), 3000);
}
function showError(error) {
  toast(error.message || String(error));
}

function numberFromStyle(name, fallback) {
  const value = Number.parseFloat(getComputedStyle(document.documentElement).getPropertyValue(name));
  return Number.isFinite(value) ? value : fallback;
}

function loadLayout() {
  try {
    return JSON.parse(localStorage.getItem(LAYOUT_STORAGE_KEY) || "{}") || {};
  } catch (_) {
    return {};
  }
}

function saveLayout(layout) {
  localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(layout));
}

function installSplitter({ id, variable, fallback, bounds, fromPointer, keyDelta }) {
  const separator = $(id);
  let layout = loadLayout();
  const clamp = (value) => {
    const [minimum, maximum] = bounds();
    return Math.round(Math.max(minimum, Math.min(maximum, value)));
  };
  const apply = (value, persist = true) => {
    const next = clamp(value);
    document.documentElement.style.setProperty(variable, `${next}px`);
    separator.setAttribute("aria-valuenow", String(next));
    separator.setAttribute("aria-valuemin", String(bounds()[0]));
    separator.setAttribute("aria-valuemax", String(bounds()[1]));
    if (persist) {
      layout = { ...loadLayout(), [id]: next };
      saveLayout(layout);
    }
    return next;
  };
  apply(Number(layout[id]) || fallback, false);
  separator.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    separator.classList.add("dragging");
    try {
      separator.setPointerCapture(event.pointerId);
    } catch (_) {
      // Synthetic PointerEvents do not have an active browser pointer. Real pointer
      // input captures normally; the listeners below still make this testable.
    }
    const move = (pointer) => apply(fromPointer(pointer), false);
    const finish = (pointer) => {
      move(pointer);
      apply(numberFromStyle(variable, fallback));
      separator.classList.remove("dragging");
      separator.removeEventListener("pointermove", move);
      separator.removeEventListener("pointerup", finish);
      separator.removeEventListener("pointercancel", finish);
    };
    separator.addEventListener("pointermove", move);
    separator.addEventListener("pointerup", finish);
    separator.addEventListener("pointercancel", finish);
  });
  separator.addEventListener("dblclick", () => apply(fallback));
  separator.addEventListener("keydown", (event) => {
    const [minimum, maximum] = bounds();
    let next = numberFromStyle(variable, fallback);
    if (event.key === "Home") next = minimum;
    else if (event.key === "End") next = maximum;
    else {
      const delta = keyDelta(event.key, event.shiftKey ? 32 : 8);
      if (!delta) return;
      next += delta;
    }
    event.preventDefault();
    apply(next);
  });
  return () => apply(numberFromStyle(variable, fallback), false);
}

function installSplitters() {
  const refreshers = [
    installSplitter({
      id: "rail-splitter",
      variable: "--rail-width",
      fallback: 270,
      bounds: () => [220, Math.max(220, Math.min(440, $("app-shell").clientWidth - 520))],
      fromPointer: (event) => event.clientX - $("app-shell").getBoundingClientRect().left,
      keyDelta: (key, step) => (key === "ArrowRight" ? step : key === "ArrowLeft" ? -step : 0),
    }),
    installSplitter({
      id: "inspector-splitter",
      variable: "--inspector-width",
      fallback: 360,
      bounds: () => [280, Math.max(280, $("workspace-grid").clientWidth - 420)],
      fromPointer: (event) => $("workspace-grid").getBoundingClientRect().right - event.clientX,
      keyDelta: (key, step) => (key === "ArrowLeft" ? step : key === "ArrowRight" ? -step : 0),
    }),
    installSplitter({
      id: "camera-curve-splitter",
      variable: "--camera-pane-height",
      fallback: 320,
      bounds: () => [120, Math.max(120, $("viewport-stack").clientHeight - 167)],
      fromPointer: (event) =>
        event.clientY - $("viewport-stack").getBoundingClientRect().top - 41,
      keyDelta: (key, step) => (key === "ArrowDown" ? step : key === "ArrowUp" ? -step : 0),
    }),
    installSplitter({
      id: "scene-state-splitter",
      variable: "--scene-tree-height",
      fallback: 240,
      bounds: () => [110, Math.max(110, $("scene-panel").clientHeight - 150)],
      fromPointer: (event) => event.clientY - $("scene-panel").getBoundingClientRect().top,
      keyDelta: (key, step) => (key === "ArrowDown" ? step : key === "ArrowUp" ? -step : 0),
    }),
    installSplitter({
      id: "timeline-splitter",
      variable: "--timeline-height",
      fallback: 315,
      bounds: () => [220, Math.max(220, window.innerHeight - 426)],
      fromPointer: (event) => window.innerHeight - event.clientY,
      keyDelta: (key, step) => (key === "ArrowUp" ? step : key === "ArrowDown" ? -step : 0),
    }),
  ];
  return () => refreshers.forEach((refresh) => refresh());
}

function installTimelineScrollSync() {
  const headers = $("track-header-scroll"),
    timeline = $("timeline-scroll");
  const mirror = (source, target) => {
    if (target.scrollTop !== source.scrollTop) target.scrollTop = source.scrollTop;
  };
  headers.addEventListener("scroll", () => mirror(headers, timeline), { passive: true });
  timeline.addEventListener("scroll", () => mirror(timeline, headers), { passive: true });
}

function installTimelineZoomGestures() {
  [$("timeline-ruler"), $("timeline-overlay")].forEach((canvas) =>
    canvas.addEventListener(
      "wheel",
      (event) => {
        if (event.ctrlKey || event.metaKey || event.altKey) {
          event.preventDefault();
          const rect = canvas.getBoundingClientRect(),
            anchor = valueFor(
              event.clientX - rect.left,
              $("timeline").clientWidth,
              axis(),
            ),
            factor = Math.exp(-event.deltaY * 0.0025);
          setTimelineZoom(state.zoom * factor, anchor);
          return;
        }
        if (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
          event.preventDefault();
          const delta = event.deltaX || event.deltaY;
          panTimeline(delta / Math.max(240, canvas.clientWidth));
        }
      },
      { passive: false },
    ),
  );
}

function installMultiPickers() {
  const pickers = [...document.querySelectorAll(".multi-picker")];
  pickers.forEach((picker) =>
    picker.querySelector("summary")?.addEventListener("click", () => {
      if (!picker.open)
        pickers.forEach((other) => {
          if (other !== picker) other.open = false;
        });
    }),
  );
  document.addEventListener("pointerdown", (event) => {
    pickers.forEach((picker) => {
      if (picker.open && !picker.contains(event.target)) picker.open = false;
    });
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    pickers.forEach((picker) => {
      picker.open = false;
    });
  });
}

function installTooltips() {
  const tooltip = $("button-tooltip");
  let active = null;
  const candidate = (target) =>
    target instanceof Element ? target.closest("[data-tooltip], [title]") : null;
  const content = (target) => {
    if (!target) return "";
    if (!target.dataset.tooltip && target.hasAttribute("title")) {
      target.dataset.tooltip = target.getAttribute("title") || "";
      target.removeAttribute("title");
    }
    return target.dataset.tooltip || "";
  };
  const move = (x, y) => {
    const margin = 8,
      offset = 14,
      width = tooltip.offsetWidth,
      height = tooltip.offsetHeight,
      left = Math.min(window.innerWidth - width - margin, x + offset),
      top = Math.min(window.innerHeight - height - margin, y + offset);
    tooltip.style.transform = `translate(${Math.max(margin, left)}px, ${Math.max(margin, top)}px)`;
  };
  const hide = () => {
    active = null;
    tooltip.hidden = true;
    tooltip.textContent = "";
  };
  document.addEventListener("pointerover", (event) => {
    const target = candidate(event.target),
      text = content(target);
    if (!target || !text) return;
    active = target;
    tooltip.textContent = text;
    tooltip.hidden = false;
    move(event.clientX, event.clientY);
  });
  document.addEventListener("pointermove", (event) => {
    if (active) move(event.clientX, event.clientY);
  });
  document.addEventListener("pointerout", (event) => {
    if (!active || (event.relatedTarget instanceof Node && active.contains(event.relatedTarget))) return;
    if (candidate(event.target) === active) hide();
  });
  document.addEventListener("pointerdown", hide);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") hide();
  });
  window.addEventListener("blur", hide);
}

const refreshLayoutBounds = installSplitters();
installTabs();
installMultiPickers();
installTooltips();
installTimelineScrollSync();
installTimelineZoomGestures();
$("stream-filter").oninput = renderStreams;
$("select-all").onclick = () => {
  state.selected.clear();
  state.streams.forEach((stream) => state.selected.add(stream.stream_id));
  renderStreams();
  renderCurvePicker();
  refreshTimeline().then(refreshCurves).catch(showError);
};
$("select-none").onclick = () => {
  state.selected.clear();
  renderStreams();
  renderCurvePicker();
  refreshTimeline().then(refreshCurves).catch(showError);
};
$("camera-all").onclick = () => {
  state.visibleCameras = new Set(state.cameras.map((camera) => camera.camera));
  renderCameraPicker();
  requestFrames();
};
$("view-mode-cameras").onclick = () => setViewMode("cameras");
$("view-mode-curves").onclick = () => setViewMode("curves");
$("view-mode-geometry").onclick = () => setViewMode("geometry");
$("view-mode-both").onclick = () => setViewMode("both");
$("geometry-fit").onclick = () => geometryWorkspace.fit();
$("camera-single").onclick = () => {
  state.visibleCameras = new Set(
    state.cameras[0] ? [state.cameras[0].camera] : [],
  );
  renderCameraPicker();
  requestFrames();
};
[$("timeline-ruler"), $("timeline-overlay")].forEach((canvas) => {
  canvas.addEventListener("pointerdown", pointerDown);
  canvas.addEventListener("pointermove", pointerMove);
  canvas.addEventListener("pointerup", pointerUp);
  canvas.addEventListener("pointercancel", pointerUp);
});
$("prev-frame").onclick = () => frameStep(-1);
$("next-frame").onclick = () => frameStep(1);
$("jump-in").onclick = () => state.range && setCursor(state.range.in);
$("jump-out").onclick = () => state.range && setCursor(state.range.out);
$("set-in").onclick = () => setRangeBoundary("in");
$("set-out").onclick = () => setRangeBoundary("out");
$("select-range").onclick = () => {
  const a = axis();
  state.range = { in: a.min, out: a.max };
  updateSelectionReadouts();
  drawTimeline();
};
$("clear-range").onclick = () => {
  state.range = null;
  updateSelectionReadouts();
  drawTimeline();
};
$("zoom-in").onclick = () => setTimelineZoom(state.zoom * 1.5);
$("zoom-out").onclick = () => setTimelineZoom(state.zoom / 1.5);
$("zoom-fit").onclick = () => setTimelineZoom(1, axis().min);
$("timeline-zoom").oninput = (event) =>
  setTimelineZoom(Number(event.target.value));
$("axis-mode").onchange = (event) => changeAxisMode(event.target.value);
$("play").onclick = togglePlayback;
$("play-selection").onclick = () => {
  if (!state.range) return;
  stopPlayback();
  $("play-mode").value = "selection";
  setCursor(state.range.in);
  togglePlayback();
};
$("play-mode").onchange = () => {
  if (state.playing) {
    stopPlayback();
    togglePlayback();
  }
};
$("play-rate").onchange = () => {
  if (state.playing) {
    stopPlayback();
    togglePlayback();
  }
};
document.addEventListener("keydown", (event) => {
  const target = event.target;
  if (
    event.defaultPrevented ||
    event.ctrlKey ||
    event.metaKey ||
    event.altKey ||
    target instanceof HTMLInputElement ||
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLButtonElement ||
    target?.isContentEditable
  )
    return;
  if (event.key.toLowerCase() === "i") setRangeBoundary("in");
  else if (event.key.toLowerCase() === "o") setRangeBoundary("out");
  else return;
  event.preventDefault();
});
$("curve-canvas").addEventListener("pointermove", curvePointerMove);
$("curve-canvas").addEventListener("pointerleave", clearCurveHover);
$("curve-fit").onclick = () => {
  setTimelineZoom(1, axis().min);
  drawCurves();
};
$("entity-context-menu").addEventListener("click", (event) => {
  const button = event.target.closest("[data-entity-action]"),
    entity = state.contextEntity;
  if (!button || button.disabled || !entity) return;
  const action = button.dataset.entityAction;
  closeEntityContextMenu();
  runEntityAction(action, entity).catch(showError);
});
$("entity-context-menu").addEventListener("keydown", (event) => {
  const buttons = [...$("entity-context-menu").querySelectorAll("button:not(:disabled)")],
    index = buttons.indexOf(document.activeElement);
  let next = null;
  if (event.key === "ArrowDown") next = buttons[(index + 1 + buttons.length) % buttons.length];
  else if (event.key === "ArrowUp") next = buttons[(index - 1 + buttons.length) % buttons.length];
  else if (event.key === "Home") next = buttons[0];
  else if (event.key === "End") next = buttons.at(-1);
  else if (event.key === "Escape") {
    closeEntityContextMenu();
    return;
  }
  if (!next) return;
  event.preventDefault();
  next.focus();
});
document.addEventListener("pointerdown", (event) => {
  if (!$("entity-context-menu").hidden && !$("entity-context-menu").contains(event.target))
    closeEntityContextMenu();
});
document.addEventListener("contextmenu", (event) => {
  if (!event.target.closest(".entity-row") && !event.target.closest("#entity-context-menu"))
    closeEntityContextMenu();
});
window.addEventListener("blur", closeEntityContextMenu);
window.addEventListener("resize", closeEntityContextMenu);
$("entity-details-close").onclick = closeEntityDetails;
$("entity-details-done").onclick = closeEntityDetails;
$("entity-details-copy-id").onclick = () =>
  copyText(state.selectedEntity || "", "Entity ID copied.").catch(showError);
$("entity-details-copy-state").onclick = () =>
  copyText(JSON.stringify(entityDetailsPayload(), null, 2), "Current entity state copied.").catch(showError);
$("entity-details-dialog").addEventListener("click", (event) => {
  if (event.target === $("entity-details-dialog")) closeEntityDetails();
});
$("export-open").onclick = openExportDialog;
$("export-close").onclick = closeExportDialog;
$("export-cancel").onclick = closeExportDialog;
$("export-kind-recording").onclick = () => setExportKind("recording");
$("export-kind-training").onclick = () => setExportKind("training");
$("export-format").onchange = updateExportForm;
$("export-range").onchange = updateExportForm;
$("export-camera-mode").onchange = updateExportForm;
$("export-form").onsubmit = submitExport;
$("export-dialog").addEventListener("click", (event) => {
  if (event.target === $("export-dialog")) closeExportDialog();
});
$("exit").onclick = async () => {
  stopPlayback();
  try {
    await api("/api/v1/shutdown", { method: "POST", body: "" });
  } finally {
    document.body.textContent = "Viewer closed.";
  }
};
window.onresize = () => {
  refreshLayoutBounds();
  drawTimeline();
  renderTrackHeaders();
  drawCurves();
  fitCameraCanvases();
  geometryWorkspace.resize();
};
new ResizeObserver(fitCameraCanvases).observe($("camera-grid"));
new ResizeObserver(() => geometryWorkspace.resize()).observe($("geometry-panel"));
boot().catch((error) => {
  $("health").className = "badge offline";
  $("health").textContent = "Open failed";
  $("recording-summary").dataset.state = "error";
  renderStateMessage("Recording unavailable", error.message || String(error), "error");
  showError(error);
});
