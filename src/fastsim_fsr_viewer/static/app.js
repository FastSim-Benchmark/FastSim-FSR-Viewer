"use strict";
import { api, getJSON, token } from "/assets/api.js";
import { createExportJob, waitForExportJob } from "/assets/export-jobs.js";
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
  PLOT_PAD = 12,
  MAX_ROWS = 24,
  LAYOUT_STORAGE_KEY = "fastsim-fsr-viewer.layout.v1";
const state = {
  streams: [],
  cameras: [],
  workspace: null,
  timeline: [],
  rows: [],
  selected: new Set(),
  hidden: new Set(),
  locked: new Set(),
  solo: null,
  collapsed: new Set(),
  cursor: null,
  range: null,
  dragging: null,
  zoom: 1,
  visibleCameras: new Set(),
  cache: new Map(),
  frameScheduler: {
    running: false,
    pending: null,
    activeSignature: null,
    renderedSignature: null,
    promise: Promise.resolve(),
  },
  curveAbort: null,
  curveData: [],
  selectedEntity: null,
  selectedAxis: null,
  playing: false,
  playTimer: null,
  playbackStart: 0,
  playbackOrigin: 0,
  playbackPaint: 0,
  groupOpen: new Set([
    "Robots",
    "Objects",
    "Cameras",
    "Control",
    "Events",
    "Other",
  ]),
};

async function boot() {
  if (!token) throw new Error("Viewer session token is missing from the URL.");
  const [health, inspect, streams, cameras, workspace] = await Promise.all([
    getJSON("/api/v1/health"),
    getJSON("/api/v1/inspect?gap_limit=20"),
    getJSON("/api/v1/streams"),
    getJSON("/api/v1/cameras"),
    getJSON("/api/v1/workspace"),
  ]);
  state.streams = streams.streams;
  state.cameras = cameras.cameras;
  state.workspace = workspace;
  state.streams.forEach((stream) => state.selected.add(stream.stream_id));
  state.cameras.forEach((camera) => state.visibleCameras.add(camera.camera));
  $("health").className = "health ok";
  $("health").lastChild.textContent = "Verified offline session";
  $("file-name").textContent = inspect.file.name;
  $("file-size").textContent = formatBytes(inspect.file.size_bytes);
  $("metric-integrity").textContent = inspect.integrity.primary_integrity;
  $("metric-records").textContent = inspect.counts.records.toLocaleString();
  $("metric-cameras").textContent = String(state.cameras.length);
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
  await refreshTimeline();
  await refreshCurves();
  await requestFrames();
}

function buildRows() {
  const semantic =
    state.workspace?.series?.filter((item) => item.kind === "observation") ||
    [];
  if (semantic.length)
    return semantic.slice(0, MAX_ROWS).map((item, index) => ({
      id: item.field || `${item.stream_id}:${item.component || 0}`,
      stream: state.streams.find(
        (stream) => stream.stream_id === item.stream_id,
      ) || { stream_id: item.stream_id, attributes: {} },
      group: item.entity_id?.startsWith("robots.")
        ? "Robots"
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
    }));
  const rows = [];
  state.streams.forEach((stream, index) => {
    const group = groupFor(stream);
    const shape = stream.attributes?.shape;
    const values =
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
        color: COLORS[(index + component) % COLORS.length],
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
      const check = document.createElement("input");
      check.type = "checkbox";
      check.checked = state.selected.has(stream.stream_id);
      check.onchange = () => {
        check.checked
          ? state.selected.add(stream.stream_id)
          : state.selected.delete(stream.stream_id);
        refreshTimeline().catch(showError);
      };
      const name = document.createElement("span");
      name.className = "stream-name";
      name.textContent = stream.stream_id;
      const kind = document.createElement("span");
      kind.className = "stream-kind";
      kind.textContent = stream.kind;
      row.append(check, name, kind);
      root.append(row);
    });
}
function renderCameraPicker() {
  const pick = $("camera-picker");
  pick.replaceChildren();
  state.cameras.forEach((camera) =>
    pick.add(
      new Option(
        `${camera.camera} · ${camera.frame_count}`,
        camera.camera,
        true,
        true,
      ),
    ),
  );
}
function renderHierarchy() {
  const root = $("hierarchy");
  root.replaceChildren();
  const values = state.workspace.hierarchy.length
    ? state.workspace.hierarchy
    : [{ id: "recording", label: "Recording", kind: "FSR" }];
  values.forEach((entity) => {
    const button = document.createElement("button");
    button.className = "entity-row";
    button.textContent = `◇ ${entity.label}`;
    button.onclick = async () => {
      state.selectedEntity = entity.id;
      state.selectedAxis = null;
      renderCurvePicker();
      refreshCurves().catch(showError);
      const item = semanticClock();
      if (!item) return;
      try {
        const query = new URLSearchParams({
          entity: entity.id,
          generation: String(item.generation),
          tick: String(item.tick),
          limit: "32",
        });
        const data = await getJSON(`/api/v1/entity-state?${query}`);
        $("entity-state").textContent = JSON.stringify(data.values, null, 2);
      } catch (error) {
        showError(error);
      }
    };
    root.append(button);
  });
}

async function refreshTimeline() {
  const query = new URLSearchParams({ limit: "2000", include_gaps: "true" });
  if (state.selected.size && state.selected.size !== state.streams.length)
    state.selected.forEach((id) => query.append("stream", id));
  const data = await getJSON(`/api/v1/timeline?${query}`);
  state.timeline = data.items;
  if (state.cursor === null) {
    const first = state.cameras[0]?.first;
    state.cursor = Number.isFinite(first?.sim_time_s)
      ? first.sim_time_s
      : axis().min;
  }
  $("timeline-status").textContent =
    `${data.items.length.toLocaleString()} records · ${visibleRows().length} visible semantic tracks`;
  renderTrackHeaders();
  drawTimeline();
  syncCursor();
}
function visibleRows() {
  return state.rows.filter(
    (row) =>
      !state.hidden.has(row.id) &&
      (!state.solo || state.solo === row.id) &&
      state.groupOpen.has(row.group),
  );
}
function axis() {
  const values = state.timeline.map((item) =>
    Number.isFinite(item.sim_time_s) ? item.sim_time_s : item.record_sequence,
  );
  const min = values.length ? Math.min(...values) : 0,
    max = values.length ? Math.max(...values) : 1,
    span = Math.max(max - min, 0.0001),
    shown = span / state.zoom;
  return { min, max, start: min, end: min + shown, span };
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
function itemValue(item) {
  return Number.isFinite(item.sim_time_s)
    ? item.sim_time_s
    : item.record_sequence;
}
function drawTimeline() {
  const canvas = $("timeline"),
    scroll = $("timeline-scroll"),
    rows = visibleRows(),
    a = axis(),
    width = Math.max(scroll.clientWidth, 1100),
    height = Math.max(210, rows.length * ROW_H),
    ratio = devicePixelRatio || 1;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  rows.forEach((row, index) => {
    const y = index * ROW_H + ROW_H / 2;
    ctx.strokeStyle = "#343434";
    ctx.beginPath();
    ctx.moveTo(0, (index + 1) * ROW_H - 0.5);
    ctx.lineTo(width, (index + 1) * ROW_H - 0.5);
    ctx.stroke();
    state.timeline.forEach((item) => {
      if (item.stream_id !== row.stream.stream_id) return;
      const x = xFor(itemValue(item), width, a);
      if (x < 0 || x > width) return;
      ctx.fillStyle = row.color;
      ctx.beginPath();
      ctx.arc(x, y, row.type === "image" ? 3.5 : 2.1, 0, Math.PI * 2);
      ctx.fill();
    });
  });
  if (state.range) {
    const left = xFor(state.range.in, width, a),
      right = xFor(state.range.out, width, a);
    ctx.fillStyle = "#60a5fa25";
    ctx.fillRect(left, 0, right - left, height);
    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 2;
    [left, right].forEach((x) => {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    });
  }
  const cursor = xFor(state.cursor, width, a);
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cursor, 0);
  ctx.lineTo(cursor, height);
  ctx.stroke();
  canvas.dataset.axis = "simulation-time";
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
    line.innerHTML = `<button class="track-eye" title="Visible">◉</button><i style="--track-color:${row.color}"></i><div class="track-copy"><strong>${escapeText(row.name)}</strong><span>${escapeText(row.path)} · ${row.type} · ${escapeText(String(row.unit))}</span></div><output>${escapeText(row.current)}</output><button class="track-lock" title="Lock">${state.locked.has(row.id) ? "▣" : "□"}</button><button class="track-solo" title="Solo">S</button>`;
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
function nearestItem() {
  let best = null,
    distance = Infinity;
  state.timeline.forEach((item) => {
    const d = Math.abs(itemValue(item) - state.cursor);
    if (d < distance) {
      best = item;
      distance = d;
    }
  });
  return best;
}
function cameraFrameClock(camera, item) {
  const first = camera?.first;
  if (!first) return null;
  return item?.generation === first.generation ? item : first;
}
function semanticClock() {
  return cameraFrameClock(state.cameras[0], nearestItem()) || nearestItem();
}
function setCursor(value) {
  state.cursor = snap(value);
  $("cursor-readout").textContent = cursorText();
  $("state-clock").textContent = cursorText();
  drawTimeline();
  drawCurves();
  updateCurrentValues();
  requestFrames();
}
function cursorText() {
  return Number.isFinite(state.cursor) ? `${state.cursor.toFixed(3)} s` : "—";
}
function snap(value) {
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
    button.className = "tiny ghost";
    button.textContent = `${state.groupOpen.has(group) ? "▾" : "▸"} ${group}`;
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
  restore.textContent = "Restore hidden";
  restore.onclick = () => {
    state.hidden.clear();
    state.solo = null;
    renderTrackHeaders();
    drawTimeline();
  };
  root.append(restore);
}
function syncCursor() {
  $("timeline").dataset.axis = state.timeline.some((item) =>
    Number.isFinite(item.sim_time_s),
  )
    ? "simulation-time"
    : "record-sequence";
  $("cursor-readout").textContent = cursorText();
  $("state-clock").textContent = cursorText();
  $("selection-readout").textContent = state.range
    ? `${state.range.in.toFixed(3)}–${state.range.out.toFixed(3)} s`
    : "All";
  renderGroupControls();
  requestFrames();
}
function pointerDown(event) {
  const canvas = $("timeline"),
    rect = canvas.getBoundingClientRect(),
    a = axis(),
    x = event.clientX - rect.left + $("timeline-scroll").scrollLeft,
    value = valueFor(x, canvas.clientWidth, a);
  const handles = state.range
    ? [
        xFor(state.range.in, canvas.clientWidth, a),
        xFor(state.range.out, canvas.clientWidth, a),
      ]
    : [];
  const mode = handles.some((handle) => Math.abs(handle - x) < 9)
    ? Math.abs(handles[0] - x) < Math.abs(handles[1] - x)
      ? "in"
      : "out"
    : "range";
  state.dragging = {
    mode,
    start: value,
    original: state.range && { ...state.range },
  };
  if (mode === "range") state.range = { in: snap(value), out: snap(value) };
  setCursor(value);
}
function pointerMove(event) {
  if (!state.dragging) return;
  const canvas = $("timeline"),
    rect = canvas.getBoundingClientRect(),
    a = axis(),
    value = snap(
      valueFor(
        event.clientX - rect.left + $("timeline-scroll").scrollLeft,
        canvas.clientWidth,
        a,
      ),
    ),
    drag = state.dragging;
  if (drag.mode === "range")
    state.range = {
      in: Math.min(drag.start, value),
      out: Math.max(drag.start, value),
    };
  else if (drag.mode === "in")
    state.range = { ...drag.original, in: Math.min(value, drag.original.out) };
  else
    state.range = { ...drag.original, out: Math.max(value, drag.original.in) };
  setCursor(value);
}
function pointerUp() {
  state.dragging = null;
  if (state.range && state.range.in === state.range.out) state.range = null;
  $("selection-readout").textContent = state.range
    ? `${state.range.in.toFixed(3)}–${state.range.out.toFixed(3)} s`
    : "All";
  $("in-out-readout").textContent = state.range
    ? `In ${state.range.in.toFixed(3)} · Out ${state.range.out.toFixed(3)}`
    : "In — · Out —";
  drawTimeline();
}
function frameWork() {
  const item = nearestItem();
  const cameras = [...state.visibleCameras].slice(0, 9).map((camera) => {
    const clock = cameraFrameClock(
      state.cameras.find((value) => value.camera === camera),
      item,
    );
    return { camera, generation: clock?.generation, tick: clock?.tick };
  });
  return {
    cameras,
    signature: cameras
      .map(({ camera, generation, tick }) => `${camera}/${generation ?? "-"}/${tick ?? "-"}`)
      .join("|"),
  };
}

function requestFrames() {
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
  const fragment = document.createDocumentFragment();
  const results = await Promise.all(work.cameras.map(createFrameTile));
  results.forEach(({ tile }) => fragment.append(tile));
  const rendered = results.every(({ rendered: success }) => success);
  if (!results.length)
    fragment.append(
      Object.assign(document.createElement("div"), {
        className: "empty",
        textContent: "No RGB cameras selected.",
      }),
    );
  const root = $("camera-grid");
  // This is intentionally the only replacement: old successful frames remain visible
  // while the single in-flight frame work is running. A failed refresh also leaves
  // that known-good frame in place instead of replacing it with a blank/error tile.
  if (rendered || !root.querySelector('[data-loaded="true"]')) root.replaceChildren(fragment);
  return rendered;
}

async function createFrameTile({ camera, generation, tick }) {
  if (generation === undefined || tick === undefined)
    return {
      rendered: true,
      tile: Object.assign(document.createElement("div"), {
        className: "empty",
        textContent: `${camera} · no indexed frame`,
      }),
    };
  const tile = document.createElement("div"),
    canvas = document.createElement("canvas"),
    tag = document.createElement("span");
  tile.className = "camera-tile";
  tag.textContent = `${camera} · g${generation} t${tick}`;
  tile.append(canvas, tag);
  try {
    const key = `${camera}/${generation}/${tick}`;
    let blob = state.cache.get(key);
    if (!blob) {
      const query = new URLSearchParams({
        camera,
        generation: String(generation),
        tick: String(tick),
        mode: "at_or_before",
      });
      blob = await api(`/api/v1/frame?${query}`).then((response) => response.blob());
      state.cache.set(key, blob);
      if (state.cache.size > 20) state.cache.delete(state.cache.keys().next().value);
    }
    const image = await createImageBitmap(blob);
    canvas.width = image.width;
    canvas.height = image.height;
    canvas.getContext("2d").drawImage(image, 0, 0);
    image.close();
    tile.dataset.loaded = "true";
    return { tile, rendered: true };
  } catch (error) {
    tile.dataset.error = "true";
    tag.textContent = `${camera} · ${error.message || "frame unavailable"}`;
    return { tile, rendered: false };
  }
}
function renderCurvePicker() {
  const picker = $("curve-picker"),
    entity =
      state.selectedEntity ||
      state.workspace?.series?.find((item) => item.kind === "observation")
        ?.entity_id,
    candidates = (state.workspace?.series || []).filter(
      (item) =>
        item.kind === "observation" &&
        item.entity_id === entity &&
        item.path?.endsWith("robot.joint_position"),
    );
  picker.replaceChildren();
  candidates.forEach((item, index) =>
    picker.add(new Option(item.label, item.field, index === 0, index === 0)),
  );
  state.selectedAxis = picker.selectedOptions[0]?.value || null;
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
    joint = state.workspace?.series?.find(
      (item) => item.field === (state.selectedAxis || $("curve-picker").value),
    );
  try {
    const results = joint
      ? [
          await getJSON(
            `/api/v1/joint-comparison?${new URLSearchParams({ entity: joint.entity_id, axis: joint.label, limit: "4000", pixels: String(pixels) })}`,
          ),
        ]
      : [];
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
function drawCurves() {
  const canvas = $("curve-canvas");
  if (!canvas) return;
  const width = Math.max(320, canvas.clientWidth || 800),
    height = 180,
    ratio = devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = "#181818";
  ctx.fillRect(0, 0, width, height);
  const data = state.curveData
    .flatMap((series, index) =>
      series.schema === "fastsim-fsr-viewer-joint-comparison/1"
        ? ["measured", "target", "error"].map((key, offset) => ({
            series: { ...series, stream_id: `${series.axis} ${key}` },
            index: index * 3 + offset,
            points: series.samples
              .map((sample) => ({
                x: Number.isFinite(sample.sim_time_s)
                  ? sample.sim_time_s
                  : sample.tick,
                y: scalar(sample[key]),
              }))
              .filter((point) => point.y !== null),
          }))
        : {
            series,
            index,
            points: series.samples
              .map((sample) => ({
                x: Number.isFinite(sample.sim_time_s)
                  ? sample.sim_time_s
                  : sample.tick,
                y: scalar(sample.value),
              }))
              .filter((point) => point.y !== null),
          },
    )
    .filter((item) => item.points.length);
  const all = data.flatMap((item) => item.points);
  if (!all.length) {
    $("curve-legend").textContent =
      "No compatible numeric samples are available at this selection.";
    return;
  }
  const minX = Math.min(...all.map((point) => point.x)),
    maxX = Math.max(...all.map((point) => point.x)),
    minY = Math.min(...all.map((point) => point.y)),
    maxY = Math.max(...all.map((point) => point.y)),
    spanX = Math.max(0.000001, maxX - minX),
    spanY = Math.max(0.000001, maxY - minY);
  ctx.strokeStyle = "#343434";
  ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
  data.forEach(({ series, index, points }) => {
    ctx.strokeStyle = COLORS[index % COLORS.length];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    points.forEach((point, position) => {
      const x = ((point.x - minX) / spanX) * (width - 1),
        y = height - 1 - ((point.y - minY) / spanY) * (height - 1);
      position ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  });
  const x = ((state.cursor - minX) / spanX) * (width - 1);
  if (x >= 0 && x <= width) {
    ctx.strokeStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  $("curve-legend").textContent = data
    .map(
      ({ series, index }) =>
        `${COLORS[index % COLORS.length]} ${series.stream_id}`,
    )
    .join("  ·  ");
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
  if (state.playTimer) cancelAnimationFrame(state.playTimer);
  state.playTimer = null;
  $("play").textContent = "▶";
}
function valueAtOrBefore(values, target) {
  let low = 0,
    high = values.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (values[middle] <= target) low = middle + 1;
    else high = middle;
  }
  return values[Math.max(0, low - 1)];
}
function togglePlayback() {
  if (state.playing) {
    stopPlayback();
    return;
  }
  const bounds = playbackBounds(),
    rate = Number($("play-rate").value) || 1,
    values = [...new Set(state.timeline.map(itemValue))].sort((a, b) => a - b);
  if (!values.length) return;
  state.playing = true;
  state.playbackStart = performance.now();
  state.playbackOrigin = Math.max(
    bounds.in,
    Math.min(bounds.out, state.cursor),
  );
  state.playbackPaint = 0;
  $("play").textContent = "❚❚";
  const advance = (now) => {
    if (!state.playing) return;
    let target =
      state.playbackOrigin + ((now - state.playbackStart) / 1000) * rate;
    if (target > bounds.out) {
      if (!bounds.loop) {
        setCursor(bounds.out);
        stopPlayback();
        return;
      }
      target =
        bounds.in + ((target - bounds.in) % (bounds.out - bounds.in || 1));
      state.playbackOrigin = target;
      state.playbackStart = now;
    }
    if (now - state.playbackPaint >= 66) {
      setCursor(valueAtOrBefore(values, target));
      state.playbackPaint = now;
    }
    state.playTimer = requestAnimationFrame(advance);
  };
  state.playTimer = requestAnimationFrame(advance);
}
function downloadSelection(format) {
  const stream =
    [...$("curve-picker").selectedOptions][0]?.value || [...state.selected][0];
  if (!stream) {
    toast("Select one stream before exporting.");
    return;
  }
  const query = new URLSearchParams({ format, stream, limit: "2000" });
  if (state.range) {
    query.set("start_time", String(state.range.in));
    query.set("end_time", String(state.range.out));
  }
  api(`/api/v1/export?${query}`)
    .then((response) => response.blob())
    .then((blob) => {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `fsr-selection.${format}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 0);
      toast(`${format.toUpperCase()} selection downloaded.`);
    })
    .catch(showError);
}
function downloadCameraMp4() {
  const camera = [...state.visibleCameras][0] || state.cameras[0]?.camera;
  if (!camera) {
    toast("Select an RGB camera before exporting MP4.");
    return;
  }
  const request = { format: "mp4", camera, limit: 2000 };
  if (state.range)
    Object.assign(request, {
      start_time: state.range.in,
      end_time: state.range.out,
    });
  toast("Queued atomic MP4 export…");
  createExportJob(api, request)
    .then((job) =>
      waitForExportJob(api, job, {
        onProgress: (next) =>
          toast(`MP4 export ${Math.round(next.progress * 100)}%`),
      }),
    )
    .then((job) => api(`/api/v1/export-jobs/${job.id}/download`))
    .then((response) => response.blob())
    .then((blob) => {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `${camera}.mp4`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 0);
      toast("MP4 selection downloaded.");
    })
    .catch(showError);
}
function downloadJob(format) {
  const streams = [...state.selected];
  if (!streams.length)
    return toast("Select at least one stream before exporting.");
  const request = { format, streams, limit: 2000 };
  if (state.range)
    Object.assign(request, {
      start_time: state.range.in,
      end_time: state.range.out,
    });
  toast(`Queued ${format.toUpperCase()} export…`);
  createExportJob(api, request)
    .then((job) =>
      waitForExportJob(api, job, {
        onProgress: (next) =>
          toast(
            `${format.toUpperCase()} export ${Math.round(next.progress * 100)}%`,
          ),
      }),
    )
    .then((job) => api(`/api/v1/export-jobs/${job.id}/download`))
    .then((response) => response.blob())
    .then((blob) => {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `fsr-selection.${format === "fsr" ? "fsr" : "zip"}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 0);
    })
    .catch(showError);
}
function frameStep(delta) {
  const values = [...new Set(state.timeline.map(itemValue))].sort(
      (a, b) => a - b,
    ),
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
      id: "camera-splitter",
      variable: "--camera-height",
      fallback: 320,
      bounds: () => [250, Math.max(250, $("viewport-stack").clientHeight - 166)],
      fromPointer: (event) => event.clientY - $("viewport-stack").getBoundingClientRect().top,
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

const refreshLayoutBounds = installSplitters();
installTimelineScrollSync();
$("stream-filter").oninput = renderStreams;
$("select-all").onclick = () => {
  const all = state.selected.size !== state.streams.length;
  state.selected.clear();
  if (all)
    state.streams.forEach((stream) => state.selected.add(stream.stream_id));
  renderStreams();
  renderCurvePicker();
  refreshTimeline().then(refreshCurves).catch(showError);
};
$("camera-picker").onchange = (event) => {
  state.visibleCameras = new Set(
    [...event.target.selectedOptions].map((option) => option.value),
  );
  requestFrames();
};
$("camera-all").onclick = () => {
  state.visibleCameras = new Set(state.cameras.map((camera) => camera.camera));
  renderCameraPicker();
  requestFrames();
};
$("camera-single").onclick = () => {
  state.visibleCameras = new Set(
    state.cameras[0] ? [state.cameras[0].camera] : [],
  );
  renderCameraPicker();
  requestFrames();
};
$("timeline").addEventListener("pointerdown", pointerDown);
$("timeline").addEventListener("pointermove", pointerMove);
$("timeline").addEventListener("pointerup", pointerUp);
$("prev-frame").onclick = () => frameStep(-1);
$("next-frame").onclick = () => frameStep(1);
$("jump-in").onclick = () => state.range && setCursor(state.range.in);
$("jump-out").onclick = () => state.range && setCursor(state.range.out);
$("select-range").onclick = () => {
  const a = axis();
  state.range = { in: a.min, out: a.max };
  pointerUp();
};
$("clear-range").onclick = () => {
  state.range = null;
  pointerUp();
};
$("zoom-in").onclick = () => {
  state.zoom = Math.min(64, state.zoom * 1.5);
  drawTimeline();
};
$("zoom-out").onclick = () => {
  state.zoom = Math.max(1, state.zoom / 1.5);
  drawTimeline();
};
$("play").onclick = togglePlayback;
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
$("curve-picker").onchange = (event) => {
  state.selectedAxis = event.target.value;
  refreshCurves().catch(showError);
};
$("curve-fit").onclick = () => {
  state.zoom = 1;
  drawCurves();
};
$("export-json").onclick = () => downloadSelection("jsonl");
$("export-csv").onclick = () => downloadSelection("csv");
$("export-fsr").onclick = () => downloadJob("fsr");
$("export-bundle").onclick = () => downloadJob("bundle");
$("export-mp4").onclick = downloadCameraMp4;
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
};
boot().catch((error) => {
  $("health").className = "health error";
  $("health").lastChild.textContent = "Open failed";
  showError(error);
});
