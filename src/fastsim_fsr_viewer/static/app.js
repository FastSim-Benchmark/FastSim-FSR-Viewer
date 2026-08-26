"use strict";

const token = new URLSearchParams(location.hash.slice(1)).get("token") || "";
const state = { inspect: null, streams: [], cameras: [], timeline: [], points: [], selected: new Set() };
const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-FSR-Viewer-Token", token);
  const response = await fetch(path, { ...options, headers, cache: "no-store" });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try { message = (await response.json()).error.message; } catch (_) { /* keep status */ }
    throw new Error(message);
  }
  return response;
}

async function boot() {
  if (!token) throw new Error("Viewer session token is missing from the URL.");
  const [health, inspect, streams, cameras] = await Promise.all([
    api("/api/v1/health").then((r) => r.json()),
    api("/api/v1/inspect?gap_limit=100").then((r) => r.json()),
    api("/api/v1/streams").then((r) => r.json()),
    api("/api/v1/cameras").then((r) => r.json()),
  ]);
  state.inspect = inspect;
  state.streams = streams.streams;
  state.cameras = cameras.cameras;
  state.streams.forEach((stream) => state.selected.add(stream.stream_id));
  renderHealth(health);
  renderSummary();
  renderStreams();
  renderInspector();
  renderCameras();
  await refreshTimeline();
}

function renderHealth() {
  $("health").className = "health ok";
  $("health").lastChild.textContent = "Verified offline session";
}

function renderSummary() {
  const info = state.inspect;
  $("file-name").textContent = info.file.name;
  $("file-size").textContent = formatBytes(info.file.size_bytes);
  $("metric-integrity").textContent = info.integrity.primary_integrity;
  $("metric-records").textContent = info.counts.records.toLocaleString();
  $("metric-streams").textContent = info.counts.streams.toLocaleString();
  $("metric-gaps").textContent = info.counts.gaps.toLocaleString();
  $("generation").value = info.timeline.generations.at(-1)?.generation ?? 0;
}

function renderStreams() {
  const list = $("stream-list");
  list.replaceChildren();
  const filter = $("stream-filter").value.toLowerCase();
  state.streams.filter((item) => item.stream_id.toLowerCase().includes(filter)).forEach((stream) => {
    const row = document.createElement("label"); row.className = "stream-item";
    const input = document.createElement("input"); input.type = "checkbox";
    input.checked = state.selected.has(stream.stream_id);
    input.addEventListener("change", () => input.checked ? state.selected.add(stream.stream_id) : state.selected.delete(stream.stream_id));
    const name = document.createElement("span"); name.className = "stream-name"; name.textContent = stream.stream_id;
    const kind = document.createElement("span"); kind.className = "stream-kind"; kind.textContent = stream.kind;
    row.append(input, name, kind); list.append(row);
  });
}

function renderInspector() {
  $("manifest").textContent = pretty(state.inspect.manifest);
  const root = $("integrity"); root.replaceChildren();
  const values = {
    "Container": state.inspect.integrity.format,
    "Primary integrity": state.inspect.integrity.primary_integrity,
    "Command replayable": state.inspect.integrity.command_replayable,
    "Content SHA-256": state.inspect.integrity.content_sha256,
    "Index SHA-256": state.inspect.integrity.index_sha256,
    "Completion": JSON.stringify(state.inspect.integrity.completion),
  };
  Object.entries(values).forEach(([key, value]) => {
    const card = document.createElement("div"); card.className = "file-card integrity-card";
    const copy = document.createElement("div"); copy.className = "file-copy";
    const title = document.createElement("strong"); title.textContent = key;
    const detail = document.createElement("span"); detail.textContent = String(value);
    copy.append(title, detail); card.append(copy); root.append(card);
  });
}

function renderCameras() {
  const select = $("camera-select"); select.replaceChildren();
  if (!state.cameras.length) {
    const option = document.createElement("option"); option.textContent = "No cameras"; option.value = ""; select.append(option);
    return;
  }
  state.cameras.forEach((camera) => {
    const option = document.createElement("option"); option.value = camera.camera;
    option.textContent = `${camera.camera} · ${camera.frame_count} frames`; select.append(option);
  });
  const stream = state.cameras[0].roles.rgb;
  const last = state.streams.find((item) => item.stream_id === stream)?.last;
  if (last) { $("generation").value = last.generation; $("frame-tick").value = last.tick; loadFrame(); }
}

async function refreshTimeline() {
  const params = new URLSearchParams();
  if (!state.selected.size) {
    state.timeline = []; drawTimeline();
    $("timeline-status").textContent = "No streams selected";
    return;
  }
  // No stream query means "all streams". Besides producing a shorter URL, this
  // keeps recordings with hundreds of streams below HTTP query-field limits.
  if (state.selected.size !== state.streams.length) {
    state.selected.forEach((stream) => params.append("stream", stream));
  }
  params.set("limit", "2000"); params.set("include_gaps", "true");
  const generation = $("generation").value;
  if (generation !== "") params.set("generation", generation);
  if ($("start-time").value !== "") params.set("start_time", $("start-time").value);
  if ($("end-time").value !== "") params.set("end_time", $("end-time").value);
  const data = await api(`/api/v1/timeline?${params}`).then((r) => r.json());
  state.timeline = data.items;
  drawTimeline();
  $("timeline-status").textContent = `${data.items.length.toLocaleString()} records${data.has_more ? " · more available" : ""}`;
}

function drawTimeline() {
  const canvas = $("timeline"); const ratio = devicePixelRatio || 1;
  const width = canvas.clientWidth; const height = canvas.clientHeight;
  canvas.width = Math.floor(width * ratio); canvas.height = Math.floor(height * ratio);
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio); ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(255,255,255,.07)"; ctx.lineWidth = 1;
  for (let y = 40; y < height; y += 45) { ctx.beginPath(); ctx.moveTo(18, y); ctx.lineTo(width - 18, y); ctx.stroke(); }
  if (!state.timeline.length) { state.points = []; return; }
  const times = state.timeline.map((item) => item.sim_time_s).filter((value) => Number.isFinite(value));
  const useSimulationTime = times.length > 0;
  canvas.dataset.axis = useSimulationTime ? "simulation-time" : "record-sequence";
  const axisValues = state.timeline.map((item) => useSimulationTime && Number.isFinite(item.sim_time_s)
    ? item.sim_time_s : item.record_sequence);
  const min = Math.min(...axisValues); const max = Math.max(...axisValues); const span = Math.max(max - min, 1);
  const lanes = new Map(); state.timeline.forEach((item) => { if (!lanes.has(item.stream_id)) lanes.set(item.stream_id, lanes.size); });
  const laneHeight = Math.min(38, (height - 38) / Math.max(1, lanes.size)); state.points = [];
  state.timeline.forEach((item, index) => {
    const axisValue = axisValues[index];
    const x = 20 + ((axisValue - min) / span) * (width - 40);
    const y = 26 + lanes.get(item.stream_id) * laneHeight;
    const color = colorFor(item.kind); ctx.fillStyle = color;
    if (item.kind === "gap") { ctx.fillRect(x - 2, y - 8, 4, 16); }
    else { ctx.beginPath(); ctx.arc(x, y, item.kind === "media" ? 4 : 3, 0, Math.PI * 2); ctx.fill(); }
    state.points.push({ x, y, item, index });
  });
}

function colorFor(kind) {
  if (kind.startsWith("control")) return "#8a9dff";
  if (kind === "media") return "#62b5ff";
  if (kind === "observation" || kind === "calibration") return "#77e6c3";
  if (kind === "gap") return "#ff7f90";
  return "#ffcc79";
}

async function inspectPoint(event) {
  const rect = $("timeline").getBoundingClientRect(); const x = event.clientX - rect.left; const y = event.clientY - rect.top;
  let closest = null; let distance = 14;
  state.points.forEach((point) => { const current = Math.hypot(point.x - x, point.y - y); if (current < distance) { closest = point; distance = current; } });
  if (!closest) return;
  const item = closest.item; $("detail-kind").textContent = item.kind;
  if (item.kind === "gap") { $("detail").textContent = pretty(item); return; }
  try {
    const params = new URLSearchParams({ stream: item.stream_id, sequence: item.record_sequence });
    $("detail").textContent = pretty(await api(`/api/v1/record?${params}`).then((r) => r.json()));
  } catch (error) { toast(error.message); }
}

async function loadFrame() {
  const camera = $("camera-select").value; if (!camera) return;
  const params = new URLSearchParams({ camera, generation: $("generation").value, tick: $("frame-tick").value, mode: "at_or_before" });
  try {
    const blob = await api(`/api/v1/frame?${params}`).then((r) => r.blob());
    const bitmap = await createImageBitmap(blob); const canvas = $("camera-canvas");
    canvas.width = bitmap.width; canvas.height = bitmap.height; canvas.getContext("2d").drawImage(bitmap, 0, 0); bitmap.close();
    $("camera-empty").classList.add("hidden");
    $("frame-clock").textContent = `generation ${$("generation").value} · tick ${$("frame-tick").value}`;
  } catch (error) { toast(error.message); }
}

async function showCalibration() {
  const params = new URLSearchParams({ camera: $("camera-select").value, generation: $("generation").value, tick: $("frame-tick").value });
  try { $("detail-kind").textContent = "calibration"; $("detail").textContent = pretty(await api(`/api/v1/calibration?${params}`).then((r) => r.json())); }
  catch (error) { toast(error.message); }
}

async function saveFrame() {
  const params = new URLSearchParams({ camera: $("camera-select").value, generation: $("generation").value, tick: $("frame-tick").value });
  try { download(await api(`/api/v1/frame?${params}`).then((r) => r.blob()), `${$("camera-select").value}-${$("generation").value}-${$("frame-tick").value}.png`); }
  catch (error) { toast(error.message); }
}

async function downloadRange(format) {
  const stream = [...state.selected][0]; if (!stream) { toast("Select at least one stream."); return; }
  const params = new URLSearchParams({ format, stream, limit: "2000" });
  if ($("generation").value !== "") params.set("generation", $("generation").value);
  if ($("start-time").value !== "") params.set("start_time", $("start-time").value);
  if ($("end-time").value !== "") params.set("end_time", $("end-time").value);
  try { download(await api(`/api/v1/export?${params}`).then((r) => r.blob()), `${stream.replaceAll(".", "-")}.${format}`); }
  catch (error) { toast(error.message); }
}

function download(blob, name) { const url = URL.createObjectURL(blob); const link = document.createElement("a"); link.href = url; link.download = name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }
function pretty(value) { return JSON.stringify(value, null, 2); }
function formatBytes(bytes) { const units = ["B", "KiB", "MiB", "GiB", "TiB"]; let value = bytes; let index = 0; while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; } return `${value.toFixed(index ? 2 : 0)} ${units[index]}`; }
function toast(message) { const root = $("toast"); root.textContent = message; root.classList.add("show"); clearTimeout(toast.timer); toast.timer = setTimeout(() => root.classList.remove("show"), 3500); }

document.querySelectorAll(".nav-tab").forEach((button) => button.addEventListener("click", () => {
  document.querySelectorAll(".nav-tab,.tab-panel").forEach((item) => item.classList.remove("active"));
  button.classList.add("active"); $(`${button.dataset.tab}-panel`).classList.add("active");
}));
$("stream-filter").addEventListener("input", renderStreams);
$("select-all").addEventListener("click", () => { const all = state.selected.size !== state.streams.length; state.selected.clear(); if (all) state.streams.forEach((item) => state.selected.add(item.stream_id)); renderStreams(); });
$("refresh").addEventListener("click", () => refreshTimeline().catch((error) => toast(error.message)));
$("timeline").addEventListener("click", inspectPoint);
$("load-frame").addEventListener("click", loadFrame);
$("show-calibration").addEventListener("click", showCalibration);
$("save-frame").addEventListener("click", saveFrame);
$("export-json").addEventListener("click", () => downloadRange("jsonl"));
$("export-csv").addEventListener("click", () => downloadRange("csv"));
$("exit").addEventListener("click", async () => { try { await api("/api/v1/shutdown", { method: "POST", body: "" }); } finally { document.body.replaceChildren("Viewer closed."); } });
window.addEventListener("resize", drawTimeline);
window.addEventListener("pagehide", () => { fetch("/api/v1/shutdown", { method: "POST", headers: { "X-FSR-Viewer-Token": token }, body: "", keepalive: true }).catch(() => {}); });

boot().catch((error) => { $("health").className = "health error"; $("health").lastChild.textContent = "Open failed"; toast(error.message); });
