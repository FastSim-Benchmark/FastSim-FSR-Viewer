import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawn } from "node:child_process";

const [url, chrome, port] = process.argv.slice(2);
if (!url || !chrome || !port) throw new Error("usage: browser_cdp_regression.mjs URL CHROME PORT");
const profile = await mkdtemp(join(tmpdir(), "fastsim-fsr-viewer-cdp-"));
const browser = spawn(chrome, [
  "--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, "--window-size=1920,1080", url,
], { stdio: "ignore" });
const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

try {
  let pages;
  for (let attempt = 0; attempt < 50; attempt += 1) {
    try {
      pages = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      if (pages.some((page) => page.type === "page")) break;
    } catch (_) {}
    await sleep(100);
  }
  const page = pages?.find((candidate) => candidate.type === "page");
  if (!page) throw new Error("Chrome DevTools page did not start");
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0;
  const callbacks = new Map();
  const frames = new Set();
  let aborts = 0, maxInflight = 0;
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const requestId = ++id;
    callbacks.set(requestId, { resolve, reject });
    socket.send(JSON.stringify({ id: requestId, method, params }));
  });
  socket.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.id) {
      const callback = callbacks.get(message.id);
      callbacks.delete(message.id);
      if (message.error) callback.reject(message.error);
      else callback.resolve(message.result);
    } else if (message.method === "Network.requestWillBeSent" && message.params.request.url.includes("/api/v1/frame")) {
      frames.add(message.params.requestId);
      maxInflight = Math.max(maxInflight, frames.size);
    } else if (message.method === "Network.responseReceived" && message.params.response.url.includes("/api/v1/frame")) {
      frames.delete(message.params.requestId);
    } else if (message.method === "Network.loadingFailed") {
      if (message.params.errorText === "net::ERR_ABORTED") aborts += 1;
      frames.delete(message.params.requestId);
    }
  };
  await new Promise((resolve) => { socket.onopen = resolve; });
  await call("Network.enable");
  const evaluate = async (expression) => (await call("Runtime.evaluate", {
    expression, returnByValue: true, awaitPromise: true,
  })).result.value;
  for (let attempt = 0; attempt < 60; attempt += 1) {
    if (await evaluate(`document.querySelectorAll('#camera-grid [data-loaded="true"]').length > 0`)) break;
    await sleep(250);
  }
  const initialLoaded = await evaluate(`document.querySelectorAll('#camera-grid [data-loaded="true"]').length`);
  const initialTag = await evaluate(`document.querySelector('#camera-grid .camera-tile span')?.textContent || ''`);
  await evaluate(`document.querySelector('#play').click()`);
  const playbackSamples = [];
  for (let sample = 0; sample < 8; sample += 1) {
    await sleep(250);
    playbackSamples.push(await evaluate(`(() => ({
      loaded: document.querySelectorAll('#camera-grid [data-loaded="true"]').length,
      canvas: [...document.querySelectorAll('#camera-grid canvas')].map((node) => [node.width, node.height]),
    }))()`));
  }
  await evaluate(`document.querySelector('#play').click()`);
  await sleep(500);

  await evaluate(`(() => {
    const canvas = document.querySelector('#timeline');
    const rect = canvas.getBoundingClientRect();
    const select = (x) => {
      const event = { bubbles: true, clientX: rect.left + x, clientY: rect.top + 10, pointerId: 9 };
      canvas.dispatchEvent(new PointerEvent('pointerdown', event));
      canvas.dispatchEvent(new PointerEvent('pointerup', event));
    };
    // This deliberately runs A → B → A before A's asynchronous decode returns.
    select(16); select(Math.max(40, canvas.clientWidth * .6)); select(16);
  })()`);
  await sleep(750);
  const abaFinalTag = await evaluate(`document.querySelector('#camera-grid .camera-tile span')?.textContent || ''`);

  const layout = await evaluate(`(() => {
    const splitter = document.querySelector('#rail-splitter');
    const before = getComputedStyle(document.documentElement).getPropertyValue('--rail-width').trim();
    const rect = splitter.getBoundingClientRect();
    splitter.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 77, bubbles: true, clientX: rect.left + 2, clientY: rect.top + 2 }));
    splitter.dispatchEvent(new PointerEvent('pointermove', { pointerId: 77, bubbles: true, clientX: 330, clientY: rect.top + 2 }));
    splitter.dispatchEvent(new PointerEvent('pointerup', { pointerId: 77, bubbles: true, clientX: 330, clientY: rect.top + 2 }));
    const dragged = getComputedStyle(document.documentElement).getPropertyValue('--rail-width').trim();
    splitter.focus();
    splitter.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    const moved = getComputedStyle(document.documentElement).getPropertyValue('--rail-width').trim();
    splitter.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    const reset = getComputedStyle(document.documentElement).getPropertyValue('--rail-width').trim();
    return { before, dragged, moved, reset, stored: JSON.parse(localStorage.getItem('fastsim-fsr-viewer.layout.v1') || '{}') };
  })()`);

  const alignment = await evaluate(`(() => {
    const headers = document.querySelector('#track-header-scroll');
    const timeline = document.querySelector('#timeline-scroll');
    const rowHeight = document.querySelector('.track-header-row').getBoundingClientRect().height;
    const probe = (position) => {
      timeline.scrollTop = position;
      timeline.dispatchEvent(new Event('scroll'));
      const index = Math.min(document.querySelectorAll('.track-header-row').length - 1, Math.floor(timeline.scrollTop / rowHeight));
      const row = document.querySelectorAll('.track-header-row')[index];
      return {
        index, headerScroll: headers.scrollTop, timelineScroll: timeline.scrollTop,
        offset: row.getBoundingClientRect().top - headers.getBoundingClientRect().top,
        expected: index * rowHeight - timeline.scrollTop,
      };
    };
    const maximum = Math.min(headers.scrollHeight - headers.clientHeight, timeline.scrollHeight - timeline.clientHeight);
    return { dimensions: { headers: [headers.clientHeight, headers.scrollHeight], timeline: [timeline.clientHeight, timeline.scrollHeight] }, probes: [probe(0), probe(Math.floor(maximum / 2)), probe(maximum)] };
  })()`);
  await call("Page.reload", { ignoreCache: true });
  await sleep(500);
  layout.persistedAfterReload = await evaluate(`getComputedStyle(document.documentElement).getPropertyValue('--rail-width').trim()`);
  const report = { initialLoaded, initialTag, playbackSamples, aborts, maxInflight, abaFinalTag, layout, alignment };
  if (!initialLoaded || playbackSamples.some((sample) => !sample.loaded || !sample.canvas.every(([width, height]) => width && height))) throw new Error(JSON.stringify(report));
  if (aborts || maxInflight > 1) throw new Error(JSON.stringify(report));
  if (abaFinalTag !== initialTag) throw new Error(JSON.stringify(report));
  if (layout.before === layout.dragged || layout.dragged === layout.moved || layout.reset !== "270px" || layout.persistedAfterReload !== "270px" || layout.stored["rail-splitter"] !== 270) throw new Error(JSON.stringify(report));
  if (alignment.dimensions.headers[0] !== alignment.dimensions.timeline[0] || alignment.dimensions.headers[1] !== alignment.dimensions.timeline[1] || alignment.probes.some((probe) => probe.headerScroll !== probe.timelineScroll || Math.abs(probe.offset - probe.expected) > 1)) throw new Error(JSON.stringify(report));
  console.log(JSON.stringify(report));
  socket.close();
} finally {
  if (browser.exitCode === null) {
    const exited = new Promise((resolve) => browser.once("exit", resolve));
    browser.kill();
    await Promise.race([exited, sleep(2_000)]);
  }
  // Chrome can leave a crashpad write briefly after exit; a stale temporary profile
  // must never turn an otherwise successful browser regression into a failure.
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
