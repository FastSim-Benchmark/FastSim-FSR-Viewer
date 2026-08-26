import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawn } from "node:child_process";

const [url, chrome, port, screenshot] = process.argv.slice(2);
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
  let aborts = 0, maxInflight = 0, frameRequestsStarted = 0;
  const timelineOverviewRequests = [];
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
    } else if (message.method === "Network.requestWillBeSent") {
      if (message.params.request.url.includes("/api/v1/frame")) {
        frameRequestsStarted += 1;
        frames.add(message.params.requestId);
        maxInflight = Math.max(maxInflight, frames.size);
      } else if (message.params.request.url.includes("/api/v1/timeline-overview")) {
        timelineOverviewRequests.push(message.params.request.url);
      }
    } else if (message.method === "Network.loadingFinished") {
      frames.delete(message.params.requestId);
    } else if (message.method === "Network.loadingFailed") {
      const wasFrame = frames.delete(message.params.requestId);
      if (wasFrame && message.params.errorText === "net::ERR_ABORTED") aborts += 1;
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
  const initial = await evaluate(`(() => {
    const canvas = document.querySelector('#camera-grid .camera-tile canvas');
    const frame = () => ({
      generation: Number(canvas?.dataset.actualGeneration),
      tick: Number(canvas?.dataset.actualTick),
      recordSequence: Number(canvas?.dataset.actualRecordSequence),
      presentedAtMs: performance.now(),
    });
    window.__fsrInitialCanvas = canvas;
    window.__fsrPresentations = [frame()];
    window.__fsrPresentationObserver?.disconnect();
    window.__fsrPresentationObserver = new MutationObserver(() => {
      const next = frame(), previous = window.__fsrPresentations.at(-1);
      if (!previous || next.recordSequence !== previous.recordSequence || next.tick !== previous.tick)
        window.__fsrPresentations.push(next);
    });
    window.__fsrPresentationObserver.observe(canvas, {
      attributes: true,
      attributeFilter: ['data-actual-generation', 'data-actual-tick', 'data-actual-record-sequence'],
    });
    return { frame: frame(), dimensions: [canvas?.width || 0, canvas?.height || 0] };
  })()`);
  const defaultRange = await evaluate(`(() => ({
    selection: document.querySelector('#selection-readout').textContent,
    boundaries: document.querySelector('#in-out-readout').textContent,
    playEnabled: !document.querySelector('#play-selection').disabled,
  }))()`);

  // A -> B -> A is synchronous at the controls, while decode/presentation is async.
  await evaluate(`(() => {
    document.querySelector('#next-frame').click();
    document.querySelector('#prev-frame').click();
  })()`);
  await sleep(750);
  const aba = await evaluate(`(() => {
    const canvas = document.querySelector('#camera-grid .camera-tile canvas');
    return {
      canvasSame: canvas === window.__fsrInitialCanvas,
      frame: {
        generation: Number(canvas?.dataset.actualGeneration),
        tick: Number(canvas?.dataset.actualTick),
        recordSequence: Number(canvas?.dataset.actualRecordSequence),
      },
    };
  })()`);
  const latestDesired = aba.frame.generation === initial.frame.generation &&
    aba.frame.tick === initial.frame.tick &&
    aba.frame.recordSequence === initial.frame.recordSequence;

  const playbackClickAtMs = await evaluate(`(() => {
    window.__fsrPresentations = [(${JSON.stringify(initial.frame)})];
    const clickedAt = performance.now();
    document.querySelector('#play').click();
    return clickedAt;
  })()`);
  const playbackSamples = [];
  for (let sample = 0; sample < 8; sample += 1) {
    await sleep(250);
    playbackSamples.push(await evaluate(`(() => {
      const canvas = document.querySelector('#camera-grid .camera-tile canvas');
      return {
        loaded: document.querySelectorAll('#camera-grid [data-loaded="true"]').length,
        canvas: [canvas?.width || 0, canvas?.height || 0],
        canvasSame: canvas === window.__fsrInitialCanvas,
        frame: {
          generation: Number(canvas?.dataset.actualGeneration),
          tick: Number(canvas?.dataset.actualTick),
          recordSequence: Number(canvas?.dataset.actualRecordSequence),
        },
      };
    })()`));
  }
  await evaluate(`document.querySelector('#play').click()`);
  await sleep(500);
  const playbackFrames = await evaluate(`window.__fsrPresentations`);
  const playbackMonotonic = playbackFrames.length >= 2 && playbackFrames.every((frame, index) => {
    if (!index) return true;
    const previous = playbackFrames[index - 1];
    return frame.recordSequence >= previous.recordSequence &&
      (frame.generation > previous.generation ||
        (frame.generation === previous.generation && frame.tick >= previous.tick));
  });
  const playbackAdvanced = playbackFrames.some((frame) => frame.recordSequence > playbackFrames[0].recordSequence);
  const playbackTickSteps = playbackFrames.slice(1).map((frame, index) =>
    frame.generation === playbackFrames[index].generation
      ? frame.tick - playbackFrames[index].tick
      : 0,
  );
  const playbackPresentationIntervalsMs = playbackFrames.slice(1).map(
    (frame, index) => frame.presentedAtMs - playbackFrames[index].presentedAtMs,
  );
  const playbackMaxTickStep = Math.max(0, ...playbackTickSteps);
  const playbackMaxPresentationIntervalMs = Math.max(0, ...playbackPresentationIntervalsMs);
  const playbackSteadyMaxPresentationIntervalMs = Math.max(
    0,
    ...playbackPresentationIntervalsMs.slice(1),
  );
  const playbackStartLatencyMs = playbackFrames[1]
    ? playbackFrames[1].presentedAtMs - playbackClickAtMs
    : Number.POSITIVE_INFINITY;

  await evaluate(`document.querySelector('#select-range').click(); document.querySelector('#jump-out').click()`);
  await sleep(500);
  const playbackEndFrame = await evaluate(`Number(document.querySelector('#camera-grid canvas').dataset.actualRecordSequence)`);
  await evaluate(`document.querySelector('#play').click()`);
  for (let attempt = 0; attempt < 40; attempt += 1) {
    const restarted = await evaluate(`Number(document.querySelector('#camera-grid canvas').dataset.actualRecordSequence) < ${playbackEndFrame}`);
    if (restarted) break;
    await sleep(100);
  }
  const playbackRestartFrame = await evaluate(`Number(document.querySelector('#camera-grid canvas').dataset.actualRecordSequence)`);
  await evaluate(`document.querySelector('#play').click()`);
  const playbackRestartedAtEnd = playbackRestartFrame < playbackEndFrame;

  await evaluate(`document.querySelector('#jump-in').click()`);
  await sleep(400);
  const scrubStartFrame = await evaluate(`Number(document.querySelector('#camera-grid canvas').dataset.actualRecordSequence)`);
  await evaluate(`(() => {
    const canvas = document.querySelector('#timeline-ruler'), rect = canvas.getBoundingClientRect();
    const transform = document.querySelector('#timeline-playhead').style.transform;
    const startX = Number(transform.match(/[-+]?\\d*\\.?\\d+/)?.[0] || 12);
    window.__fsrScrubCanvas = canvas;
    window.__fsrScrubPointer = 89;
    canvas.dispatchEvent(new PointerEvent('pointerdown', {
      pointerId: window.__fsrScrubPointer, bubbles: true,
      clientX: rect.left + startX, clientY: rect.top + rect.height / 2,
    }));
    canvas.dispatchEvent(new PointerEvent('pointermove', {
      pointerId: window.__fsrScrubPointer, bubbles: true,
      clientX: rect.left + rect.width * .35, clientY: rect.top + rect.height / 2,
    }));
  })()`);
  await sleep(700);
  const scrubFrameWhileHeld = await evaluate(`Number(document.querySelector('#camera-grid canvas').dataset.actualRecordSequence)`);
  await evaluate(`(() => {
    const canvas = window.__fsrScrubCanvas, rect = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new PointerEvent('pointerup', {
      pointerId: window.__fsrScrubPointer, bubbles: true,
      clientX: rect.left + rect.width * .35, clientY: rect.top + rect.height / 2,
    }));
  })()`);
  const scrubUpdatedWhileHeld = scrubFrameWhileHeld > scrubStartFrame;

  const rangeEditing = await evaluate(`(() => {
    const text = (id) => document.querySelector('#' + id).textContent;
    const fire = (target, key) => target.dispatchEvent(new KeyboardEvent('keydown', {
      key, bubbles: true, cancelable: true,
    }));

    document.querySelector('#clear-range').click();
    document.querySelector('#next-frame').click();
    const inCursor = text('cursor-readout');
    document.querySelector('#set-in').click();
    const afterSetIn = text('in-out-readout');
    document.querySelector('#next-frame').click();
    const outCursor = text('cursor-readout');
    document.querySelector('#set-out').click();
    const afterSetOut = text('in-out-readout');
    const selectionAfterButtons = text('selection-readout');
    const playRangeEnabled = !document.querySelector('#play-selection').disabled;
    document.querySelector('#jump-in').click();
    const jumpedIn = text('cursor-readout');
    document.querySelector('#jump-out').click();
    const jumpedOut = text('cursor-readout');

    document.querySelector('#clear-range').click();
    const shortcutTarget = document.querySelector('#timeline-scroll');
    shortcutTarget.focus();
    fire(shortcutTarget, 'i');
    const afterShortcutIn = text('in-out-readout');
    document.querySelector('#next-frame').click();
    shortcutTarget.focus();
    fire(shortcutTarget, 'o');
    const afterShortcutOut = text('in-out-readout');

    document.querySelector('#next-frame').click();
    const beforeInputKeys = text('in-out-readout');
    const input = document.querySelector('#stream-filter');
    input.focus();
    fire(input, 'i');
    fire(input, 'o');
    const afterInputKeys = text('in-out-readout');
    return {
      setInUpdated: afterSetIn !== 'In — · Out —',
      setOutUpdated: afterSetOut !== afterSetIn,
      buttonRangeMatches: jumpedIn === inCursor && jumpedOut === outCursor,
      selectionAfterButtons,
      playRangeEnabled,
      shortcutInUpdated: afterShortcutIn !== 'In — · Out —',
      shortcutOutUpdated: afterShortcutOut !== afterShortcutIn,
      inputProtected: beforeInputKeys === afterInputKeys && document.activeElement === input,
      afterSetIn, afterSetOut, afterShortcutIn, afterShortcutOut,
    };
  })()`);

  const lodRequestCount = timelineOverviewRequests.length;
  await evaluate(`(() => {
    const zoom = document.querySelector('#timeline-zoom');
    zoom.value = zoom.max;
    zoom.dispatchEvent(new Event('input', { bubbles: true }));
  })()`);
  for (let attempt = 0; attempt < 40; attempt += 1) {
    if (timelineOverviewRequests.length > lodRequestCount) break;
    await sleep(100);
  }
  await sleep(300);
  const timelineLod = await evaluate(`(() => {
    const canvas = document.querySelector('#timeline'), zoom = document.querySelector('#timeline-zoom');
    const counts = JSON.parse(canvas.dataset.visiblePointCounts || '{}');
    return {
      limit: Number(canvas.dataset.lodLimit),
      maximumCount: Math.max(0, ...Object.values(counts)),
      visibleFrameEstimate: Number(canvas.dataset.visibleFrameEstimate),
      zoom: Number(zoom.value),
      maxZoom: Number(zoom.max),
      request: null,
    };
  })()`);
  timelineLod.request = timelineOverviewRequests.at(-1) || '';

  const groupToggle = await evaluate(`(() => {
    const find = (label) => [...document.querySelectorAll('#track-groups button')].find((item) => item.textContent.replace('✓', '').trim() === label);
    let button = [...document.querySelectorAll('#track-groups button')].find((item) => item.textContent !== 'Reset');
    const label = button.textContent.replace('✓', '').trim();
    const selectedBackground = getComputedStyle(button).backgroundColor;
    const initiallySelected = button.getAttribute('aria-pressed') === 'true' && button.classList.contains('active');
    button.click();
    button = find(label);
    const deselectedBackground = getComputedStyle(button).backgroundColor;
    const visiblyDeselected = button.getAttribute('aria-pressed') === 'false' && !button.classList.contains('active');
    button.click();
    button = find(label);
    return {
      initiallySelected,
      visiblyDeselected,
      restored: button.getAttribute('aria-pressed') === 'true' && button.classList.contains('active'),
      styleChanged: selectedBackground !== deselectedBackground,
    };
  })()`);

  const viewModes = await evaluate(`(() => {
    const visible = (id) => {
      const element = document.querySelector('#' + id);
      return !element.hidden && element.getBoundingClientRect().height > 0;
    };
    document.querySelector('#view-mode-curves').click();
    const curvesOnly = !visible('camera-panel') && visible('curve-panel');
    document.querySelector('#view-mode-both').click();
    const modeKeptCanvas = document.querySelector('#camera-grid canvas') === window.__fsrInitialCanvas;
    const cameraPicker = document.querySelector('#camera-picker');
    cameraPicker.open = true;
    cameraPicker.querySelector('input').click();
    const cameraCleared = document.querySelector('#camera-picker-label').textContent === 'No cameras';
    cameraPicker.querySelector('input').click();
    const cameraRestored = document.querySelector('#camera-picker-label').textContent.includes('camera');
    const curvePicker = document.querySelector('#curve-picker');
    curvePicker.open = true;
    curvePicker.querySelector('input').click();
    const curveCleared = document.querySelector('#curve-picker-label').textContent === 'No curves';
    curvePicker.querySelector('input').click();
    const curveRestored = document.querySelector('#curve-picker-label').textContent.includes('curve');
    document.body.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    return {
      curvesOnly,
      both: visible('camera-panel') && visible('curve-panel') && !document.querySelector('#camera-curve-splitter').hidden,
      modeKeptCanvas,
      selected: document.querySelector('#view-mode-both').getAttribute('aria-pressed') === 'true',
      cameraPicker: cameraPicker.tagName === 'DETAILS',
      curvePicker: curvePicker.tagName === 'DETAILS',
      cameraSelection: cameraCleared && cameraRestored,
      curveSelection: curveCleared && curveRestored,
      outsideClose: !cameraPicker.open && !curvePicker.open,
    };
  })()`);
  for (let attempt = 0; attempt < 80; attempt += 1) {
    if (await evaluate(`document.querySelectorAll('#curve-legend span').length === 3`)) break;
    await sleep(250);
  }
  for (let attempt = 0; attempt < 80; attempt += 1) {
    const idle = await evaluate(`(() => {
      const grid = document.querySelector('#camera-grid').dataset;
      return Number(grid.fetchActive || 0) === 0 && Number(grid.fetchQueued || 0) === 0 &&
        Number(grid.prefetchActive || 0) === 0 && Number(grid.prefetchQueued || 0) === 0;
    })()`);
    if (idle && frames.size === 0) break;
    await sleep(100);
  }
  const curveBefore = await evaluate(`(() => {
    const curve = document.querySelector('#curve-canvas'), camera = document.querySelector('#camera-grid canvas');
    let series = [];
    try { series = JSON.parse(curve.dataset.series || '[]'); } catch (_) {}
    return {
      axis: curve.dataset.axis,
      xLabel: curve.dataset.xLabel,
      yLabel: curve.dataset.yLabel,
      series,
      legends: [...document.querySelectorAll('#curve-legend span')].map((item) => item.textContent),
      cursor: document.querySelector('#cursor-readout').textContent,
      recordSequence: camera.dataset.actualRecordSequence,
      tick: camera.dataset.actualTick,
      canvasSame: camera === window.__fsrInitialCanvas,
    };
  })()`);
  if (screenshot) {
    const capture = await call("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    await writeFile(screenshot, Buffer.from(capture.data, "base64"));
  }
  const frameRequestsBeforeHover = frameRequestsStarted;
  await evaluate(`(() => {
    const canvas = document.querySelector('#curve-canvas'), rect = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new PointerEvent('pointermove', {
      bubbles: true,
      clientX: rect.left + Math.max(72, rect.width * .55),
      clientY: rect.top + Math.max(18, rect.height * .5),
      pointerId: 23,
    }));
  })()`);
  await sleep(250);
  const curveAfter = await evaluate(`(() => {
    const tooltip = document.querySelector('#curve-tooltip'), camera = document.querySelector('#camera-grid canvas');
    return {
      tooltipHidden: tooltip.hidden,
      tooltip: tooltip.textContent,
      cursor: document.querySelector('#cursor-readout').textContent,
      recordSequence: camera.dataset.actualRecordSequence,
      tick: camera.dataset.actualTick,
    };
  })()`);
  const hoverDidNotRequestFrame = frameRequestsStarted === frameRequestsBeforeHover;
  await evaluate(`document.querySelector('#curve-canvas').dispatchEvent(new PointerEvent('pointerleave', { pointerId: 23 }))`);
  await sleep(100);
  const tooltipHiddenAfterLeave = await evaluate(`document.querySelector('#curve-tooltip').hidden`);
  const curve = {
    legendCount: curveBefore.legends.length,
    ...curveBefore,
    tooltip: curveAfter.tooltip,
    tooltipHidden: curveAfter.tooltipHidden,
    tooltipHiddenAfterLeave,
    hoverDidNotRequestFrame,
    hoverKeptCursor: curveAfter.cursor === curveBefore.cursor,
    hoverKeptFrame: curveAfter.recordSequence === curveBefore.recordSequence && curveAfter.tick === curveBefore.tick,
  };

  const layout = await evaluate(`(() => {
    const splitter = document.querySelector('#rail-splitter'), sceneState = document.querySelector('#scene-state-splitter');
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
    const sceneBefore = getComputedStyle(document.documentElement).getPropertyValue('--scene-tree-height').trim();
    const sceneRect = sceneState.getBoundingClientRect();
    sceneState.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 78, bubbles: true, clientX: sceneRect.left + 2, clientY: sceneRect.top + 2 }));
    sceneState.dispatchEvent(new PointerEvent('pointermove', { pointerId: 78, bubbles: true, clientX: sceneRect.left + 2, clientY: sceneRect.top + 28 }));
    sceneState.dispatchEvent(new PointerEvent('pointerup', { pointerId: 78, bubbles: true, clientX: sceneRect.left + 2, clientY: sceneRect.top + 28 }));
    const sceneMoved = getComputedStyle(document.documentElement).getPropertyValue('--scene-tree-height').trim();
    return { before, dragged, moved, reset, sceneBefore, sceneMoved, stored: JSON.parse(localStorage.getItem('fastsim-fsr-viewer.layout.v1') || '{}') };
  })()`);

  const stackedInspector = await evaluate(`(() => {
    const scene = document.querySelector('#inspect-pane-scene'), state = document.querySelector('#inspect-pane-state');
    const entity = document.querySelector('#hierarchy .entity-row');
    entity?.click();
    return {
      sceneVisible: !scene.hidden && scene.getBoundingClientRect().height > 0,
      stateVisible: !state.hidden && state.getBoundingClientRect().height > 0,
      ordered: scene.getBoundingClientRect().bottom <= state.getBoundingClientRect().top,
      selected: document.querySelector('#hierarchy .entity-row[aria-pressed="true"]') !== null,
    };
  })()`);

  const alignment = await evaluate(`(() => {
    const headers = document.querySelector('#track-header-scroll');
    const timeline = document.querySelector('#timeline-scroll');
    const rowHeight = document.querySelector('.track-header-row').getBoundingClientRect().height;
    const rulerOffset = document.querySelector('.track-ruler').getBoundingClientRect().height;
    const timelineRulerHeight = document.querySelector('#timeline-ruler').getBoundingClientRect().height;
    const probe = (position) => {
      timeline.scrollTop = position;
      timeline.dispatchEvent(new Event('scroll'));
      const index = Math.min(document.querySelectorAll('.track-header-row').length - 1, Math.floor(timeline.scrollTop / rowHeight));
      const row = document.querySelectorAll('.track-header-row')[index];
      return {
        index, headerScroll: headers.scrollTop, timelineScroll: timeline.scrollTop,
        offset: row.getBoundingClientRect().top - headers.getBoundingClientRect().top,
        expected: rulerOffset + index * rowHeight - timeline.scrollTop,
      };
    };
    const maximum = Math.min(headers.scrollHeight - headers.clientHeight, timeline.scrollHeight - timeline.clientHeight);
    return {
      rulerOffset,
      timelineRulerHeight,
      dimensions: { headers: [headers.clientHeight, headers.scrollHeight], timeline: [timeline.clientHeight, timeline.scrollHeight] },
      probes: [probe(0), probe(Math.floor(maximum / 2)), probe(maximum)],
    };
  })()`);

  const transport = await evaluate(`(() => {
    const root = document.querySelector('.transport'), controls = [...root.children];
    const rect = root.getBoundingClientRect(), first = controls[0].getBoundingClientRect(), last = controls.at(-1).getBoundingClientRect();
    return { delta: Math.abs((rect.left + rect.right) / 2 - (first.left + last.right) / 2) };
  })()`);

  const dataFilterChoice = await evaluate(`(() => {
    const tracks = [...document.querySelectorAll('.track-header-row')].map((item) => item.dataset.track);
    for (const item of document.querySelectorAll('#stream-list .stream-item')) {
      const stream = item.querySelector('.stream-name').textContent;
      const trackIds = tracks.filter((id) => id === stream || id.startsWith(stream + ':'));
      if (!trackIds.length) continue;
      window.__fsrFilteredStream = stream;
      window.__fsrFilteredTrackIds = trackIds;
      const checkbox = item.querySelector('input[type="checkbox"]');
      checkbox.checked = false;
      checkbox.dispatchEvent(new Event('change', { bubbles: true }));
      return { stream, trackIds };
    }
    return null;
  })()`);
  let dataFilter = null;
  for (let attempt = 0; attempt < 40; attempt += 1) {
    dataFilter = await evaluate(`(() => {
      const stream = window.__fsrFilteredStream, expected = window.__fsrFilteredTrackIds || [];
      const listed = [...document.querySelectorAll('#stream-list .stream-name')].some((item) => item.textContent === stream);
      const current = new Set([...document.querySelectorAll('.track-header-row')].map((item) => item.dataset.track));
      return { stream, streamStillListed: listed, tracksRemoved: expected.length > 0 && expected.every((id) => !current.has(id)) };
    })()`);
    if (dataFilter?.streamStillListed && dataFilter?.tracksRemoved) break;
    await sleep(125);
  }

  await call("Page.reload", { ignoreCache: true });
  await sleep(500);
  layout.persistedAfterReload = await evaluate(`getComputedStyle(document.documentElement).getPropertyValue('--rail-width').trim()`);
  const canvasPersistent = aba.canvasSame && playbackSamples.every((sample) => sample.canvasSame);
  const report = {
    initialLoaded, initial, defaultRange, playbackSamples, playbackFrames, playbackMonotonic, playbackAdvanced,
    playbackMaxTickStep, playbackMaxPresentationIntervalMs, playbackSteadyMaxPresentationIntervalMs,
    playbackStartLatencyMs,
    playbackEndFrame, playbackRestartFrame, playbackRestartedAtEnd,
    scrubStartFrame, scrubFrameWhileHeld, scrubUpdatedWhileHeld,
    aborts, maxInflight, latestDesired, canvasPersistent, rangeEditing, curve, layout, alignment, transport,
    dataFilterChoice, dataFilter, stackedInspector, viewModes, timelineLod, groupToggle,
  };
  if (!initialLoaded || playbackSamples.some((sample) => !sample.loaded || !sample.canvas.every(Boolean))) throw new Error(JSON.stringify(report));
  if (aborts || maxInflight > 2) throw new Error(JSON.stringify(report));
  if (!defaultRange.playEnabled || defaultRange.selection === 'All' || defaultRange.boundaries === 'In — · Out —') throw new Error(JSON.stringify(report));
  if (!latestDesired || !canvasPersistent || !playbackMonotonic || !playbackAdvanced || playbackMaxTickStep > 4 || playbackStartLatencyMs > 500 || playbackSteadyMaxPresentationIntervalMs > 100 || !playbackRestartedAtEnd || !scrubUpdatedWhileHeld) throw new Error(JSON.stringify(report));
  if (!rangeEditing.setInUpdated || !rangeEditing.setOutUpdated || !rangeEditing.buttonRangeMatches || !rangeEditing.playRangeEnabled || !rangeEditing.shortcutInUpdated || !rangeEditing.shortcutOutUpdated || !rangeEditing.inputProtected) throw new Error(JSON.stringify(report));
  if (curve.legendCount !== 3 || curve.axis !== "sim_time" || curve.xLabel !== "Simulation time (s)" || curve.yLabel !== "Value (rad)" || curve.series.length !== 3 || curve.legends.some((item) => !item.includes("rad"))) throw new Error(JSON.stringify(report));
  if (curve.tooltipHidden || !curve.tooltip.includes(" s") || !/G\d+\/F\d+/.test(curve.tooltip) || !curve.tooltip.includes("rad") || !curve.tooltipHiddenAfterLeave || !curve.hoverDidNotRequestFrame || !curve.hoverKeptCursor || !curve.hoverKeptFrame) throw new Error(JSON.stringify(report));
  if (layout.before === layout.dragged || layout.dragged === layout.moved || layout.reset !== "270px" || layout.sceneBefore === layout.sceneMoved || layout.persistedAfterReload !== "270px" || layout.stored["rail-splitter"] !== 270) throw new Error(JSON.stringify(report));
  if (!stackedInspector.sceneVisible || !stackedInspector.stateVisible || !stackedInspector.ordered || !stackedInspector.selected) throw new Error(JSON.stringify(report));
  if (!viewModes.curvesOnly || !viewModes.both || !viewModes.modeKeptCanvas || !viewModes.selected || !viewModes.cameraPicker || !viewModes.curvePicker || !viewModes.cameraSelection || !viewModes.curveSelection || !viewModes.outsideClose) throw new Error(JSON.stringify(report));
  if (timelineLod.limit !== 100 || timelineLod.maximumCount > 100 || timelineLod.visibleFrameEstimate < 100 || timelineLod.visibleFrameEstimate > 101 || timelineLod.maxZoom - timelineLod.zoom > .251 || !timelineLod.request.includes('points_per_stream=100') || !timelineLod.request.includes('generation=')) throw new Error(JSON.stringify(report));
  if (!groupToggle.initiallySelected || !groupToggle.visiblyDeselected || !groupToggle.restored || !groupToggle.styleChanged) throw new Error(JSON.stringify(report));
  if (alignment.rulerOffset !== 25 || alignment.timelineRulerHeight !== 25 || alignment.dimensions.headers[0] !== alignment.dimensions.timeline[0] || alignment.dimensions.headers[1] !== alignment.dimensions.timeline[1] || alignment.probes.some((probe) => probe.headerScroll !== probe.timelineScroll || Math.abs(probe.offset - probe.expected) > 1)) throw new Error(JSON.stringify(report));
  if (transport.delta > 1) throw new Error(JSON.stringify(report));
  if (!dataFilterChoice || !dataFilter?.streamStillListed || !dataFilter?.tracksRemoved) throw new Error(JSON.stringify(report));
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
