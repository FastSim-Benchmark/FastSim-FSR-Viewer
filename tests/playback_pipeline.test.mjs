import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import test from 'node:test';
const source = readFileSync(new URL('../src/fastsim_fsr_viewer/static/app.js', import.meta.url), 'utf8');
function declaration(name) {
  const start = source.search(new RegExp(`(?:async )?function ${name}\\(`));
  assert.ok(start >= 0, name);
  const next = source.slice(start + 1).search(/\n(?:async )?function /);
  return source.slice(start, next < 0 ? undefined : start + 1 + next);
}
function harness(latency = 35) {
  const state = { cache: new Map(), blobCache: new Map(), framePromises: new Map(),
    frameFetchQueue: [], frameFetchActive: 0, prefetchQueue: [], prefetchQueued: new Set(),
    prefetchActive: 0, cacheBytes: 0, blobCacheBytes: 0, cacheHits: 0,
    visibleCameras: new Set(['head','left','right']), cameraClocks: new Map() };
  const requests = []; let active = 0, maximum = 0;
  const sandbox = { state, URLSearchParams, Promise, Map, Set, Math,
    FRAME_PREFETCH_CONCURRENCY: 6, FRAME_PREFETCH_COUNT: 8,
    FRAME_CACHE_BYTES: 64 * 1024 ** 2, BLOB_CACHE_BYTES: 32 * 1024 ** 2,
    $: () => ({dataset:{}}),
    api: async (url) => { requests.push(url); maximum = Math.max(maximum, ++active);
      await new Promise(resolve => setTimeout(resolve, latency)); active--;
      return { blob: async () => ({size:1000}) }; },
    createImageBitmap: async () => ({width:1280,height:720,close(){}}) };
  vm.createContext(sandbox);
  for (const name of ['frameKey','touchCache','trimBitmapCache','trimBlobCache',
    'scheduleFrameFetch','pumpFrameFetches','loadFrameBitmap','queueAdjacentFrames','pumpFramePrefetch'])
    vm.runInContext(declaration(name), sandbox);
  for (const camera of state.visibleCameras) state.cameraClocks.set(camera,
    Array.from({length:20},(_,tick)=>({generation:1,tick,record_sequence:tick+1})));
  const clocks = tick => [...state.visibleCameras].map(camera => ({camera,...state.cameraClocks.get(camera)[tick]}));
  return {sandbox,state,requests,clocks,maximum:()=>maximum};
}
test('three-camera lookahead is interleaved, bounded and supplies every frame', async () => {
  const h=harness(), shown=[];
  for (let tick=0;tick<12;tick++) {
    const results=await Promise.all(h.clocks(tick).map(async clock=>({...clock,bitmap:await h.sandbox.loadFrameBitmap(clock)})));
    shown.push(results.map(r=>r.tick));h.sandbox.queueAdjacentFrames(results);
    await new Promise(resolve=>setTimeout(resolve,34));
  }
  assert.deepEqual(shown,Array.from({length:12},(_,i)=>[i,i,i]));
  assert.ok(h.maximum()<=6);assert.ok(h.maximum()>=3);
  const next=h.requests.slice(3,9).map(url=>new URLSearchParams(url.split('?')[1]).get('tick'));
  assert.deepEqual(next,['1','1','1','2','2','2']);
  assert.equal(new Set(h.requests).size,h.requests.length,'no duplicate fetches');
  assert.ok(h.state.cacheBytes<=128*1024**2);
});
test('foreground request promotes its queued prefetch without duplicate fetch', async () => {
  const h=harness(15);h.state.frameFetchActive=6;
  const clock=h.clocks(4)[0], key=h.sandbox.frameKey(clock);
  const future=h.sandbox.loadFrameBitmap(clock,false);
  const other=h.sandbox.loadFrameBitmap(h.clocks(5)[0],true);
  assert.notEqual(h.state.frameFetchQueue[0].key,key);
  const foreground=h.sandbox.loadFrameBitmap(clock,true);
  assert.equal(h.state.frameFetchQueue[0].key,key);
  h.state.frameFetchActive=0;h.sandbox.pumpFrameFetches();
  await Promise.all([future,foreground,other]);assert.equal(h.requests.length,2);
});
test('play starts presenting before waiting for speculative prebuffer', () => {
  const body=declaration('runPlayback');
  assert.ok(body.indexOf('await setCursor(values[index])')<body.indexOf('prebufferPlayback(values, index + 1)'));
  assert.ok(!body.includes('await prebufferPlayback'));
});
test('seeking discards stale speculative queue and keeps the new window bounded', () => {
  const h=harness(); h.state.prefetchActive=6;
  const results=t=>h.clocks(t).map(c=>({...c,bitmap:{width:1280,height:720}}));
  h.sandbox.queueAdjacentFrames(results(0));
  assert.equal(h.state.prefetchQueue.length,24);
  h.sandbox.queueAdjacentFrames(results(10));
  assert.equal(h.state.prefetchQueue.length,24);
  assert.ok(h.state.prefetchQueue.every(c=>c.tick>10&&c.tick<=18));
});
test('preview resolution is part of request and all cache keys', async () => {
  const h=harness(1), original=h.clocks(0)[0], small={...original,max_width:640};
  await Promise.all([h.sandbox.loadFrameBitmap(original),h.sandbox.loadFrameBitmap(small),h.sandbox.loadFrameBitmap(small)]);
  assert.equal(h.requests.length,2);
  assert.equal(h.state.cache.size,2);
  assert.equal(new URLSearchParams(h.requests[0].split('?')[1]).get('max_width'),null);
  assert.equal(new URLSearchParams(h.requests[1].split('?')[1]).get('max_width'),'640');
  h.state.prefetchActive=6;h.sandbox.queueAdjacentFrames([{...small,bitmap:{width:640,height:360}}]);
  assert.ok(h.state.prefetchQueue.every(c=>c.max_width===640));
});
test('multi-camera viewport chooses bounded preview; single-camera retains original', () => {
  const h=harness();let width=300;
  h.sandbox.$=()=>({querySelectorAll:()=>[{dataset:{camera:'head'},get clientWidth(){return width;}}],clientWidth:1920});
  vm.runInContext(declaration('previewMaxWidth'),h.sandbox);
  assert.equal(h.sandbox.previewMaxWidth('head'),320);width=600;
  assert.equal(h.sandbox.previewMaxWidth('head'),640);width=1500;
  assert.equal(h.sandbox.previewMaxWidth('head'),640);
  h.state.visibleCameras=new Set(['head']);assert.equal(h.sandbox.previewMaxWidth('head'),0);
});
test('dragging superseded frame is not presented or speculatively prefetched', async () => {
  const h=harness();let presented=0;
  Object.assign(h.sandbox,{ensureCameraLayout:()=>{},presentCameraFrame:()=>presented++,fitCameraCanvases:()=>{},requestAnimationFrame:f=>f()});
  h.state.playing=false;h.state.dragging={mode:'cursor'};h.state.frameScheduler={pending:{signature:'latest'}};
  vm.runInContext(declaration('renderFrameWork'),h.sandbox);
  assert.equal(await h.sandbox.renderFrameWork({signature:'old',cameras:h.clocks(0)}),false);
  assert.equal(presented,0);assert.equal(h.state.prefetchQueue.length,0);
});
test('drag A to B to A coalesces without duplicate fetch and clears stale lookahead', () => {
  const h=harness();let signature='B',drains=0;
  Object.assign(h.sandbox,{frameWork:()=>({signature}),drainFrameRequests:()=>{drains++;}});
  h.state.dragging={mode:'cursor'};const active=Promise.resolve();
  h.state.frameScheduler={activeSignature:'A',pending:null,running:true,promise:active};
  h.state.prefetchQueue=[h.clocks(8)[0]];h.state.prefetchQueued.add('old');
  vm.runInContext(declaration('requestFrames'),h.sandbox);
  assert.equal(h.sandbox.requestFrames(),active);assert.equal(h.state.frameScheduler.pending.signature,'B');
  signature='A';assert.equal(h.sandbox.requestFrames(),active);
  assert.equal(h.state.frameScheduler.pending,null);assert.equal(drains,0);
  assert.equal(h.state.prefetchQueue.length,0);assert.equal(h.state.prefetchQueued.size,0);
});
