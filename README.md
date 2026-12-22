# FastSim FSR Viewer

[English](README.md) | [简体中文](README.zh-CN.md)

FastSim FSR Viewer is a standalone application for inspecting `.fsr` recordings. It
validates the recording, opens synchronized camera and state timelines, and exports a
bounded selection without starting FastSim or a simulator.

The Viewer is simulator-free by construction. It depends on the FSR container and
typed-decoding APIs in `fastsim-recording-format`; it has zero dependency on the
Replay plugin. Replay is a separate, higher-level workflow that starts a simulator to
reapply recorded trajectories and render them again. The Viewer only reads pixels and
data that are already present in the FSR.

The Viewer is deliberately separate from the Record plugin. Record stays on the data
production path and performs bounded asynchronous writes. The Viewer runs only after a
recording exists, so installing it introduces no imports, threads, queues, or rendering
work into a simulation process.

```mermaid
flowchart LR
    R[FastSim Record plugin] -->|append-only write| F[(run.fsr)]
    F --> V[FSR validation and typed decoding]
    V --> P[Prepared-frame cache]
    V --> I[Indexed timeline]
    P --> S[Loopback read service]
    I --> S
    V --> C[CLI]
    S --> W[Independent Web app]
    V --> E[Bounded exports]
```

## Installation

Python 3.11 and 3.12 are supported. No FastSim Runtime, Replay plugin, UniRoboSim,
Isaac Lab, MuJoCo, or PyBullet installation is required.

Until the packages are published to an index, install the SDK-free format package
from the FastSim Plugins checkout and then install this repository:

```bash
git clone https://github.com/FastSim-Benchmark/FastSim-Plugins.git
python -m pip install './FastSim-Plugins/packages/fastsim-recording-format[images]'

git clone https://github.com/FastSim-Benchmark/FastSim-FSR-Viewer.git
python -m pip install ./FastSim-FSR-Viewer
```

Viewer `0.2.0a8` pins `fastsim-recording-format[images]==0.3.6`. It reads the current
binary 1.2 structural profile and the earlier binary 1.1 fast and binary 1.0 strong
profiles. The format package owns profile-aware container validation, the indexed
reader, and simulator-free typed decoding. The Viewer gives the typed decoder that
same public `FSRReader`, so camera and state reads do not build or validate a second
index. The image extra decodes the Recorder's default JPEG and optional PNG frames
while preserving legacy raw RGB24 support. Installing the Viewer does not install
FastSim Core, a control plugin, or a simulator backend.

The 3D workspace is available only when geometry was explicitly recorded. Geometry
capture is off by default; enable it in the Record plugin when the extra FSR size is
useful:

```yaml
plugins:
  record:
    use: plugin://fastsim/record
    config:
      streams:
        geometry:
          enabled: true
          rate_hz: 30
```

An FSR without that option remains fully valid. Selecting **3D** shows the exact
configuration path instead of an empty or misleading scene. Geometry-enabled files
store mesh and primitive data once, then record only dynamic and kinematic transforms
at the configured rate; materials and simulator-private state are not duplicated into
the 3D asset set. In the 3D workspace, drag to orbit, use right/middle drag to pan,
scroll to zoom, use WASD/QE to move, and press `F` to frame the complete scene.
Left-clicking rendered geometry highlights its entity and opens a State card with
the entity/link/geometry identity, representation, motion class, scale, local pose,
initial pose, and current-playhead world pose. Recorded entity-state channels remain
visible below that geometry card when they are present.

Standard robot-learning exports are optional and remain outside the Viewer hot path:

```bash
python -m pip install "fastsim-fsr-viewer[training]"
```

This extra provides PyArrow/Parquet, TFDS, HDF5, and Zarr writers without installing
TensorFlow, PyTorch, or a simulator. LeRobot video output also requires `ffmpeg` on
`PATH`. Use `fsr_viewer training-formats` to see the readiness of every writer.

For source development:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check .
python -m mypy src/fastsim_fsr_viewer
```

## Quick start

Open a recording in the Viewer with one command (passing an FSR directly is shorthand
for `serve`):

```bash
fsr_viewer /absolute/path/to/run.fsr
```

The workbench uses the same visual language as FastSim Server Web: structured
recording metrics, typed stream and entity surfaces, synchronized camera cards,
rich current-frame state, curves, and a docked editor-style timeline. The layout is
local to the Viewer and does not add a frontend dependency to FastSim or Record.

The command first validates the recording under its declared integrity profile,
prepares the persistent camera-frame cache, starts a token-protected loopback service
on an available port, and only then opens the local Web application. To validate a
recording and print its validation profile, completion, stream, gap, and manifest
summary without opening a browser:

```bash
fsr_viewer inspect ./records/run.fsr
fsr_viewer inspect ./records/run.fsr --json
```

The explicit equivalent is:

```bash
fsr_viewer serve ./records/run.fsr
```

### Prepared-frame cache

`serve` prepares all recorded RGB frames before the UI opens by default. The first
open decodes raw RGB24, JPEG, or PNG records into reusable PNG entries while reporting progress;
subsequent opens reuse the completed cache namespace, and interactive frame requests
check that cache first. This moves the large sequential decode cost to a visible
startup phase instead of repeatedly paying it while scrubbing or playing.

The default location follows the XDG base-directory convention:

```text
${XDG_CACHE_HOME:-~/.cache}/fastsim-fsr-viewer/prepared-frames
```

The cache contains derived data only. The validated FSR remains the source of truth,
exports continue to read from it, and a missing, stale, or damaged cache entry is a
cache miss rather than a recording error. Cache namespaces are bound to the source
file digest and codec settings, so the entire cache can be removed or rebuilt safely.

The `serve` cache controls are:

| Option | Effect |
| --- | --- |
| `--cache-dir PATH` | Use a specific prepared-frame cache root |
| `--rebuild-cache` | Discard and regenerate this recording's prepared frames |
| `--no-prepare-cache` | Skip the startup pass and prepare frames lazily on demand |
| `--cache-workers N` | Set bounded PNG preparation concurrency |
| `--cache-max-bytes BYTES` | Bound local cache storage and clean older namespaces |

For example:

```bash
fsr_viewer serve run.fsr --cache-workers 4
fsr_viewer serve run.fsr --cache-dir /mnt/fast-cache --rebuild-cache
```

The complete recording is selected by default. Drag either blue range handle to trim
the interval, or drag the red playhead and press **Set In** (`I`) or **Set Out** (`O`).
**Play range** plays only the selected interval. Playback and playhead scrubbing update
camera frames continuously; replaying from the end restarts at the beginning. Selecting
a data point opens its details without moving the playhead or interval. The right
inspector keeps Scene above State so selecting an entity immediately exposes its state.
Right-clicking an entity opens its object menu. From there the entity can be framed,
isolated, hidden or restored in the 3D view; a detailed current-frame inspector exposes
decoded records and the complete JSON snapshot, and both the entity ID and snapshot can
be copied. These display operations never alter the source FSR.

The workspace supports Camera, Curves, and Both modes. Both keeps the camera and
numeric plots visible together with a draggable divider. Camera and curve selection
uses bounded checkbox dropdowns. Timeline tracks render no more than 100 adaptively
sampled points per visible stream; zooming or panning reloads detail for that exact
window, and zoom stops before fewer than approximately 100 simulation frames remain.

To enable Linux double-click opening for the current user, run this once:

```bash
fsr_viewer desktop install
```

The command installs an absolute Python launcher, desktop entry, icon, and MIME
definition below the current user's XDG directories. It refreshes both user databases,
sets the `.fsr` default through `xdg-mime`, and verifies the result. It does not change
a system-wide association and does not depend on an activated Conda environment.
After it reports `Verified`, double-clicking any `.fsr` in the desktop file manager
launches that exact installed Viewer environment and opens the recording in the Web
application. `fsr-view` and `fastsim-fsr-view` remain compatible command aliases.

## What the Viewer reads

The UI presents one global record order across independently sampled streams:

- RGB camera frames with the exact referenced calibration digest;
- dynamic intrinsics and `T_world_from_camera_optical_cv` translation and XYZW
  quaternion records;
- numeric observations, including robot joints and object state selected by Record;
- authored ControlChunks, actual applied frames, control results and admission events;
- Run lifecycle and plugin events;
- generation/reset boundaries and explicit gap ranges.

The calibration panel does not assume that the stream's initial calibration remains
valid. It resolves the RGB record's digest against the matching intrinsics declaration
in the same generation, reads the declaration's record-level profile, validates the
profile's digest, dimensions, conventions, and consistency with `K`, and then requires
both pose records at the RGB record's exact committed tick.

## Exports

Every export has a record and byte cap and publishes its output atomically. Existing
files are not replaced unless `--force` is explicit.

```bash
# Portable typed records
fsr_viewer export run.fsr \
  --format jsonl --stream control.authored \
  --generation 1 --start-time 2.0 --end-time 6.0 \
  --output controls.jsonl

# Long-form numeric CSV
fsr_viewer export run.fsr \
  --format csv --stream observations.numeric \
  --generation 1 --output joints.csv

# One scene-camera frame
fsr_viewer export run.fsr \
  --format png --camera overview \
  --generation 1 --tick 120 --output frame-120.png

# A bounded camera range; MP4 requires ffmpeg on PATH
fsr_viewer export run.fsr \
  --format mp4 --camera overview --fps 30 \
  --generation 1 --start-time 2.0 --end-time 8.0 \
  --limit 180 --timeout 120 --output clip.mp4
```

JSON and CSV range downloads are also available from the Web application. Camera
pixels are never embedded in JSON by default; PNG and MP4 are the explicit media
export paths. HTTP range exports encode one record at a time into a bounded spool that
moves to a temporary file after 1 MiB; they do not retain an entire decoded range and
multiple encoded copies in memory.

### Robot-learning datasets

The Viewer exports one generation-aware, clock-aligned episode projection to four
training ecosystems:

| Format ID | Native representation | Contract |
| --- | --- | --- |
| `lerobot-v3` | Parquet + per-camera MP4 + relational metadata | LeRobotDataset v3 |
| `rlds-tfds` | TFRecord + TFDS metadata with nested episode steps | RLDS / TFDS |
| `robomimic-hdf5` | HDF5 `data/demo_N` trajectories | robomimic compatibility profile |
| `diffusion-policy-zarr` | Zarr v2 `data/*` + `meta/episode_ends` | Diffusion Policy compatibility profile |

```bash
fsr_viewer export-training run.fsr \
  --format lerobot-v3 \
  --output droid-demo.zip \
  --camera acceptance \
  --task "Move the arm through four joint targets"

# A non-.zip output is the native dataset directory.
fsr_viewer export-training run.fsr \
  --format diffusion-policy-zarr \
  --output droid-diffusion-policy \
  --no-cameras
```

Measured joint position is the training clock. Camera frames use the latest frame at
or before each state tick. The action stored beside observation `i` is the causal
position command leading to observation `i+1`; the final observation has no outgoing
action. Sparse applied control is expanded with zero-order hold. The default
`bootstrap-hold` policy preserves neutral holds with explicit validity bits, while
`--invalid-action-policy reject` provides a strict path. Resets split episodes,
boundaries without explicit task-terminal semantics are truncated, and intersecting
FSR gaps fail closed. Every artifact contains
`fastsim_export_manifest.json`; task, reward, success, and terminal semantics are never
invented when the recording does not contain them.

Numeric-only exports do not discover or scan camera records, and a selected camera
does not incur work for unselected streams. Export results distinguish source
observations from physical output samples: RLDS keeps N observation steps, while the
three transition-oriented formats write N-1 samples. HTTP export jobs project once
inside a cancellable worker. RLDS applies a 256 MiB default per-episode working-memory
gate before TFDS materialization.

## Local service API

The Web frontend and read service are separate layers. All data endpoints require the
session token in `X-FSR-Viewer-Token`; the token is placed in the URL fragment, which
is not sent to the server by the browser.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/health` | Local session health |
| `GET /api/v1/inspect` | Integrity, manifest, stream and gap summary |
| `GET /api/v1/streams` | Indexed stream descriptors and counts |
| `GET /api/v1/timeline` | Stream/kind/generation/tick/time range page |
| `GET /api/v1/timeline-overview` | Bounded whole-recording overview and generation-aware time/frame domain |
| `GET /api/v1/record` | One typed non-media record |
| `GET /api/v1/series` | Numeric values for a bounded range |
| `GET /api/v1/cameras` | Camera aliases and stream roles |
| `GET /api/v1/frame` | One lazily decoded PNG frame |
| `GET /api/v1/calibration` | Digest-matched K/T/Q and calibration profile |
| `GET /api/v1/workspace`, `/entity-state`, `/current-values` | Manifest-backed hierarchy, bounded entity state and cursor values |
| `GET /api/v1/joint-comparison` | Declared-axis applied target, measured position and error with bounded LOD |
| `GET /api/v1/export` | Legacy bounded JSONL/CSV and synchronous MP4 download |
| `GET /api/v1/export-formats` | Training-format catalog, dependency readiness, and compatibility level |
| `POST /api/v1/training-preflight` | Inspect aligned steps, cameras, action coverage, and missing semantics |
| `POST /api/v1/export-jobs` | Create bounded FSR subset, Bundle, MP4, or standard training-dataset job |
| `GET /api/v1/export-jobs/{id}` / `{id}/download` | Poll job state/progress or download only an atomically completed artifact |
| `POST /api/v1/export-jobs/{id}/cancel` | Request cancellation; partial artifact is not downloadable |
| `POST /api/v1/shutdown` | Close the file and loopback listener |

The service rejects non-loopback binding, unexpected Host headers, unbounded request
bodies, cross-origin access, and path-based API routing.

## Integrity, safety, and resource use

Opening a file validates the FSR container under the profile declared in its footer
before any record is exposed. `inspect` reports that profile as
`integrity.integrity_profile`. The reader enforces file, metadata, payload, index,
footer, frame, stream, schema, node, and nesting limits supplied by
`fastsim-recording-format`.

- `structural-validation` (binary 1.2, the Recorder default) verifies framing,
  canonical metadata, offsets, lengths, ordering, counts, index/footer consistency,
  index SHA-256, and truncation. It deliberately does not claim payload or whole-file
  tamper evidence.
- `fast-frame-sha256` (binary 1.1) retains frame/file digest validation.
- `strong-sha256-inventory` (binary 1.0) retains metadata, payload, stream-inventory,
  and whole-content digest validation.

- Input must be a regular file opened with no-follow semantics.
- Embedded text is displayed as text. It is never imported, evaluated, executed,
  extracted as a pathname, or fetched as a URI.
- The frontend contains no CDN scripts, fonts, analytics, or outbound links.
- Payloads are decoded by the simulator-free typed API in `fastsim-recording-format`.
- Timeline seeks use the validated index and return bounded pages.
- The browser service binds to loopback and requires a random session token.
- Closing the service rejects new requests, drains accepted handlers, and only then
  closes both pinned file handles and the listener.
- Even with `--force`, an export cannot target the input FSR through the same path, a
  symlink, or a hard link.
- MP4 export continuously drains encoder diagnostics and forcibly reaps a timed-out
  encoder without publishing a partial file.

Initial validation cost follows the recording profile. Structural open seeks over
payloads and validates metadata plus the index; fast and strong profiles perform
their declared digest work. The standard `serve` flow then requests one lazy
whole-file SHA-256 to name the persistent cache namespace. That cache identity is not
reported as structural payload-integrity proof. The Viewer gives the typed decoder
the exact public `FSRReader` that already passed profile validation. Index and typed
reads are serialized on that shared reader; there is no private-field access and no
second index. Prepared PNGs are isolated, rebuildable derivatives and are never
accepted as a replacement for FSR validation.

## Current release status

Viewer `0.2.0a8` adds the Scene entity context menu and detailed current-frame inspector,
while keeping Scene-hierarchy and 3D-canvas selection synchronized. Either interaction
shows the same recorded geometry state at the current cursor position. It
retains binary 1.0/1.1 reads. The source implementation and synthetic
security/format vertical cover CLI inspect,
indexed timelines, gaps, typed camera/numeric/control/lifecycle reads, dynamic camera
calibration, the protected loopback service, the independent frontend, Linux file
association, and JSONL/CSV/PNG/MP4 export. The packaged JavaScript is also executed in
real Chrome gates for a normal camera recording and a gap-only recording.

Two real FSR evidences are deliberately distinct. The current FastSim Core a12 / Record
0.3.3 / Format 0.2.0 gate is a 2,162,741,136-byte FSR (SHA-256 `9957c862…`) with
18,932 data records, 18,959 frames, 13 streams, 773 RGB frames at 1280x720, and a
25.75 s simulation span. A clean installed Wheel ran CLI inspect plus declared
joint-position/joint-velocity comparison gates against this file.

The separate 2,162,418,429-byte, 17,393-record a11 / Record 0.3.1 FSR remains the
Workbench browser-interaction evidence only: it supplied the rendered camera, timeline
and export-job screenshots. Its old performance figures must not be attributed to a12.
Separate small synthetic FSR
fixtures exercise hostile inputs, gap behavior, multi-robot/non-Panda axis naming,
and deterministic cancelled export cleanup; they are not performance evidence.

The Workbench is a local desktop-style view: manifest-backed hierarchy and arbitrary
declared entity axes, target/measured/error joint curves with units and point hover,
multi-camera selection, a zoomable simulation-time or Frame-ID timeline, draggable
playhead, In/Out range playback, and background FSR subset, Bundle and MP4 exports.
Data-channel checkboxes only change Timeline/Curves visibility; they never remove data
from the FSR or silently change export input.

Playback uses a persistent canvas, exact RGB clocks, latest-wins presentation,
bounded concurrent fetches, ahead prefetch, and byte-bounded decoded-frame and Blob
LRU caches. Frame responses are private and immutable so the browser may reuse them
after the page cache evicts an item. The server-side prepared-frame cache persists
between Viewer sessions; it is local, digest-bound, and rebuildable. This boundary is
compatible with a future signed-URL/CDN transport, but this release does not claim a
shared CDN or segmented cloud media service.

Jobs are bounded, write private `.part` files, atomically publish only on success,
expire, and reject downloads after cancellation. The Viewer does not yet provide
two-recording comparison, browser drag/drop, or resumable/persistent jobs.

The following remain release gates rather than completed claims:

- camera-enabled acceptance for recordings rerendered by each of the three simulator
  backends (the retained older outputs contain no camera streams);
- a short retained acceptance recording;
- native macOS and Windows file association packages;
- drag-and-drop of a file into an already open browser session;
- synchronized two-FSR comparison.

Those gates do not require changes to the FSR format. Two-FSR comparison is reserved
for a later compatible release.

### Retained source intervals in replay recordings

Merged replay recordings may declare `manifest.source_data` with schema
`fastsim-replay-source-data/1`, mode `retained_frames`, and half-open `segments`
(`generation`, `start_tick`, `end_tick_exclusive`; optional source timestamp bounds).
Training projection creates a separate episode for each contiguous retained interval.
Observation, applied-action and camera hold never cross removed source time. Original
source generation/tick values are preserved; per-segment episode IDs are unique.

Training states require the canonical `observations.numeric` stream and matching
manifest joint-position descriptors. Actions come only from `control.applied`, not
`control.authored`, `control.results`, or non-temporal context assets. Missing applied
actions remain invalid; use LeRobot option `invalid_action_policy: reject` when actual
applied actions are required. Every selected camera must cover each exported observation,
and every episode must contain at least two observations for a causal transition.
For this versioned retained-source mode, per-axis observations may describe a subset
of the source control targets. Projection preserves the original joint names, units
and non-contiguous joint-index provenance; unrecorded joints are not added as zero
state. The default LeRobot `bootstrap-hold` policy exports missing-action placeholders
with `fastsim.action_valid=false`; these values are not actual applied actions. Strict
`reject` remains available when every exported axis must have actual control evidence.

Session adapters that pool documents may expose `borrow_fsr_document()` for training
projection. It must return an actual validated `FSRDocument` and reject use after the
lease closes. The owning service must drain asynchronous exports before releasing the
lease; borrowing does not transfer ownership or close the underlying document.

With `source_data.timeline: compact`, record envelopes define the output playback
clock and native payload clocks remain source provenance (`payload_clock: source`).
Every `segments` element remains an episode boundary even when output intervals touch;
`source_segments` and each segment's source bounds retain the original selection.
Geometry preview also presents envelope time for this explicit compact contract.

Asynchronous export jobs write artifacts to disk and stream downloads under
`max_export_bytes` (512 MiB by default). `max_http_response_bytes` (128 MiB by default)
still bounds ordinary buffered and synchronous responses. Training input and encoder
working-memory bounds are independent; a larger artifact allowance does not increase
them.

Interactive HTTP frame previews accept `max_width=640` (1–4096, no upscaling) and
optional `jpeg_quality=75` (1–95), returning a proportional JPEG preview and
`X-FSR-Image-Width/Height`. The per-document preview LRU is bounded to 256 frames
and 16 MiB, keyed by record sequence, requested width and quality; it does not hash
the whole recording. Without a preview width, JPEG recordings return native JPEG
for playback; `format=png` explicitly retains PNG output. Training exports retain
the original image dimensions.

LeRobot camera encoding uses at most three workers with four FFmpeg threads each,
retaining preset fast, CRF18, GOP2 and existing output dimensions. A shared artifact
budget and cancellation signal apply across workers; no failed/oversized result is
published. Adjacent references to one held camera frame reuse its decoded pixels.

Sized JPEG previews use header-validated Pillow draft decoding at the requested
resolution. Payload reads remain serialized on the pinned file handle, while
image processing runs outside that lock; full-size typed image decoding and the
training export path remain unchanged.

## License

Project code is licensed under the MIT License. Third-party content and dependencies are subject to their respective licenses.
